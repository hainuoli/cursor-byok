//! Routes Cursor metadata calls according to the supplied authentication token.
use axum::{
    body::{to_bytes, Body, Bytes},
    extract::{Extension, Request, State},
    http::{header, HeaderValue, Response},
};
use prost::Message;

use crate::{
    api::cursor::proxy::{self, CursorProxy},
    cursor::{
        protocol::{
            connect,
            proto::{
                aiserver::v1 as ai,
                inference::{
                    RunInferenceImagePrecaptionOutcome, StartRunInferenceImagePrecaptionRequest,
                    StartRunInferenceImagePrecaptionResponse,
                },
            },
        },
        transport::TransportRegistry,
    },
    local_app,
    store::matches_local_model_name,
    Result,
};

#[derive(Clone, Copy, PartialEq, Message)]
struct EmptyResponse {}

pub async fn available_docs(
    Extension(proxy): Extension<CursorProxy>,
    request: Request<Body>,
) -> Result<Response<Body>> {
    route(&proxy, request, EmptyResponse {}).await
}

pub async fn effective_user_plugins(
    Extension(proxy): Extension<CursorProxy>,
    request: Request<Body>,
) -> Result<Response<Body>> {
    route(&proxy, request, EmptyResponse {}).await
}

pub async fn user_privacy_mode(
    Extension(proxy): Extension<CursorProxy>,
    request: Request<Body>,
) -> Result<Response<Body>> {
    route(&proxy, request, EmptyResponse {}).await
}

pub async fn update_conversation_metadata(
    Extension(proxy): Extension<CursorProxy>,
    request: Request<Body>,
) -> Result<Response<Body>> {
    route(
        &proxy,
        request,
        crate::cursor::protocol::proto::agent::v1::UpdateConversationMetadataResponse {},
    )
    .await
}

pub async fn record_agent_post_turn_labeling(
    State(registry): State<TransportRegistry>,
    Extension(proxy): Extension<CursorProxy>,
    request: Request<Body>,
) -> Result<Response<Body>> {
    intercept_local_label(&registry, &proxy, request, |body| {
        connect::decode_unary::<ai::AgentPostTurnLabelingRequest>(body)
            .map(|message| message.model_name)
            .ok()
    })
    .await
}

pub async fn record_agent_followup_classification(
    State(registry): State<TransportRegistry>,
    Extension(proxy): Extension<CursorProxy>,
    request: Request<Body>,
) -> Result<Response<Body>> {
    intercept_local_label(&registry, &proxy, request, |body| {
        connect::decode_unary::<ai::AgentFollowupCategorizationRequest>(body)
            .map(|message| message.model_name)
            .ok()
    })
    .await
}

pub async fn start_image_precaption(
    State(registry): State<TransportRegistry>,
    Extension(proxy): Extension<CursorProxy>,
    request: Request<Body>,
) -> Result<Response<Body>> {
    let skipped = StartRunInferenceImagePrecaptionResponse {
        outcome: RunInferenceImagePrecaptionOutcome::Skipped as i32,
        content_sha256: String::new(),
    };
    intercept_local_label_with_response(
        &registry,
        &proxy,
        request,
        |body| {
            connect::decode_unary::<StartRunInferenceImagePrecaptionRequest>(body)
                .map(|message| message.model_name)
                .ok()
        },
        skipped,
    )
    .await
}

async fn intercept_local_label(
    registry: &TransportRegistry,
    proxy: &CursorProxy,
    request: Request<Body>,
    read_model_name: impl FnOnce(&[u8]) -> Option<String>,
) -> Result<Response<Body>> {
    intercept_local_label_with_response(registry, proxy, request, read_model_name, EmptyResponse {})
        .await
}

async fn intercept_local_label_with_response<M: Message>(
    registry: &TransportRegistry,
    proxy: &CursorProxy,
    request: Request<Body>,
    read_model_name: impl FnOnce(&[u8]) -> Option<String>,
    mock: M,
) -> Result<Response<Body>> {
    let aux = registry.store().aux_settings().await?;
    if !aux.intercept_local_telemetry {
        return proxy::forward(Extension(proxy.clone()), request).await;
    }
    let local = local_app::request_uses_local_cursor_token(request.headers());
    if local {
        consume_body(request).await?;
        return Ok(proto(mock));
    }
    let (parts, body) = request.into_parts();
    let bytes = to_bytes(body, usize::MAX)
        .await
        .map_err(|error| crate::Error::Protocol(format!("cannot read request body: {error}")))?;
    let model_name = read_model_name(&bytes);
    if model_name.is_none() {
        return forward_buffered(proxy, parts, bytes).await;
    }
    let models = registry.store().models().await.unwrap_or_default();
    if matches_local_model_name(model_name.as_deref().unwrap_or_default(), &models) {
        return Ok(proto(mock));
    }
    forward_buffered(proxy, parts, bytes).await
}

async fn forward_buffered(
    proxy: &CursorProxy,
    parts: axum::http::request::Parts,
    bytes: Bytes,
) -> Result<Response<Body>> {
    let request = Request::from_parts(parts, Body::from(bytes));
    proxy::forward(Extension(proxy.clone()), request).await
}

async fn route<M: Message>(
    proxy: &CursorProxy,
    request: Request<Body>,
    mock: M,
) -> Result<Response<Body>> {
    let local = local_app::request_uses_local_cursor_token(request.headers());
    if local {
        consume_body(request).await?;
        return Ok(proto(mock));
    }
    proxy::forward(Extension(proxy.clone()), request).await
}

async fn consume_body(request: Request<Body>) -> Result<()> {
    to_bytes(request.into_body(), usize::MAX)
        .await
        .map_err(|error| crate::Error::Protocol(format!("cannot read request body: {error}")))?;
    Ok(())
}

fn proto(message: impl Message) -> Response<Body> {
    let body = message.encode_to_vec();
    let length = body.len();
    let mut response = Response::new(Body::from(body));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/proto"),
    );
    response.headers_mut().insert(
        header::CONTENT_LENGTH,
        HeaderValue::from_str(&length.to_string()).expect("body length is valid"),
    );
    response
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    use axum::body::{to_bytes, Bytes};
    use futures_util::stream;
    use prost::Message;

    use super::*;
    use crate::store::{AuxInferenceSettings, Store};

    #[tokio::test]
    async fn local_response_consumes_request_body_before_replying() {
        let polled = Arc::new(AtomicBool::new(false));
        let observed = polled.clone();
        let body = Body::from_stream(stream::once(async move {
            observed.store(true, Ordering::SeqCst);
            Ok::<_, std::convert::Infallible>(Bytes::from_static(b"request"))
        }));

        consume_body(Request::new(body)).await.unwrap();

        assert!(polled.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn empty_unary_mock_is_bare_protobuf_without_connect_frame() {
        let response = proto(EmptyResponse {});
        assert_eq!(response.headers()[header::CONTENT_LENGTH], "0");
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(body.is_empty());
    }

    #[tokio::test]
    async fn precaption_skipped_response_encodes_outcome() {
        let response = proto(StartRunInferenceImagePrecaptionResponse {
            outcome: RunInferenceImagePrecaptionOutcome::Skipped as i32,
            content_sha256: String::new(),
        });
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let decoded = StartRunInferenceImagePrecaptionResponse::decode(body.as_ref()).unwrap();
        assert_eq!(
            decoded.outcome,
            RunInferenceImagePrecaptionOutcome::Skipped as i32
        );
    }

    #[tokio::test]
    async fn intercept_disabled_leaves_telemetry_forwardable() {
        let directory = tempfile::tempdir().unwrap();
        let url = format!("sqlite://{}", directory.path().join("test.db").display());
        let store = Store::connect(&url).await.unwrap();
        store
            .set_aux_settings(AuxInferenceSettings {
                intercept_local_telemetry: false,
                ..AuxInferenceSettings::default()
            })
            .await
            .unwrap();
        let stored = store.aux_settings().await.unwrap();
        assert!(!stored.intercept_local_telemetry);
    }

    #[test]
    fn local_model_name_matches_hash_plugin_and_display_name() {
        use crate::{model::ModelType, store::matches_local_model_name as matches_name};

        let models = vec![crate::model::ModelConfig {
            model_hash: "abc123".into(),
            sort_order: 0,
            display_name: "My Model".into(),
            group_name: None,
            model_type: ModelType::OpenAi,
            base_url: String::new(),
            use_full_url: false,
            api_key: String::new(),
            tooltip_data: String::new(),
            model_id: String::new(),
            reasoning_effort: None,
            openai_endpoint: String::new(),
            openai_extra_params_enabled: false,
            openai_extra_params: serde_json::json!({}),
            custom_headers_enabled: false,
            custom_headers: serde_json::json!({}),
            anthropic_extra_params_enabled: false,
            anthropic_extra_params: serde_json::json!({}),
            context_window_tokens: None,
            max_completion_tokens: None,
            anthropic_max_tokens: None,
            anthropic_thinking_effort: None,
            thinking_budget_tokens: None,
            created_at_ms: 0,
            updated_at_ms: 0,
        }];
        assert!(matches_name("abc123", &models));
        assert!(matches_name("plugin:p/x/y", &models));
        assert!(matches_name("my model", &models));
        assert!(!matches_name("official-slug", &models));
    }
}