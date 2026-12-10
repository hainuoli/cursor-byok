//! Forwards a single `InferenceStreamRequest` through official `InferenceService/Stream`.

use std::time::Duration;

use axum::http::{header, HeaderMap, StatusCode};
use bytes::Bytes;
use futures_util::StreamExt;
use prost::Message;
use tokio_util::sync::CancellationToken;

use crate::{
    api::cursor::proxy::CursorProxy,
    cursor::{
        protocol::{connect, proto::inference as pb},
        services::official_catalog,
    },
    Error, Result,
};

const OFFICIAL_STREAM_PATH: &str = "/aiserver.v1.InferenceService/Stream";
const BRIDGE_TIMEOUT: Duration = Duration::from_secs(300);
const BRIDGE_IDLE: Duration = Duration::from_secs(90);

#[derive(Clone, Debug)]
pub(crate) struct OfficialBridgeError {
    pub code: i32,
    pub message: String,
}

pub(crate) fn capture_bridge_headers(headers: &HeaderMap) -> HeaderMap {
    static CONNECT_PROTOCOL_VERSION: axum::http::HeaderName =
        axum::http::HeaderName::from_static("connect-protocol-version");
    let mut captured = HeaderMap::new();
    if let Some(value) = headers.get(header::AUTHORIZATION) {
        captured.insert(header::AUTHORIZATION, value.clone());
    }
    if let Some(value) = headers.get(header::COOKIE) {
        captured.insert(header::COOKIE, value.clone());
    }
    if let Some(value) = headers.get(&CONNECT_PROTOCOL_VERSION) {
        captured.insert(CONNECT_PROTOCOL_VERSION.clone(), value.clone());
    }
    captured
}

pub(crate) fn rewrite_for_official_slug(
    mut request: pb::InferenceStreamRequest,
    slug: &str,
) -> pb::InferenceStreamRequest {
    request.model_id = Some(slug.to_owned());
    if let Some(requested) = request.requested_model.as_mut() {
        requested.model_id = slug.to_owned();
        requested.built_in_model = true;
        requested.parameters.retain(|parameter| parameter.id != "context");
    }
    request
}

pub(crate) async fn stream_official_inference(
    proxy: &CursorProxy,
    headers: &HeaderMap,
    request: pb::InferenceStreamRequest,
    slug: &str,
    cancellation: CancellationToken,
) -> Result<Vec<pb::InferenceStreamResponse>, OfficialBridgeError> {
    let request = rewrite_for_official_slug(request, slug);
    let body = connect::encode_unary_frame(0, &request.encode_to_vec())
        .map_err(|error| OfficialBridgeError {
            code: 13,
            message: error.to_string(),
        })?;
    let url = format!(
        "{}{OFFICIAL_STREAM_PATH}",
        proxy.upstream_base().trim_end_matches('/')
    );
    let client = proxy
        .http_client()
        .await
        .map_err(|error| OfficialBridgeError {
            code: 13,
            message: error.to_string(),
        })?;
    let mut upstream_headers = HeaderMap::new();
    upstream_headers.insert(
        header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/connect+proto"),
    );
    upstream_headers.insert(
        axum::http::HeaderName::from_static("connect-protocol-version"),
        axum::http::HeaderValue::from_static("1"),
    );
    upstream_headers.insert(
        axum::http::HeaderName::from_static("connect-accept-encoding"),
        axum::http::HeaderValue::from_static("identity"),
    );
    for (name, value) in capture_bridge_headers(headers).iter() {
        upstream_headers.insert(name.clone(), value.clone());
    }
    let response = tokio::select! {
        _ = cancellation.cancelled() => {
            return Err(OfficialBridgeError {
                code: 4,
                message: "official inference bridge cancelled".into(),
            });
        }
        result = tokio::time::timeout(
            BRIDGE_TIMEOUT,
            client
                .post(url)
                .headers(upstream_headers)
                .body(body.to_vec())
                .send(),
        ) => result,
    }
    .map_err(|_| OfficialBridgeError {
        code: 4,
        message: "official inference bridge timed out".into(),
    })?
    .map_err(|error| OfficialBridgeError {
        code: 13,
        message: format!("official inference bridge request failed: {error}"),
    })?;
    if !response.status().is_success() {
        return Err(OfficialBridgeError {
            code: map_http_status(response.status()),
            message: format!(
                "official inference bridge returned HTTP {}",
                response.status()
            ),
        });
    }
    let mut decoder = connect::FrameDecoder::new();
    let mut responses = Vec::new();
    let mut stream = response.bytes_stream();
    let idle = tokio::time::sleep(BRIDGE_IDLE);
    tokio::pin!(idle);
    loop {
        let next = tokio::select! {
            _ = cancellation.cancelled() => {
                return Err(OfficialBridgeError {
                    code: 4,
                    message: "official inference bridge cancelled".into(),
                });
            }
            _ = &mut idle => {
                return Err(OfficialBridgeError {
                    code: 4,
                    message: "official inference bridge timed out".into(),
                });
            }
            chunk = stream.next() => chunk,
        };
        idle.as_mut().reset(tokio::time::Instant::now() + BRIDGE_IDLE);
        let Some(chunk) = next else {
            break;
        };
        let chunk = chunk.map_err(|error| OfficialBridgeError {
            code: 13,
            message: format!("official inference bridge read failed: {error}"),
        })?;
        for (flags, payload, _) in decoder.push(Bytes::from(chunk)).map_err(|error| {
            OfficialBridgeError {
                code: 13,
                message: error.to_string(),
            }
        })? {
            if flags & connect::END_STREAM_FLAG != 0 {
                if let Some((code, message)) = official_catalog::parse_connect_end_stream_error(&payload) {
                    return Err(OfficialBridgeError {
                        code: map_connect_error_code(&code),
                        message,
                    });
                }
                return Ok(responses);
            }
            let raw = connect::decompress_payload(flags, payload).map_err(|error| {
                OfficialBridgeError {
                    code: 13,
                    message: error.to_string(),
                }
            })?;
            responses.push(pb::InferenceStreamResponse::decode(raw.as_ref()).map_err(|error| {
                OfficialBridgeError {
                    code: 13,
                    message: error.to_string(),
                }
            })?);
        }
    }
    Ok(responses)
}

fn map_http_status(status: StatusCode) -> i32 {
    if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
        16
    } else {
        13
    }
}

fn map_connect_error_code(code: &str) -> i32 {
    if code.eq_ignore_ascii_case("unauthenticated") {
        16
    } else {
        3
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{api::cursor::proxy::CursorProxy, network::NetworkClients, store::Store};
    use axum::{body::Body, http::StatusCode, response::Response, routing::post, Router};
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };
    use tokio::net::TcpListener;

    #[test]
    fn rewrite_slug_and_drop_context_param() {
        let mut request = pb::InferenceStreamRequest {
            requested_model: Some(pb::InferenceRequestedModel {
                model_id: "parent".into(),
                parameters: vec![pb::InferenceModelParameterValue {
                    id: "context".into(),
                    value: "200k".into(),
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let rewritten = rewrite_for_official_slug(request.clone(), "gpt-5");
        assert_eq!(rewritten.model_id.as_deref(), Some("gpt-5"));
        let requested = rewritten.requested_model.expect("requested model");
        assert!(requested.built_in_model);
        assert_eq!(requested.model_id, "gpt-5");
        assert!(requested.parameters.is_empty());
    }

    #[tokio::test]
    async fn bridge_forwards_frames_and_maps_end_stream() {
        let hits = Arc::new(AtomicUsize::new(0));
        let captured = Arc::new(Mutex::new(Vec::<u8>::new()));
        let counted = hits.clone();
        let stored = captured.clone();
        let app = Router::new().route(
            OFFICIAL_STREAM_PATH,
            post(move |request: axum::http::Request<Body>| {
                let counted = counted.clone();
                let stored = stored.clone();
                async move {
                    counted.fetch_add(1, Ordering::SeqCst);
                    let body = axum::body::to_bytes(request.into_body(), usize::MAX)
                        .await
                        .unwrap();
                    stored.lock().unwrap().extend_from_slice(&body);
                    let text = pb::InferenceTextStreamPart {
                        text: "suggest follow-up".into(),
                        is_final: true,
                    };
                    let response = pb::InferenceStreamResponse {
                        response: Some(pb::inference_stream_response::Response::TextPart(text)),
                        ..Default::default()
                    };
                    let frame = connect::encode_unary_frame(0, &response.encode_to_vec()).unwrap();
                    let end = connect::encode_end_stream();
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/connect+proto")
                        .body(Body::from([frame.to_vec(), end.to_vec()].concat()))
                        .unwrap()
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let store = Store::connect("sqlite::memory:").await.unwrap();
        let proxy = CursorProxy::with_upstream(NetworkClients::new(store), base);
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            axum::http::HeaderValue::from_static("Bearer test"),
        );
        let request = pb::InferenceStreamRequest::default();
        let responses = stream_official_inference(
            &proxy,
            &headers,
            request,
            "gpt-5",
            CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(responses.len(), 1);
    }

    #[tokio::test]
    async fn bridge_maps_401_to_unauthenticated() {
        let app = Router::new().route(
            OFFICIAL_STREAM_PATH,
            post(|| async { StatusCode::UNAUTHORIZED }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let store = Store::connect("sqlite::memory:").await.unwrap();
        let proxy = CursorProxy::with_upstream(NetworkClients::new(store), base);
        let error = stream_official_inference(
            &proxy,
            &HeaderMap::new(),
            pb::InferenceStreamRequest::default(),
            "gpt-5",
            CancellationToken::new(),
        )
        .await
        .expect_err("401 must fail");
        assert_eq!(error.code, 16);
    }
}