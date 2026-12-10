//! Generates `PromptSuggestionUpdate` for the legacy RunSSE path.

use axum::http::HeaderMap;
use futures_util::StreamExt;
use tokio_util::sync::CancellationToken;

use crate::{
    api::cursor::proxy::CursorProxy,
    cursor::{
        inference::{
            resolve_aux_policy, stream_official_inference, AuxCapability, AuxTarget,
        },
        protocol::{events, proto::inference as inference_pb},
        transport::TransportHandle,
    },
    model::{
        ContentPart, ConversationId, MessageContent, ModelInvocation, ModelRequest, ModelSpec,
        ProjectedContent, ProjectedMessage, PromptSpec, Role,
    },
    network::NetworkClients,
    provider::{ModelEvent, Provider},
    store::Store,
    Error, Result,
};

pub(crate) const SUGGESTION_DEADLINE_MS: u64 = 4_000;
const TAIL_MESSAGE_LIMIT: usize = 8;
const SINGLE_MESSAGE_LIMIT: usize = 2_000;
const TOTAL_TRANSCRIPT_LIMIT: usize = 12_000;
const SUGGESTION_MAX_OUTPUT_TOKENS: u64 = 200;
const SUGGESTION_MAX_CHARS: usize = 200;

const SUGGESTION_PROMPT: &str = include_str!("../../../prompt/cursor/suggestion/prompt.md");

pub(crate) async fn emit_prompt_suggestion(
    handle: TransportHandle,
    store: Store,
    provider: std::sync::Arc<dyn Provider>,
    conversation_id: String,
    main_model_id: String,
    auth: Option<HeaderMap>,
) {
    if let Err(error) =
        generate_and_emit(handle, store, provider, conversation_id, main_model_id, auth).await
    {
        tracing::debug!(%error, "prompt suggestion generation skipped");
    }
}

async fn generate_and_emit(
    handle: TransportHandle,
    store: Store,
    provider: std::sync::Arc<dyn Provider>,
    conversation_id: String,
    main_model_id: String,
    auth: Option<HeaderMap>,
) -> Result<()> {
    let aux = store.aux_settings().await?;
    let official_ok = auth
        .as_ref()
        .is_some_and(|headers| !crate::local_app::request_uses_local_cursor_token(headers));
    let (target, reason) = resolve_aux_policy(
        &aux,
        AuxCapability::PromptSuggestion,
        &store,
        official_ok,
    )
    .await;
    if let Some(reason) = reason {
        tracing::warn!(%reason, "prompt suggestion policy degraded");
    }
    if matches!(target, AuxTarget::Skip) {
        return Ok(());
    }
    let messages = store
        .load_current_messages(&ConversationId::new(conversation_id.clone()))
        .await?;
    let transcript = render_transcript(&messages)?;
    if transcript.is_empty() {
        return Ok(());
    }
    let generated = match target {
        AuxTarget::Main => {
            generate_with_provider(
                provider,
                &conversation_id,
                &transcript,
                Some(main_model_id.as_str()),
            )
            .await?
        }
        AuxTarget::Byok { model_hash, .. } => {
            generate_with_provider(
                provider,
                &conversation_id,
                &transcript,
                Some(model_hash.as_str()),
            )
            .await?
        }
        AuxTarget::Cursor(slug) => {
            let proxy = CursorProxy::cursor(NetworkClients::new(store.clone()));
            let headers = auth.unwrap_or_default();
            generate_with_official(&proxy, &headers, &slug, &transcript).await?
        }
        AuxTarget::Skip => return Ok(()),
    };
    let suggestion = clean_suggestion(&generated);
    if suggestion.is_empty() {
        return Ok(());
    }
    let _ = handle.emit(&events::prompt_suggestion(suggestion));
    Ok(())
}

async fn generate_with_provider(
    provider: std::sync::Arc<dyn Provider>,
    conversation_id: &str,
    transcript: &str,
    model_id: Option<&str>,
) -> Result<String> {
    let call_id = format!("prompt-suggestion-{}", uuid::Uuid::new_v4());
    let model_id = model_id.ok_or_else(|| {
        Error::Provider("prompt suggestion requires a current model id".into())
    })?;
    let mut model = ModelSpec::new(model_id);
    model.max_output_tokens = Some(SUGGESTION_MAX_OUTPUT_TOKENS);
    let invocation = ModelInvocation {
        call_id: call_id.clone(),
        run_id: call_id,
        conversation_id: conversation_id.to_owned(),
        provider_call_index: 0,
        request: ModelRequest {
            prompt: PromptSpec {
                instructions: SUGGESTION_PROMPT.to_owned(),
                tools: Vec::new(),
            },
            model,
            history: vec![ProjectedMessage {
                message_id: "prompt-suggestion".into(),
                role: Role::User,
                content: ProjectedContent::Parts(vec![ContentPart::Text {
                    text: transcript.to_owned(),
                }]),
            }],
        },
    };
  aggregate_text(provider.stream(invocation, CancellationToken::new())).await
}

async fn generate_with_official(
    proxy: &CursorProxy,
    headers: &HeaderMap,
    slug: &str,
    transcript: &str,
) -> Result<String> {
    let request = inference_pb::InferenceStreamRequest {
        messages: vec![inference_pb::InferenceCoreMessage {
            role: inference_pb::InferenceMessageRole::User as i32,
            content: Some(inference_pb::inference_core_message::Content::Text(
                transcript.to_owned(),
            )),
            ..Default::default()
        }],
        ..Default::default()
    };
    let responses = stream_official_inference(
        proxy,
        headers,
        request,
        slug,
        CancellationToken::new(),
    )
    .await
    .map_err(|error| Error::Provider(error.message))?;
    Ok(responses
        .into_iter()
        .filter_map(|response| match response.response? {
            inference_pb::inference_stream_response::Response::TextPart(part) => Some(part.text),
            _ => None,
        })
        .collect())
}

async fn aggregate_text(
    mut stream: crate::provider::ProviderStream,
) -> Result<String> {
    let mut accumulated = String::new();
    while let Some(event) = stream.next().await {
        match event? {
            ModelEvent::TextDelta(delta) => accumulated.push_str(&delta),
            ModelEvent::Done(_) => break,
            ModelEvent::ToolCallStart { .. } => {
                return Err(Error::Provider(
                    "prompt suggestion generation must not invoke tools".into(),
                ));
            }
            _ => {}
        }
    }
    Ok(accumulated)
}

fn render_transcript(messages: &[crate::model::CanonicalMessage]) -> Result<String> {
    let tail = messages
        .iter()
        .rev()
        .filter(|message| message_text(message).is_some())
        .take(TAIL_MESSAGE_LIMIT)
        .collect::<Vec<_>>();
    let mut lines = Vec::new();
    let mut remaining = TOTAL_TRANSCRIPT_LIMIT;
    for message in tail.into_iter().rev() {
        let Some(text) = message_text(message) else {
            continue;
        };
        if remaining == 0 {
            break;
        }
        let label = match message.role {
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
            Role::System => "system",
        };
        let allowed = remaining.min(SINGLE_MESSAGE_LIMIT);
        if allowed == 0 {
            break;
        }
        let truncated = truncate_text(&text, allowed);
        if truncated.is_empty() {
            continue;
        }
        let line = format!("{label}: {truncated}");
        remaining = remaining.saturating_sub(line.chars().count());
        lines.push(line);
    }
    let mut joined = lines.join("\n");
    if joined.chars().count() > TOTAL_TRANSCRIPT_LIMIT {
        joined = joined.chars().take(TOTAL_TRANSCRIPT_LIMIT).collect();
    }
    Ok(joined)
}

fn message_text(message: &crate::model::CanonicalMessage) -> Option<String> {
    let MessageContent::Parts { parts } = &message.content else {
        return None;
    };
    let text = parts
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn truncate_text(value: &str, limit: usize) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() || limit == 0 {
        return String::new();
    }
    if trimmed.chars().count() <= limit {
        return trimmed.to_owned();
    }
    let truncated: String = trimmed.chars().take(limit).collect();
    format!("{}…", truncated.trim_end())
}

fn clean_suggestion(value: &str) -> String {
    let mut result = value.trim().trim_matches('"').trim_matches('\'').to_string();
    for prefix in ["suggestion:", "prompt:"] {
        if result.to_ascii_lowercase().starts_with(prefix) {
            result = result[prefix.len()..].trim().to_owned();
        }
    }
    let one_line = result.lines().next().unwrap_or("").trim().to_owned();
    if one_line.chars().count() > SUGGESTION_MAX_CHARS {
        String::new()
    } else {
        one_line
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{CanonicalMessage, MessageContent, Origin};

    #[test]
    fn suggestion_prompt_keeps_tail_and_truncates() {
        let messages = (0..12)
            .map(|index| CanonicalMessage::text(
                format!("m{index}"),
                if index % 2 == 0 {
                    Role::User
                } else {
                    Role::Assistant
                },
                Origin::Runtime,
                format!("line-{index} {}", "x".repeat(2500)),
            ))
            .collect::<Vec<_>>();
        let transcript = render_transcript(&messages).unwrap();
        assert!(transcript.lines().count() <= TAIL_MESSAGE_LIMIT);
        assert!(transcript.chars().count() <= TOTAL_TRANSCRIPT_LIMIT);
    }

    #[test]
    fn clean_suggestion_strips_prefix() {
        assert_eq!(
            clean_suggestion("Suggestion: Try adding tests"),
            "Try adding tests"
        );
    }
}