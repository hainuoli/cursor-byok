//! Projects client-owned model calls into the provider-independent request.
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{Map, Value};

use crate::{
    cursor::protocol::{
        json::{prost_json, prost_struct},
        proto::inference as pb,
    },
    model::{
        parse_token_count, ContentPart, ModelConfig, ModelRequest, ModelSpec, ProjectedContent,
        ProjectedMessage, PromptSpec, ProviderReplayState, Role, ToolCallContent, ToolDefinition,
        ToolResultContent,
    },
    Error, Result,
};

/// Overrides the routed model and strips the parent `context` window parameter.
pub(crate) fn project_with_model(
    input: &pb::InferenceStreamRequest,
    model_id: &str,
    context_window_tokens: Option<u64>,
    models: &[ModelConfig],
) -> Result<ModelRequest> {
    let mut input = input.clone();
    if let Some(requested) = input.requested_model.as_mut() {
        requested.model_id = model_id.to_owned();
        requested
            .parameters
            .retain(|parameter| parameter.id != "context");
    }
    input.model_id = Some(model_id.to_owned());
    let mut projected = project(&input, model_id, None, models)?;
    if projected.model.context_window_tokens.is_none() {
        projected.model.context_window_tokens = context_window_tokens;
    }
    Ok(projected)
}

pub(crate) fn project(
    input: &pb::InferenceStreamRequest,
    model_id: &str,
    configured_context_window_tokens: Option<u64>,
    models: &[ModelConfig],
) -> Result<ModelRequest> {
    let mut model = ModelSpec::new(model_id);
    if let Some(config) = &input.model_config {
        model.max_output_tokens = config
            .max_tokens
            .and_then(|value| u64::try_from(value).ok());
        let mut extra = Map::new();
        if let Some(value) = config.temperature {
            extra.insert("temperature".into(), Value::from(value));
        }
        if let Some(value) = config.top_p {
            extra.insert("top_p".into(), Value::from(value));
        }
        if !config.stop_sequences.is_empty() {
            extra.insert("stop".into(), Value::from(config.stop_sequences.clone()));
        }
        model.extra_params = Value::Object(extra);
    }
    if let Some(requested) = &input.requested_model {
        model.reasoning.enabled = requested.max_mode;
        for parameter in &requested.parameters {
            match parameter.id.as_str() {
                "effort" | "reasoning" => {
                    model.reasoning.effort = Some(parameter.value.clone());
                    model.reasoning.enabled = true;
                }
                "context" => {
                    model.context_window_tokens = Some(parse_context_tokens(&parameter.value)?);
                }
                _ => {}
            }
        }
    }
    if model.context_window_tokens.is_none() {
        model.context_window_tokens = configured_context_window_tokens;
    }

    let tools = input
        .tools
        .iter()
        .map(|tool| {
            let parameters = tool
                .parameters
                .as_ref()
                .map(prost_struct)
                .unwrap_or_else(|| serde_json::json!({}));
            ToolDefinition {
                name: tool.name.clone(),
                description: subagent_models_task_description(
                    &tool.name,
                    &tool.description,
                    models,
                ),
                parameters: parameters.get("jsonSchema").cloned().unwrap_or(parameters),
            }
        })
        .collect();

    let mut instructions = Vec::new();
    let mut history = Vec::new();
    let mut system_prefix = true;
    for (index, message) in input.messages.iter().enumerate() {
        let role = match message.role {
            1 => Role::User,
            2 => Role::Assistant,
            3 => Role::Tool,
            4 => Role::System,
            value => {
                return Err(Error::Protocol(format!(
                    "RunInference message {index} has unsupported role {value}"
                )))
            }
        };
        let parts = parts(message.content.as_ref())?;
        if role == Role::System && system_prefix {
            instructions.push(text_parts(&parts));
            continue;
        }
        system_prefix = false;

        if let Some(pb::inference_core_message::Content::ToolContent(content)) =
            message.content.as_ref()
        {
            for (part_index, part) in content.parts.iter().enumerate() {
                let provider_parts = parts_from_wire(&part.experimental_content)?;
                let content = part.result.as_ref().map(prost_json).unwrap_or(Value::Null);
                history.push(ProjectedMessage {
                    message_id: format!("cursor:{index}:tool:{part_index}"),
                    role: Role::Tool,
                    content: ProjectedContent::ToolResult(ToolResultContent {
                        call_id: part.tool_call_id.clone(),
                        name: part.tool_name.clone(),
                        content: match &content {
                            Value::String(text) => text.clone(),
                            value => value.to_string(),
                        },
                        is_error: part.is_error,
                        image: None,
                        provider_parts,
                    }),
                });
            }
            continue;
        }

        let content = if role == Role::Assistant {
            let calls = message
                .tool_calls
                .iter()
                .enumerate()
                .map(|(index, call)| {
                    let arguments = match &call.raw_tool_call_args {
                        Some(raw) => serde_json::from_str(raw)?,
                        None => call
                            .args
                            .as_ref()
                            .map(prost_struct)
                            .unwrap_or_else(|| serde_json::json!({})),
                    };
                    Ok(ToolCallContent {
                        index,
                        call_id: call.tool_call_id.clone(),
                        name: call.tool_name.clone(),
                        arguments,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let thinking = message
                .reasoning_parts
                .iter()
                .map(|part| part.text.as_str())
                .collect::<String>();
            let blocks = message
                .reasoning_parts
                .iter()
                .filter_map(|part| {
                    if let Some(signature) = &part.signature {
                        Some(serde_json::json!({
                            "type": "thinking", "thinking": part.text, "signature": signature
                        }))
                    } else {
                        part.redacted_data.as_ref().map(
                            |data| serde_json::json!({"type": "redacted_thinking", "data": data}),
                        )
                    }
                })
                .collect::<Vec<_>>();
            let replay_state = (!blocks.is_empty()).then(|| ProviderReplayState {
                provider_kind: "anthropic".into(),
                value: serde_json::json!({"blocks": blocks}),
            });
            ProjectedContent::Assistant {
                text: text_parts(&parts),
                thinking,
                replay_state,
                calls,
            }
        } else {
            ProjectedContent::Parts(parts)
        };
        history.push(ProjectedMessage {
            message_id: format!("cursor:{index}"),
            role,
            content,
        });
    }
    Ok(ModelRequest {
        prompt: PromptSpec {
            instructions: instructions.join("\n\n"),
            tools,
        },
        model,
        history,
    })
}

/// Appends the BYOK model catalog to the Task tool description.
///
/// The Cursor client builds its own `Task` description on the RunInference
/// path, so the server cannot inject a catalog there the way it does while
/// compiling a Run. Only opaque hashes reach the model, which makes a display
/// name unusable as a `model` argument. Appending the mapping keeps display
/// names workable for Task calls.
fn subagent_models_task_description(
    name: &str,
    description: &str,
    models: &[ModelConfig],
) -> String {
    if models.is_empty() || !is_task_tool(name) {
        return description.to_owned();
    }
    let mut models = models.iter().collect::<Vec<_>>();
    models.sort_by(|left, right| {
        left.display_name
            .cmp(&right.display_name)
            .then_with(|| left.model_hash.cmp(&right.model_hash))
    });
    let mut description = description.to_owned();
    description.push_str(
        "\n\nAdditional available subagent models (BYOK)\n\n\
         These configured models are also available for explicit model requests. \
         Pass the exact hash or the display name shown below as model; \
         the server resolves both to the same model.\n",
    );
    let configs: Vec<ModelConfig> = models.into_iter().cloned().collect();
    let mut byok = crate::cursor::tools::subagent_models::models_from_configs(&configs);
    crate::cursor::tools::subagent_models::assign_slugs(
        &mut byok,
        &std::collections::HashSet::new(),
    );
    for model in byok {
        description.push_str(&format!(
            "\n- {}: model=\"{}\" (hash=\"{}\")",
            serde_json::json!(model.display_name),
            model.advertised_slug,
            model.hash,
        ));
    }
    description
}

fn is_task_tool(name: &str) -> bool {
    name.eq_ignore_ascii_case("Task")
}

pub(crate) fn requested_context_window(
    requested: Option<&pb::InferenceRequestedModel>,
) -> Result<Option<u64>> {
    let Some(requested) = requested else {
        return Ok(None);
    };
    requested
        .parameters
        .iter()
        .find(|parameter| parameter.id == "context")
        .map(|parameter| parse_context_tokens(&parameter.value))
        .transpose()
}

fn parse_context_tokens(value: &str) -> Result<u64> {
    parse_token_count(value)
        .ok_or_else(|| Error::Protocol(format!("invalid Cursor context token count: {value}")))
}

fn parts(content: Option<&pb::inference_core_message::Content>) -> Result<Vec<ContentPart>> {
    match content {
        Some(pb::inference_core_message::Content::Text(text)) => {
            Ok(vec![ContentPart::Text { text: text.clone() }])
        }
        Some(pb::inference_core_message::Content::Parts(parts)) => parts_from_wire(&parts.parts),
        Some(pb::inference_core_message::Content::ToolContent(_)) | None => Ok(Vec::new()),
    }
}

fn parts_from_wire(parts: &[pb::InferenceContentPart]) -> Result<Vec<ContentPart>> {
    parts
        .iter()
        .map(|part| match part.part.as_ref() {
            Some(pb::inference_content_part::Part::Text(text)) => Ok(ContentPart::Text {
                text: text.text.clone(),
            }),
            Some(pb::inference_content_part::Part::Image(image)) => {
                let (mime_type, data) = image_data(&image.data, image.mime_type.as_deref())?;
                Ok(ContentPart::Image { mime_type, data })
            }
            Some(pb::inference_content_part::Part::File(file)) => Err(Error::Protocol(format!(
                "RunInference file content is not supported: {}",
                file.filename.as_deref().unwrap_or(&file.media_type)
            ))),
            None => Err(Error::Protocol("RunInference content part is empty".into())),
        })
        .collect()
}

fn image_data(value: &str, fallback_mime: Option<&str>) -> Result<(String, Vec<u8>)> {
    let (mime_type, encoded) = if let Some((metadata, data)) = value
        .strip_prefix("data:")
        .and_then(|value| value.split_once(","))
    {
        (metadata.trim_end_matches(";base64"), data)
    } else {
        (fallback_mime.unwrap_or("image/png"), value)
    };
    let data = STANDARD
        .decode(encoded)
        .map_err(|error| Error::Protocol(format!("invalid RunInference image: {error}")))?;
    Ok((mime_type.into(), data))
}

fn text_parts(parts: &[ContentPart]) -> String {
    parts
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } => Some(text.as_str()),
            ContentPart::Image { .. } => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use prost_types::{value::Kind, Struct, Value as ProtoValue};

    use super::*;

    #[test]
    fn unchanged_client_history_remains_an_exact_provider_prefix() {
        let mut input = pb::InferenceStreamRequest {
            messages: vec![text(4, "You are an assistant"), text(1, "First question")],
            ..Default::default()
        };
        let first = project(&input, "test-model", None, &[]).unwrap();
        input.messages.push(text(2, "First answer"));
        input.messages.push(text(1, "Second question"));
        let second = project(&input, "test-model", None, &[]).unwrap();

        assert_eq!(first.prompt.instructions, second.prompt.instructions);
        assert_eq!(first.history, second.history[..first.history.len()]);
    }

    #[test]
    fn tool_parameters_use_the_nested_json_schema() {
        let schema = Struct {
            fields: [(
                "type".into(),
                ProtoValue {
                    kind: Some(Kind::StringValue("object".into())),
                },
            )]
            .into_iter()
            .collect(),
        };
        let input = pb::InferenceStreamRequest {
            tools: vec![pb::InferenceAgentTool {
                name: "Shell".into(),
                parameters: Some(Struct {
                    fields: [(
                        "jsonSchema".into(),
                        ProtoValue {
                            kind: Some(Kind::StructValue(schema)),
                        },
                    )]
                    .into_iter()
                    .collect(),
                }),
                ..Default::default()
            }],
            ..Default::default()
        };

        let request = project(&input, "test-model", None, &[]).unwrap();
        assert_eq!(
            request.prompt.tools[0].parameters,
            serde_json::json!({"type":"object"})
        );
    }

    #[test]
    fn protobuf_float_integers_serialize_as_json_integers() {
        // minItems: 2.0 should become minItems: 2, not minItems: 2.0
        let schema = Struct {
            fields: [
                (
                    "type".into(),
                    ProtoValue {
                        kind: Some(Kind::StringValue("array".into())),
                    },
                ),
                (
                    "minItems".into(),
                    ProtoValue {
                        kind: Some(Kind::NumberValue(2.0)),
                    },
                ),
            ]
            .into_iter()
            .collect(),
        };

        let input = pb::InferenceStreamRequest {
            tools: vec![pb::InferenceAgentTool {
                name: "TodoWrite".into(),
                parameters: Some(schema),
                ..Default::default()
            }],
            ..Default::default()
        };

        let request = project(&input, "test-model", None, &[]).unwrap();
        let params = &request.prompt.tools[0].parameters;

        // Verify that minItems is an integer, not a float
        assert_eq!(params.get("minItems"), Some(&serde_json::json!(2)));

        // Serialize and verify the JSON doesn't contain "2.0"
        let serialized = serde_json::to_string(params).unwrap();
        assert!(serialized.contains("\"minItems\":2"));
        assert!(!serialized.contains("2.0"));
    }

    #[test]
    fn selector_context_becomes_the_model_window() {
        let request = project(
            &pb::InferenceStreamRequest {
                requested_model: Some(requested_context("200k")),
                ..Default::default()
            },
            "test-model",
            Some(100_000),
            &[],
        )
        .unwrap();
        assert_eq!(request.model.context_window_tokens, Some(200_000));
    }

    #[test]
    fn configured_window_fills_in_when_the_selector_omits_context() {
        let request = project(
            &pb::InferenceStreamRequest::default(),
            "test-model",
            Some(128_000),
            &[],
        )
        .unwrap();
        assert_eq!(request.model.context_window_tokens, Some(128_000));
    }

    #[test]
    fn invalid_selector_context_is_a_protocol_error() {
        let error = project(
            &pb::InferenceStreamRequest {
                requested_model: Some(requested_context("huge")),
                ..Default::default()
            },
            "test-model",
            Some(128_000),
            &[],
        )
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("invalid Cursor context token count"));
    }

    fn requested_context(value: &str) -> pb::InferenceRequestedModel {
        pb::InferenceRequestedModel {
            parameters: vec![pb::InferenceModelParameterValue {
                id: "context".into(),
                value: value.into(),
            }],
            ..Default::default()
        }
    }

    fn text(role: i32, content: &str) -> pb::InferenceCoreMessage {
        pb::InferenceCoreMessage {
            role,
            content: Some(pb::inference_core_message::Content::Text(content.into())),
            ..Default::default()
        }
    }

    fn byok(hash: &str, display_name: &str) -> ModelConfig {
        ModelConfig {
            model_hash: hash.into(),
            sort_order: 0,
            display_name: display_name.into(),
            group_name: None,
            model_type: crate::model::ModelType::OpenAi,
            base_url: "http://127.0.0.1:15721".into(),
            use_full_url: false,
            api_key: "PROXY_MANAGED".into(),
            tooltip_data: "0.11x".into(),
            model_id: "ttsw-codex-test".into(),
            reasoning_effort: None,
            openai_endpoint: "/v1/responses".into(),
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
        }
    }

    fn task_tool(description: &str) -> pb::InferenceAgentTool {
        pb::InferenceAgentTool {
            name: "Task".into(),
            description: description.into(),
            ..Default::default()
        }
    }

    #[test]
    fn task_description_lists_byok_display_names_with_hashes() {
        let models = [
            byok("8c1030decdf858d7", "Deepseek V4.1 Flash (TT Switch)"),
            byok("0b9f3dcf3d1bcef5", "Claude 5.5 Sonnet (TT Switch)"),
        ];
        let input = pb::InferenceStreamRequest {
            tools: vec![task_tool("Spawn a subagent.")],
            ..Default::default()
        };
        let request = project(&input, "test-model", None, &models).unwrap();
        let description = &request.prompt.tools[0].description;
        assert!(description.starts_with("Spawn a subagent."));
        assert!(description.contains("Additional available subagent models (BYOK)"));
        // Sorted by display name, so Claude precedes Deepseek.
        assert!(description.contains(
            "- \"Claude 5.5 Sonnet (TT Switch)\": model=\"claude-5.5-sonnet-tt-switch\" (hash=\"0b9f3dcf3d1bcef5\")"
        ));
        assert!(description.contains(
            "- \"Deepseek V4.1 Flash (TT Switch)\": model=\"deepseek-v4.1-flash-tt-switch\" (hash=\"8c1030decdf858d7\")"
        ));
        assert!(
            description.find("Claude 5.5 Sonnet").unwrap()
                < description.find("Deepseek V4.1 Flash").unwrap()
        );
    }

    #[test]
    fn non_task_tools_keep_their_description() {
        let models = [byok("0b9f3dcf3d1bcef5", "Claude 5.5 Sonnet (TT Switch)")];
        let input = pb::InferenceStreamRequest {
            tools: vec![pb::InferenceAgentTool {
                name: "Shell".into(),
                description: "Run a command.".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let request = project(&input, "test-model", None, &models).unwrap();
        assert_eq!(request.prompt.tools[0].description, "Run a command.");
    }

    #[test]
    fn task_description_is_untouched_without_byok_models() {
        let input = pb::InferenceStreamRequest {
            tools: vec![task_tool("Spawn a subagent.")],
            ..Default::default()
        };
        let request = project(&input, "test-model", None, &[]).unwrap();
        assert_eq!(request.prompt.tools[0].description, "Spawn a subagent.");
    }
}
