//! Resolves auxiliary inference settings into concrete execution targets.

use crate::{
    plugin::ADAPTER_ID_PREFIX,
    store::{AuxInferenceSettings, AuxPolicyKind, AuxSelection, Store},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AuxTarget {
    Skip,
    Main,
    Byok {
        model_hash: String,
        context_window_tokens: Option<u64>,
    },
    Cursor(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AuxCapability {
    Summarization,
    ThinkingNote,
    PromptCacheRefill,
    PromptSuggestion,
}

impl AuxCapability {
    pub(crate) fn selection<'a>(
        self,
        settings: &'a AuxInferenceSettings,
    ) -> &'a AuxSelection {
        match self {
            Self::Summarization => settings.effective_summarization(),
            Self::ThinkingNote => settings.effective_thinking_notes(),
            Self::PromptCacheRefill => settings.effective_prompt_cache_refill(),
            Self::PromptSuggestion => settings.effective_prompt_suggestion(),
        }
    }
}

pub(crate) async fn resolve(
    settings: &AuxInferenceSettings,
    capability: AuxCapability,
    store: &Store,
    official_supports_cursor: bool,
) -> (AuxTarget, Option<String>) {
    let selection = capability.selection(settings);
    match selection.kind {
        AuxPolicyKind::None_ if capability == AuxCapability::Summarization => {
            (AuxTarget::Main, None)
        }
        AuxPolicyKind::None_ => (AuxTarget::Skip, None),
        AuxPolicyKind::Current => (AuxTarget::Main, None),
        AuxPolicyKind::Byok => {
            let model_id = selection.model_id.trim();
            if model_id.starts_with(ADAPTER_ID_PREFIX) {
                return (
                    AuxTarget::Byok {
                        model_hash: model_id.to_owned(),
                        context_window_tokens: None,
                    },
                    None,
                );
            }
            match store.model(model_id).await {
                Ok(Some(config)) => (
                    AuxTarget::Byok {
                        model_hash: config.model_hash.clone(),
                        context_window_tokens: config.context_window_tokens,
                    },
                    None,
                ),
                Ok(None) => (
                    AuxTarget::Main,
                    Some(format!(
                        "aux BYOK model {model_id} is missing; falling back to current model"
                    )),
                ),
                Err(error) => (
                    AuxTarget::Main,
                    Some(format!(
                        "aux BYOK model lookup failed ({error}); falling back to current model"
                    )),
                ),
            }
        }
        AuxPolicyKind::Cursor => {
            let slug = selection.model_id.trim();
            if slug.is_empty() {
                return (
                    AuxTarget::Main,
                    Some("aux Cursor policy has no model slug; falling back to current model".into()),
                );
            }
            if !official_supports_cursor {
                return (
                    AuxTarget::Main,
                    Some(
                        "cursor aux model requires an official login; falling back to current model"
                            .into(),
                    ),
                );
            }
            (AuxTarget::Cursor(slug.to_owned()), None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model::{ModelConfigInput, ModelType, OPENAI_CHAT_ENDPOINT},
        store::Store,
    };

    #[tokio::test]
    async fn summarization_none_runs_on_main_model() {
        let store = Store::connect("sqlite::memory:").await.unwrap();
        let mut settings = AuxInferenceSettings::default();
        settings.unified = crate::store::AuxSelection {
            kind: AuxPolicyKind::None_,
            model_id: String::new(),
        };
        settings.summarization = None;
        let (target, reason) = resolve(
            &settings,
            AuxCapability::Summarization,
            &store,
            false,
        )
        .await;
        assert_eq!(target, AuxTarget::Main);
        assert!(reason.is_none());

        settings.summarization = Some(crate::store::AuxSelection {
            kind: AuxPolicyKind::None_,
            model_id: String::new(),
        });
        let (target, reason) = resolve(
            &settings,
            AuxCapability::Summarization,
            &store,
            false,
        )
        .await;
        assert_eq!(target, AuxTarget::Main);
        assert!(reason.is_none());
    }

    #[tokio::test]
    async fn non_summarization_none_still_skips() {
        let store = Store::connect("sqlite::memory:").await.unwrap();
        let mut settings = AuxInferenceSettings::default();
        settings.thinking_notes = Some(crate::store::AuxSelection {
            kind: AuxPolicyKind::None_,
            model_id: String::new(),
        });
        let (target, reason) =
            resolve(&settings, AuxCapability::ThinkingNote, &store, false).await;
        assert_eq!(target, AuxTarget::Skip);
        assert!(reason.is_none());
    }

    #[tokio::test]
    async fn byok_missing_model_falls_back_to_main() {
        let store = Store::connect("sqlite::memory:").await.unwrap();
        let mut settings = AuxInferenceSettings::default();
        settings.summarization = Some(crate::store::AuxSelection {
            kind: AuxPolicyKind::Byok,
            model_id: "missing-hash".into(),
        });
        let (target, reason) = resolve(
            &settings,
            AuxCapability::Summarization,
            &store,
            false,
        )
        .await;
        assert_eq!(target, AuxTarget::Main);
        assert!(reason.is_some());
    }

    #[tokio::test]
    async fn cursor_without_official_login_falls_back_to_main() {
        let store = Store::connect("sqlite::memory:").await.unwrap();
        let mut settings = AuxInferenceSettings::default();
        settings.summarization = Some(crate::store::AuxSelection {
            kind: AuxPolicyKind::Cursor,
            model_id: "gpt-5".into(),
        });
        let (target, reason) = resolve(
            &settings,
            AuxCapability::Summarization,
            &store,
            false,
        )
        .await;
        assert_eq!(target, AuxTarget::Main);
        assert!(reason.unwrap().contains("official login"));
    }

    #[tokio::test]
    async fn configured_byok_resolves() {
        let store = Store::connect("sqlite::memory:").await.unwrap();
        let model = store
            .create_model(&ModelConfigInput {
                sort_order: 0,
                display_name: "Aux".into(),
                group_name: None,
                model_type: ModelType::OpenAi,
                base_url: "http://127.0.0.1:1".into(),
                use_full_url: false,
                api_key: "k".into(),
                tooltip_data: "aux".into(),
                model_id: "aux".into(),
                reasoning_effort: None,
                openai_endpoint: OPENAI_CHAT_ENDPOINT.into(),
                openai_extra_params_enabled: false,
                openai_extra_params: serde_json::json!({}),
                custom_headers_enabled: false,
                custom_headers: serde_json::json!({}),
                anthropic_extra_params_enabled: false,
                anthropic_extra_params: serde_json::json!({}),
                context_window_tokens: Some(32_000),
                max_completion_tokens: None,
                anthropic_max_tokens: None,
                anthropic_thinking_effort: None,
                thinking_budget_tokens: None,
            })
            .await
            .unwrap();
        let mut settings = AuxInferenceSettings::default();
        settings.thinking_notes = Some(crate::store::AuxSelection {
            kind: AuxPolicyKind::Byok,
            model_id: model.model_hash.clone(),
        });
        let (target, reason) =
            resolve(&settings, AuxCapability::ThinkingNote, &store, false).await;
        assert!(reason.is_none());
        match target {
            AuxTarget::Byok {
                model_hash,
                context_window_tokens,
            } => {
                assert_eq!(model_hash, model.model_hash);
                assert_eq!(context_window_tokens, Some(32_000));
            }
            other => panic!("expected Byok, got {other:?}"),
        }
    }
}