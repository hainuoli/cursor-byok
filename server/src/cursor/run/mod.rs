//! RunSSE-side auxiliary capabilities that are not part of RunInference.
mod prompt_suggestion;

pub(crate) use prompt_suggestion::{emit_prompt_suggestion, SUGGESTION_DEADLINE_MS};