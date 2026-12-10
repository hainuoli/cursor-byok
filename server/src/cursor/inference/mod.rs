//! Adapts Cursor's client-owned Agent loop to configured model providers.
mod aux_policy;
mod official_bridge;
mod project;
mod service;
pub(crate) mod upstream_sse;
pub(crate) mod upstream_wire;

pub(crate) use aux_policy::{resolve as resolve_aux_policy, AuxCapability, AuxTarget};
pub(crate) use official_bridge::{capture_bridge_headers, stream_official_inference};
pub(crate) use project::{project, project_with_model};
pub(crate) use service::{decode_append, InferenceRoute, InferenceService};
