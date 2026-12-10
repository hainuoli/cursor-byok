//! Builds the top-level server router.

use crate::{cursor::transport::TransportRegistry, network::NetworkClients, Result};

pub fn router(
    registry: TransportRegistry,
    clients: NetworkClients,
    official_catalog: crate::cursor::services::official_catalog::OfficialCatalog,
) -> Result<axum::Router> {
    super::cursor::router(registry, clients, official_catalog)
}
