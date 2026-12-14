pub mod cache_pin;
pub mod classifier;
pub mod cli;
pub mod ledger;
pub mod pricing;
pub mod proxy;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("invalid JSON payload: {0}")]
    InvalidPayload(String),
    #[error("upstream request failed: {0}")]
    UpstreamFailure(String),
    #[error("ledger storage error: {0}")]
    LedgerError(String),
    #[error("unknown model in signed rate card: {0}")]
    UnknownModel(String),
}
