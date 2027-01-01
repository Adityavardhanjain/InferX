//! Structured errors for `inferx-model`.

use std::fmt;

use inferx_core::InferxError;

/// Canonical result alias for `inferx-model`.
pub type Result<T> = std::result::Result<T, ModelError>;

/// Errors produced during checkpoint loading, validation, or model execution.
#[derive(Debug)]
#[non_exhaustive]
pub enum ModelError {
    /// Underlying core tensor or operator error.
    Core(InferxError),
    /// Filesystem or `mmap` I/O error.
    Io(std::io::Error),
    /// JSON parsing error in `config.json` or Safetensors header.
    Json(serde_json::Error),
    /// Required weight tensor is absent from the checkpoint.
    MissingTensor(String),
    /// Malformed Safetensors wire format or invalid model configuration.
    InvalidCheckpoint(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(e) => write!(f, "core error: {e}"),
            Self::Io(e) => write!(f, "model I/O error: {e}"),
            Self::Json(e) => write!(f, "model JSON error: {e}"),
            Self::MissingTensor(name) => write!(f, "missing required weight tensor '{name}'"),
            Self::InvalidCheckpoint(msg) => write!(f, "invalid checkpoint: {msg}"),
        }
    }
}

impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(e) => Some(e),
            Self::Io(e) => Some(e),
            Self::Json(e) => Some(e),
            Self::MissingTensor(_) | Self::InvalidCheckpoint(_) => None,
        }
    }
}

impl From<InferxError> for ModelError {
    fn from(e: InferxError) -> Self {
        Self::Core(e)
    }
}

impl From<std::io::Error> for ModelError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for ModelError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}
