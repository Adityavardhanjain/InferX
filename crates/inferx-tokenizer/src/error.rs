//! Structured errors for `inferx-tokenizer`.

use std::fmt;

/// Result alias for tokenizer operations.
pub type Result<T> = std::result::Result<T, TokenizerError>;

/// Errors produced when loading or parsing a HuggingFace `tokenizer.json`.
#[derive(Debug)]
#[non_exhaustive]
pub enum TokenizerError {
    /// Failed to read tokenizer file from disk.
    Io(std::io::Error),
    /// Failed to parse JSON structure.
    Json(serde_json::Error),
    /// Unsupported tokenizer model type or malformed merge entry.
    InvalidFormat(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "tokenizer I/O error: {e}"),
            Self::Json(e) => write!(f, "tokenizer JSON parse error: {e}"),
            Self::InvalidFormat(msg) => write!(f, "invalid tokenizer format: {msg}"),
        }
    }
}

impl std::error::Error for TokenizerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Json(e) => Some(e),
            Self::InvalidFormat(_) => None,
        }
    }
}

impl From<std::io::Error> for TokenizerError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for TokenizerError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}
