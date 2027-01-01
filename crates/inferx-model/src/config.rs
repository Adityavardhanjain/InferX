//! HuggingFace `config.json` parser for canonical Llama-3.2 / SmolLM2 / Qwen2 models.

use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::error::{ModelError, Result};

/// Supports both scalar `"eos_token_id": 2` and array `"eos_token_id": [128001, 128009]` formats.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenIds {
    /// Check if `token_id` is an end-of-sequence sentinel.
    pub fn contains(&self, token_id: u32) -> bool {
        match self {
            Self::Single(id) => *id == token_id,
            Self::Multiple(ids) => ids.contains(&token_id),
        }
    }
}

fn default_rms_norm_eps() -> f32 {
    1e-5
}

fn default_rope_theta() -> f32 {
    10_000.0
}

fn default_max_position_embeddings() -> usize {
    2048
}

/// Architectural hyperparameters parsed from a HuggingFace model's `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenIds>,
}

impl ModelConfig {
    /// Load and validate `config.json` from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&raw)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Number of Key/Value heads (defaults to `num_attention_heads` for standard MHA).
    #[inline]
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Per-head attention dimension (`hidden_size / num_attention_heads`).
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Returns `true` if `token_id` matches any configured EOS token ID.
    #[inline]
    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_token_id
            .as_ref()
            .is_some_and(|eos| eos.contains(token_id))
    }

    /// Validate structural invariants required for execution.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.hidden_size == 0 || self.num_hidden_layers == 0 {
            return Err(ModelError::InvalidCheckpoint(
                "vocab_size, hidden_size, and num_hidden_layers must be > 0".into(),
            ));
        }
        if self.num_attention_heads == 0 || self.hidden_size % self.num_attention_heads != 0 {
            return Err(ModelError::InvalidCheckpoint(format!(
                "hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        let kv_heads = self.num_kv_heads();
        if kv_heads == 0 || self.num_attention_heads % kv_heads != 0 {
            return Err(ModelError::InvalidCheckpoint(format!(
                "num_attention_heads ({}) must be an integer multiple of num_key_value_heads ({kv_heads})",
                self.num_attention_heads
            )));
        }
        if self.head_dim() % 2 != 0 {
            return Err(ModelError::InvalidCheckpoint(format!(
                "head_dim ({}) must be even for RoPE",
                self.head_dim()
            )));
        }
        Ok(())
    }
}
