//! `inferx-model` — Zero-copy `mmap` Safetensors loader, canonical Llama/SmolLM2 Transformer,
//! and deterministic sampler.

pub mod config;
pub mod error;
pub mod llama;
pub mod safetensors;
pub mod sampler;

pub use config::{EosTokenIds, ModelConfig};
pub use error::{ModelError, Result};
pub use llama::LlamaModel;
pub use safetensors::{SafetensorsFile, SafetensorsStore, TensorMeta};
pub use sampler::{Sampler, SamplerConfig};
