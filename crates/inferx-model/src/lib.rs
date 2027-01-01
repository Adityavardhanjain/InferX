//! `inferx-model` — Zero-copy `mmap` Safetensors loader, canonical Llama/SmolLM2 Transformer,
//! KV-cache interface, zero-allocation decode workspace, and deterministic sampler.

pub mod config;
pub mod error;
pub mod kv_cache;
pub mod llama;
pub mod safetensors;
pub mod sampler;

pub use config::{EosTokenIds, ModelConfig};
pub use error::{ModelError, Result};
pub use kv_cache::{DecodeWorkspace, KvCache};
pub use llama::LlamaModel;
pub use safetensors::{SafetensorsFile, SafetensorsStore, TensorMeta};
pub use sampler::{Sampler, SamplerConfig};
