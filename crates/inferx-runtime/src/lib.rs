//! `inferx-runtime` — KV-cache memory architecture, eviction policies, and inference engine loop.

pub mod engine;
pub mod kv_cache;

pub use engine::{read_peak_rss_kib, GenerationMetrics, InferenceEngine};
pub use kv_cache::ContiguousKvCache;
