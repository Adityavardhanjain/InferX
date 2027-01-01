//! `inferx-runtime` — KV-cache memory architecture (contiguous & PagedAttention),
//! iteration-level continuous batching scheduler, and lossless speculative decoding.

pub mod engine;
pub mod kv_cache;
pub mod paged_kv;
pub mod scheduler;
pub mod speculative;

pub use engine::{read_peak_rss_kib, GenerationMetrics, InferenceEngine};
pub use kv_cache::ContiguousKvCache;
pub use paged_kv::{KvBlockPool, PagedKvHandle, PagedKvSequence};
pub use scheduler::{
    ContinuousBatchScheduler, FinishReason, RequestId, SchedulerConfig, StepEvent,
};
pub use speculative::{SpeculativeConfig, SpeculativeDecoder, SpeculativeStats};
