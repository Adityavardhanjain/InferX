//! Iteration-level Continuous Batching Scheduler (Orca, Yu et al. 2022) with
//! Chunked Prefill (Sarathi-Serve, Agrawal et al. 2024) and $O(1)$ KV-slot recycling.

use std::collections::VecDeque;

use inferx_core::ComputeBackend;
use inferx_model::{DecodeWorkspace, KvCache, LlamaModel, Result, Sampler, SamplerConfig};

use crate::kv_cache::ContiguousKvCache;

/// Monotonic unique identifier assigned to every submitted generation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

/// Terminal reason for a completed generation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Eos,
    MaxTokens,
    Cancelled,
}

/// Output emitted by a single scheduler iteration for an active request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepEvent {
    pub request_id: RequestId,
    pub token_id: Option<u32>,
    pub finished: Option<FinishReason>,
}

/// Scheduler capacity and chunking configuration.
#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    /// Maximum concurrent sequences holding active KV-cache slots.
    pub max_batch_size: usize,
    /// Maximum sequence length per KV-cache slot.
    pub max_seq_len: usize,
    /// Maximum prompt tokens processed in one prefill iteration (chunked prefill).
    pub max_prefill_chunk: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 4,
            max_seq_len: 512,
            max_prefill_chunk: 32,
        }
    }
}

#[derive(Debug)]
struct WaitingRequest {
    id: RequestId,
    prompt_ids: Vec<u32>,
    max_new_tokens: usize,
    sampler_cfg: SamplerConfig,
}

#[derive(Debug)]
enum SeqPhase {
    Prefilling { offset: usize },
    Decoding { last_token: u32 },
}

#[derive(Debug)]
struct ActiveSlot {
    id: RequestId,
    prompt_ids: Vec<u32>,
    max_new_tokens: usize,
    generated: usize,
    phase: SeqPhase,
    sampler: Sampler,
    kv_slot_idx: usize,
}

/// Iteration-level continuous batching scheduler managing a pre-allocated pool of KV-cache slots.
#[derive(Debug)]
pub struct ContinuousBatchScheduler {
    config: SchedulerConfig,
    next_id: u64,
    waiting: VecDeque<WaitingRequest>,
    active: Vec<ActiveSlot>,
    kv_pool: Vec<ContiguousKvCache>,
    free_kv_slots: Vec<usize>,
    workspace: DecodeWorkspace,
    completed_total: u64,
}

impl ContinuousBatchScheduler {
    /// Pre-allocate `config.max_batch_size` KV-cache slots and a shared chunked `DecodeWorkspace`.
    pub fn new(model: &LlamaModel, config: SchedulerConfig) -> Result<Self> {
        let max_batch = config.max_batch_size.max(1);
        let chunk = config.max_prefill_chunk.max(1);

        let mut kv_pool = Vec::with_capacity(max_batch);
        let mut free_kv_slots = Vec::with_capacity(max_batch);
        for i in 0..max_batch {
            kv_pool.push(ContiguousKvCache::for_model(model, config.max_seq_len)?);
            free_kv_slots.push(max_batch - 1 - i);
        }
        let workspace = DecodeWorkspace::new(model, chunk)?;

        Ok(Self {
            config: SchedulerConfig {
                max_batch_size: max_batch,
                max_prefill_chunk: chunk,
                ..config
            },
            next_id: 1,
            waiting: VecDeque::new(),
            active: Vec::with_capacity(max_batch),
            kv_pool,
            free_kv_slots,
            workspace,
            completed_total: 0,
        })
    }

    /// Enqueue a new generation request; admitted automatically as soon as a KV slot is free.
    pub fn submit(
        &mut self,
        prompt_ids: Vec<u32>,
        max_new_tokens: usize,
        sampler_cfg: SamplerConfig,
    ) -> RequestId {
        let id = RequestId(self.next_id);
        self.next_id += 1;
        self.waiting.push_back(WaitingRequest {
            id,
            prompt_ids,
            max_new_tokens,
            sampler_cfg,
        });
        id
    }

    /// Cancel a waiting or active request, immediately reclaiming its KV-cache slot if active.
    pub fn cancel(&mut self, target: RequestId) -> bool {
        if let Some(pos) = self.waiting.iter().position(|r| r.id == target) {
            self.waiting.remove(pos);
            return true;
        }
        if let Some(pos) = self.active.iter().position(|r| r.id == target) {
            let slot = self.active.swap_remove(pos);
            self.kv_pool[slot.kv_slot_idx].clear();
            self.free_kv_slots.push(slot.kv_slot_idx);
            self.completed_total += 1;
            return true;
        }
        false
    }

    /// Number of sequences currently holding active KV-cache slots.
    #[inline]
    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    /// Number of requests waiting in the admission queue.
    #[inline]
    pub fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    /// Total completed (finished or cancelled) requests since scheduler creation.
    #[inline]
    pub const fn completed_total(&self) -> u64 {
        self.completed_total
    }

    /// Returns `true` if there is any waiting or active work remaining.
    #[inline]
    pub fn has_work(&self) -> bool {
        !self.active.is_empty() || !self.waiting.is_empty()
    }

    /// Execute one iteration-level scheduling tick:
    /// 1. Admit queued requests into any available KV-cache slots.
    /// 2. Advance every active sequence by either one prefill chunk or one decode token.
    /// 3. Immediately recycle KV slots for finished sequences.
    pub fn step(
        &mut self,
        model: &LlamaModel,
        backend: &dyn ComputeBackend,
    ) -> Result<Vec<StepEvent>> {
        // 1. Admission control
        while let Some(kv_idx) = self.free_kv_slots.pop() {
            let Some(req) = self.waiting.pop_front() else {
                self.free_kv_slots.push(kv_idx);
                break;
            };
            self.kv_pool[kv_idx].clear();
            self.active.push(ActiveSlot {
                id: req.id,
                prompt_ids: req.prompt_ids,
                max_new_tokens: req.max_new_tokens,
                generated: 0,
                phase: SeqPhase::Prefilling { offset: 0 },
                sampler: Sampler::new(req.sampler_cfg),
                kv_slot_idx: kv_idx,
            });
        }

        let mut events = Vec::with_capacity(self.active.len());
        let mut finished_indices = Vec::new();

        // 2. Step every active sequence (chunked prefill interleaved with 1-token decode)
        for (idx, slot) in self.active.iter_mut().enumerate() {
            let kv = &mut self.kv_pool[slot.kv_slot_idx];

            if slot.max_new_tokens == 0 || slot.prompt_ids.is_empty() {
                events.push(StepEvent {
                    request_id: slot.id,
                    token_id: None,
                    finished: Some(FinishReason::MaxTokens),
                });
                finished_indices.push(idx);
                continue;
            }

            match slot.phase {
                SeqPhase::Prefilling { offset } => {
                    let end = (offset + self.config.max_prefill_chunk).min(slot.prompt_ids.len());
                    let chunk = &slot.prompt_ids[offset..end];
                    model.forward_cached_into(backend, chunk, kv, &mut self.workspace)?;

                    if end < slot.prompt_ids.len() {
                        // More prompt chunks remain; yield to decode sequences before next chunk!
                        slot.phase = SeqPhase::Prefilling { offset: end };
                    } else {
                        let next_tok = slot.sampler.sample(self.workspace.logits_f32());
                        slot.generated += 1;
                        let reason = if model.config().is_eos(next_tok) {
                            Some(FinishReason::Eos)
                        } else if slot.generated >= slot.max_new_tokens {
                            Some(FinishReason::MaxTokens)
                        } else {
                            None
                        };
                        events.push(StepEvent {
                            request_id: slot.id,
                            token_id: Some(next_tok),
                            finished: reason,
                        });
                        if reason.is_some() {
                            finished_indices.push(idx);
                        } else {
                            slot.phase = SeqPhase::Decoding {
                                last_token: next_tok,
                            };
                        }
                    }
                }
                SeqPhase::Decoding { last_token } => {
                    if kv.seq_len() >= kv.max_seq_len() {
                        let sink = 4.min(kv.seq_len().saturating_sub(1));
                        kv.evict_oldest(sink, 1)?;
                    }
                    let step_in = [last_token];
                    model.forward_cached_into(backend, &step_in, kv, &mut self.workspace)?;
                    let next_tok = slot.sampler.sample(self.workspace.logits_f32());
                    slot.generated += 1;
                    let reason = if model.config().is_eos(next_tok) {
                        Some(FinishReason::Eos)
                    } else if slot.generated >= slot.max_new_tokens {
                        Some(FinishReason::MaxTokens)
                    } else {
                        None
                    };
                    events.push(StepEvent {
                        request_id: slot.id,
                        token_id: Some(next_tok),
                        finished: reason,
                    });
                    if reason.is_some() {
                        finished_indices.push(idx);
                    } else {
                        slot.phase = SeqPhase::Decoding {
                            last_token: next_tok,
                        };
                    }
                }
            }
        }

        // 3. Immediately recycle KV slots for finished requests (reverse order preserves indices)
        for idx in finished_indices.into_iter().rev() {
            let slot = self.active.swap_remove(idx);
            self.kv_pool[slot.kv_slot_idx].clear();
            self.free_kv_slots.push(slot.kv_slot_idx);
            self.completed_total += 1;
        }

        Ok(events)
    }
}
