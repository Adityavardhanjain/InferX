# Milestone 7: Advanced Research — Paged KV-Cache & Speculative Decoding

- **Phase:** 7 of 7
- **Prerequisites:** Completed Milestones 3, 4, and 6 (`KvCache` trait, `CpuSimdBackend`, `ContinuousBatchScheduler`)

---

## 1. Key Research Papers & Systems Algorithms

1. **PagedAttention KV-Cache (Kwon et al., 2023 — vLLM):**
   - Contiguous KV-cache pre-allocation reserves `max_seq_len` per request, wasting **60–80% of memory** to internal & external fragmentation when sequence lengths vary.
   - `KvBlockPool` partitions KV memory into fixed-size physical blocks (`block_size = 16` tokens) allocated strictly on demand via an $O(1)$ free list, eliminating external fragmentation and bounding internal waste to $< \text{block\_size}$ tokens.
   - Reference-counted blocks (`ref_count`) unlock **zero-copy Copy-on-Write (CoW) Prefix Caching**: multiple requests sharing a system prompt map their logical block tables to the *same* physical blocks until tokens diverge.
2. **Lossless Speculative Decoding (Leviathan et al., 2023; Chen et al., 2023):**
   - Autoregressive decode is memory-bandwidth bound at $B = 1$: verifying $K + 1$ tokens in parallel costs nearly the same DRAM weight bandwidth as generating 1 token!
   - A small draft model proposes $K$ tokens sequentially; the target model verifies all $K + 1$ positions in a **single forward pass** and applies exact rejection sampling ($\min(1, p(x)/q(x))$, residual $\text{norm}(\max(0, p - q))$), **mathematically guaranteeing the exact target output distribution** while generating up to $K + 1$ tokens per target pass.

---

## 2. Exact Modules Created

| Path | Responsibility |
| :--- | :--- |
| `crates/inferx-model/src/llama.rs` | Adds `forward_cached_all_logits` returning `[seq_len, vocab_size]` logits for parallel target verification. |
| `crates/inferx-runtime/src/paged_kv.rs` | `KvBlockPool`, `PagedKvSequence`, `PagedKvHandle` (implementing `KvCache`), and Copy-on-Write `fork_prefix()`. |
| `crates/inferx-runtime/src/speculative.rs` | `SpeculativeDecoder` (greedy & stochastic rejection sampling + $O(1)$ KV rollback + acceptance telemetry). |
| `crates/inferx-runtime/tests/paged_kv_parity.rs` | Verifies bit-exact `0.000e0` logit parity across non-contiguous physical blocks, CoW prefix sharing, and fragmentation savings. |
| `crates/inferx-runtime/tests/speculative_parity.rs` | Verifies 100% lossless 24-token greedy equivalence and records `m07_paged_and_speculative.json`. |

---

## 3. Acceptance Criteria

- [x] **AC-1:** `PagedKvSequence` matches `ContiguousKvCache` bit-for-bit (`0.000e0` max diff, 16/16 tokens) across fragmented non-contiguous physical block IDs.
- [x] **AC-2:** `fork_prefix()` shares physical blocks (`ref_count == 2`) with zero data copy and performs Copy-on-Write cleanly upon divergence without corrupting the sibling sequence.
- [x] **AC-3:** `SpeculativeDecoder` reproduces the exact 24-token target sequence losslessly with $O(1)$ KV-cache rollback on both high-acceptance and partial-rejection cases.
