# Milestone 3: Memory Architecture & Benchmarking

- **Phase:** 3 of 7
- **Target Duration:** Weeks 7–9
- **Prerequisites:** Completed Milestone 2 (`inferx-tokenizer`, `inferx-model`, `inferx-cli` passing all 5 acceptance criteria)

---

## 1. Learning Prerequisites & Technical Concepts

1. **Autoregressive Complexity: Stateless $O(S^2)$ vs. KV-Cached $O(S)$:**
   - Without a KV-cache, generating $G$ tokens after a prompt of length $P$ recomputes $Q, K, V$, attention, and FFN across all $P + t$ tokens at every step $t \in [0, G)$, scaling as $\mathcal{O}\left((P + G)^2 \cdot D^2\right)$!
   - Because causal attention guarantees token $t$'s key $k_t$ and value $v_t$ **never depend on future tokens $> t$**, caching $(K_l, V_l)$ per layer reduces each decode step to a single-token forward pass (`seq_q = 1`, `start_pos = cur_len`), dropping total linear projection work per step to $\mathcal{O}(1)$ and attention work to $\mathcal{O}(S)$!
2. **KV-Cache Memory Sizing Formula:**
   $$\text{Bytes}_{\text{KV}} = 2 \times L \times S_{\max} \times H_{kv} \times d_{\text{head}} \times b_{\text{elem}}$$
   Notice how **Grouped-Query Attention (GQA)** directly shrinks KV-cache memory by $H_q / H_{kv}$ ($4\times$ on `Llama-3.2-1B` where $H_q=32, H_{kv}=8$):
   - `Llama-3.2-1B` ($L=16, H_{kv}=8, d=64, \text{F16}$): $2 \times 16 \times 8 \times 64 \times 2 = 32\text{ KiB/token}$ ($64\text{ MiB}$ at $S=2048$).
3. **Zero-Allocation Decode Loop & Hidden Allocators:**
   - Even when activations live in `BumpArena`, subtle heap allocations sneak into hot loops (`format!()` weight-key strings, `HashMap` lookups, small temporary `Vec`s in `rope_inplace`, per-step `TensorBuf::zeros` for residual/logits).
   - Pre-binding layer weight views at load time, pre-allocating a reusable `DecodeWorkspace`, and verifying with a custom counting `GlobalAlloc` proves **zero heap allocations per decode token**.
4. **KV-Cache Reuse & Sliding-Window Eviction:**
   - $O(1)$ `clear()` and `truncate(new_len)` enable zero-syscall memory reuse across requests and speculative-decoding rollbacks.
   - Sink-preserving eviction (`evict_oldest(keep_sink, drop_count)`, inspired by *StreamingLLM*, Xiao et al., 2023) prevents OOM on infinite streams.
5. **Reproducible Systems Benchmarking:**
   - Separating **Load Time**, **Prefill Throughput / TTFT**, **Decode Throughput / TPOT**, **Peak RSS (`VmHWM`)**, and **KV/Arena footprint** with hardware metadata and zero fabricated numbers.

---

## 2. Recommended Reading

- Pope et al. (2022), *Efficiently Scaling Transformer Inference* — Section 2 & 3 (KV-cache memory footprint & prefill vs. decode arithmetic intensity).
- Xiao et al. (2023), *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM) — why keeping initial sink tokens stabilizes sliding-window KV eviction.
- Linux `/proc/[pid]/status` documentation (`VmRSS`, `VmHWM`) for accurate peak physical memory profiling.

---

## 3. Exact Modules to Create / Update

| Crate / File | Responsibility |
| :--- | :--- |
| `crates/inferx-core/src/ops_ref/rope.rs` | Replace heap `Vec<f32>` `inv_freq` with stack fast-path (`[f32; 128]`) for zero-alloc decode. |
| `crates/inferx-model/src/llama.rs` | Pre-resolve `LayerWeightKeys` / zero-`format!` weight access, add `DecodeWorkspace` and `forward_cached_into` (`start_pos`, `kv_cache`). |
| `crates/inferx-runtime/src/kv_cache.rs` | 64B-aligned `ContiguousKvCache` with `append_layer`, `layer_views`, `clear`, `truncate`, and sink-preserving `evict_oldest`. |
| `crates/inferx-runtime/src/engine.rs` | `InferenceEngine` managing prefill -> cached decode loop, `DecodeWorkspace`, and telemetry (`GenerationMetrics`). |
| `crates/inferx-runtime/tests/kv_cache_parity.rs` | Proves cached prefill+decode matches stateless recomputation identically across `tied_f32` and `untied_f16`. |
| `crates/inferx-runtime/tests/zero_alloc_decode.rs` | Custom `GlobalAlloc` counter proving **0 heap allocations** during autoregressive decode steps. |
| `crates/inferx-bench/src/main.rs` | Reproducible CLI benchmark runner measuring TTFT, TPOT, Prefill/Decode tok/s, `VmHWM` peak RSS, and Uncached vs. Cached $O(S^2) \to O(S)$ scaling. |

---

## 4. Acceptance Criteria

- [x] **AC-1 (Exact KV-Cache Parity):** Prefill + 16-step cached decode matches stateless Milestone 2 logits (`0.000e0` max diff on both `F32` and `F16`) and produces 100% identical greedy tokens.
- [x] **AC-2 (Zero Heap Allocations During Decode):** `CountingAlloc` integration test confirms **0 heap allocations (`0` bytes)** inside the decode forward pass after workspace warmup.
- [x] **AC-3 (Eviction & Reuse):** Unit tests verify `clear()`, `truncate()`, and sink-preserving `evict_oldest()` maintain exact contiguous data integrity and bounds safety.
- [x] **AC-4 (Empirical $O(S^2)$ vs. $O(S)$ Scaling Report):** `inferx-bench` records raw JSON telemetry in `benchmarks/results/m03_kv_cache_scaling.json` and `docs/performance-reports/m03-kv-cache-memory-and-scaling.md` (`58.81x` speedup at 128 tokens on `i7-1265U`).
- [x] **AC-5 (CLI & CI Green):** `inferx generate` uses KV-cache by default (with `--no-kv-cache` toggle) and all workspace lints/tests pass.
