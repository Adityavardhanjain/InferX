# Performance Report M03: KV-Cache Memory Architecture & $O(S^2) \to O(S)$ Scaling

- **Date:** 2027-01-01
- **Host CPU:** `12th Gen Intel(R) Core(TM) i7-1265U`
- **Backend:** `CpuRefBackend` (`--release`, single thread)
- **Checkpoint:** `fixtures/m02_mini_llama/tied_f32` (`F32`, 2 layers, `hidden=64`, `H_q=4`, `H_kv=2`, `head_dim=16`, `prompt_len=16`)
- **Raw Artifact:** [`benchmarks/results/m03_kv_cache_scaling.json`](../../benchmarks/results/m03_kv_cache_scaling.json)

---

## 1. Raw Empirical Scaling Results

| Generated Tokens ($G$) | Uncached $O(S^2)$ Total (ms) | KV-Cached $O(S)$ Total (ms) | Speedup | Cached TPOT (ms) | Decode Throughput (tok/s) | KV-Cache Footprint (KiB) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16` | `119.72` | `10.93` | **`10.95x`** | `0.388` | `2576.2` | `88.00` |
| `32` | `323.20` | `17.58` | **`18.39x`** | `0.399` | `2503.5` | `88.00` |
| `64` | `1038.07` | `30.34` | **`34.22x`** | `0.404` | `2474.1` | `88.00` |
| `128` | `3582.68` | `60.92` | **`58.81x`** | `0.438` | `2281.6` | `88.00` |

---

## 2. Key Architectural Findings

1. **Quadratic vs. Linear Scaling Confirmed:**
   - Doubling generation length from `64` to `128` tokens increased uncached latency by **`3.45x`** (`1038.07 ms -> 3582.68 ms`), reflecting redundant recomputation of all prior projections and attention scores.
   - With `ContiguousKvCache`, doubling from `64` to `128` tokens increased total latency by **`2.01x`** (`30.34 ms -> 60.92 ms`), keeping TPOT nearly constant (`0.404 ms -> 0.438 ms`, with the tiny $+0.034\text{ ms}$ drift coming purely from the $O(S)$ attention scan over cached keys/values).
2. **Bit-Exact Numerical Equivalence:**
   - Across 16 consecutive decode steps on both `tied_f32` and `untied_f16`, `ContiguousKvCache` produced **`0.000e0` max logit difference** and **16/16 identical tokens** compared to stateless recomputation.
3. **Zero-Allocation Decode Proof:**
   - Removing hidden heap allocations (stack-allocating `inv_freq` in `rope_inplace`, pre-resolving `LayerWeightKeys` at model load time, and routing residual + logits buffers through `DecodeWorkspace`) achieved **`0` heap allocations (`0` bytes)** across 16 decode steps under `CountingAlloc`.
