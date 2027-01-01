# Performance Report M01: `CpuRefBackend` Single-Thread Roofline Baseline

- **Date:** 2027-01-01
- **Host CPU:** `12th Gen Intel(R) Core(TM) i7-1265U` (2 Golden Cove P-cores + 8 Gracemont E-cores, 32 GiB RAM)
- **ISA Capabilities Present (Unused by `CpuRefBackend`):** `AVX2`, `FMA`, `F16C`, `AVX-VNNI`
- **Compiler:** `rustc 1.101.0` (`--release`, `opt-level = 3`, single thread)
- **Raw Artifact:** [`benchmarks/results/m01_ref_baseline.json`](../../benchmarks/results/m01_ref_baseline.json)

---

## 1. Raw Baseline Measurements

Shapes correspond directly to canonical **`Llama-3.2-1B`** layers (`hidden_dim = 2048`, `intermediate_dim = 8192`, `H_q = 32`, `H_kv = 8`, `head_dim = 64`):

| Kernel | Shape & Regime | DType | Median Latency (ms) | Throughput (GFLOP/s) | Effective Bandwidth (GB/s) |
| :--- | :--- | :---: | ---: | ---: | ---: |
| `gemm_prefill_64x2048x2048` | $[64, 2048] \times [2048, 2048]^T$ (Prefill $W_q$) | `F32` | `876.413` | `0.613` | `0.020` |
| `gemv_decode_1x2048x8192` | $[1, 2048] \times [8192, 2048]^T$ (Decode $W_{\text{gate}}$) | `F32` | `54.345` | `0.617` | `1.236` |
| `gemv_decode_1x2048x8192` | $[1, 2048] \times [8192, 2048]^T$ (Decode $W_{\text{gate}}$) | `F16` | `55.709` | `0.602` | `0.603` |
| `rmsnorm_512x2048` | $[512, 2048]$ | `F32` | `6.617` | `0.634` | `1.269` |
| `gqa_causal_attn_decode` | $S_q=1, S_{kv}=512, H_q=32, H_{kv}=8, d=64$ | `F32` | `4.710` | `0.890` | `0.449` |

---

## 2. Diagnostic Systems Analysis (Why the Baseline Is Slow)

A naive observer might expect `F16` `gemv_decode` ($33.55\text{ MB}$ weight footprint) to run $2\times$ faster than `F32` ($67.11\text{ MB}$ weight footprint). Instead, **`F16` is slightly slower (`55.71 ms` vs. `54.35 ms`) and achieves only `0.603 GB/s` (~1.4% of our laptop's ~42 GB/s practical DRAM bandwidth)**.

Why? Three distinct systems bottlenecks dominate `CpuRefBackend`:

1. **Per-Element Dynamic `DType` Branching Defeats Auto-Vectorization:**
   Calling `TensorView::read_f32(idx)` inside the innermost $K = 2048$ dot-product loop executes a `match self.dtype` branch on *every scalar multiply-add* ($1.67 \times 10^7$ iterations per GEMV). LLVM cannot hoist or vectorize across the polymorphic byte slice, emitting scalar `mulss`/`addss` (1 FLOP/instruction instead of 16 FLOPs/cycle via dual 256-bit `vfmadd231ps`).
2. **Software IEEE-754 `F16 -> F32` Bit Unpacking Cost:**
   Without hardware `F16C` (`vcvtph2ps`, which converts 8 `F16` lanes to 8 `F32` lanes in a single instruction), software exponent/subnormal bit manipulation adds ~10 scalar integer ALU ops per loaded weight—making `F16` compute-ALU-bound before memory bandwidth is ever stressed!
3. **Zero Register / L1 / L2 Cache Tiling in Prefill GEMM:**
   In `gemm_prefill_64x2048x2048` ($M=64$), the inner loop reloads the entire $16.7\text{ MB}$ weight matrix ($> 12\text{ MiB}$ L3 cache!) 64 separate times—once per query token row $i \in [0, 64)$—generating $64 \times 16.7\text{ MB} \approx 1.07\text{ GB}$ of actual DRAM traffic when optimal register/L2 blocking only needs $\sim 17\text{ MB}$!

---

## 3. Concrete Optimization Targets (Locked in for Phase 4)

These raw numbers establish the exact targets our Phase 4 C++20 `CpuSimdBackend` must beat:

- **Hoist `DType` dispatch outside kernel loops** and use **`F16C` (`_mm256_cvtph_ps`) + `AVX2` `FMA`**: target **$\ge 28\text{–}35\text{ GB/s}$** across cores on `gemv_decode_1x2048x8192` (`< 1.2 ms` in `F16`, a **$>45\times$ speedup**).
- **GotoBLAS-style L1/L2 cache blocking + register micro-kernel ($6 \times 16$ FMA)** on `gemm_prefill_64x2048x2048`: target **$> 80\text{–}120\text{ GFLOP/s}$** (`< 7 ms`, a **$>120\times$ speedup**).
