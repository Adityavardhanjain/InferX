# Milestone 4: CPU Performance Engineering

- **Phase:** 4 of 7
- **Target Duration:** Weeks 10–15
- **Prerequisites:** Completed Milestone 3 (`ContiguousKvCache`, `DecodeWorkspace`, zero-alloc decode gate, and Milestone 1 baseline `0.60 GFLOP/s` recorded)

---

## 1. Learning Prerequisites & Technical Concepts

1. **Roofline Bottleneck Removal (Addressing Milestone 1 Findings):**
   - In Milestone 1, `CpuRefBackend` hit only `0.61 GFLOP/s` and `0.60 GB/s` on `F16` decode GEMV because per-element `match dtype` branching and software `F16 -> F32` bit-unpacking blocked LLVM vectorization.
   - Moving numerical hot loops into stateless C++20 micro-kernels (`kernels/cpu/`) hoists `DType` dispatch outside loops and maps directly onto your `i7-1265U`'s hardware SIMD units.
2. **Alder Lake `i7-1265U` SIMD & Cache Architecture:**
   - **`AVX2` + `FMA`:** 256-bit YMM registers holding 8 `f32` lanes; `_mm256_fmadd_ps` executes 16 FLOPs per instruction. Register-tiling (`4x4` / `4x1` independent YMM accumulators) hides FMA's 4-cycle latency and increases arithmetic intensity by reusing loaded `A` rows across multiple `B` weight rows.
   - **`F16C` (`_mm256_cvtph_ps`):** Hardware instruction converting 8 `F16` elements into 8 `F32` lanes in a single vector op, immediately halving DRAM bandwidth for `F16` weights while preserving `F32` FMA accumulation.
   - **`AVX-VNNI` (`_mm256_dpbusd_epi32`):** Hardware 256-bit INT8 dot-product accumulation (32 INT8 MACs = 64 INT8 OPs per instruction) for block-quantized `Q8_0` and `Q4_0` inference.
3. **Hybrid P-Core / E-Core Parallelism:**
   - Intel Core i7-1265U combines **2 fast Golden Cove P-cores** (4 threads) with **8 slower Gracemont E-cores** (8 threads). Static equal partitioning stalls fast P-cores waiting on slower E-cores; a persistent `SpinWaitThreadPool` using `std::atomic<size_t>` dynamic row-tile stealing balances load automatically across asymmetric cores.
4. **Symmetric Block Quantization (`Q8_0` & `Q4_0`):**
   - Grouping every 32 contiguous weights into a block sharing one `f32` scale factor $s = \max_i |w_i| / q_{\max}$ compresses weights by **$3.56\times$ (`Q8_0`: 36B/32 weights)** or **$6.4\times$ (`Q4_0`: 20B/32 weights)**—directly lifting the memory-bandwidth decode ceiling!

---

## 2. Recommended Reading

- Goto & van de Geijn (2008), *Anatomy of High-Performance Matrix Multiplication* (ACM TOMS) — register micro-kernels & L1/L2/L3 cache blocking.
- Dettmers et al. (2022), *LLM.int8()* & Frantar et al. (2022), *GPTQ* — outlier sensitivity & group-wise quantization motivation.
- Intel Intrinsics Guide (`_mm256_fmadd_ps`, `_mm256_cvtph_ps`, `_mm256_dpbusd_epi32`, `_mm256_maddubs_epi16`).

---

## 3. Exact Modules to Create

| Path | Responsibility |
| :--- | :--- |
| `kernels/include/inferx_kernels.h` | Pure C99/C++20 stateless FFI contract (`extern "C"`, zero heap allocs). |
| `kernels/cpu/thread_pool.hpp` | Persistent C++20 thread pool with atomic dynamic row-tile work-stealing for hybrid P+E cores. |
| `kernels/cpu/gemm_avx2.cpp` | Register-tiled `AVX2 + FMA` `F32` GEMM/GEMV and `F16C + AVX2 + FMA` `F16` GEMM/GEMV with runtime CPUID dispatch. |
| `kernels/cpu/quant_vnni.cpp` | `Q8_0` & `Q4_0` block quantizers and `AVX-VNNI` (`_mm256_dpbusd_epi32`) / `AVX2` quantized GEMV kernels. |
| `kernels/cpu/ops_avx2.cpp` | Vectorized `AVX2 + FMA` `rmsnorm`, `silu_mul`, and streaming online-softmax GQA `causal_attention`. |
| `crates/inferx-kernels/` | `build.rs` compiling C++20 kernels + `CpuSimdBackend` implementing `ComputeBackend` + Rust `Q8_0`/`Q4_0` wrappers. |
| `crates/inferx-kernels/tests/simd_parity.rs` | Verifies `CpuSimdBackend` against all M01 PyTorch golden fixtures, M02/M03 mini-Llama KV-cache parity, and `Q8_0`/`Q4_0` accuracy. |
| `crates/inferx-kernels/tests/simd_roofline_bench.rs` | Measures speedup vs. M01 `CpuRefBackend`, `F32/F16/Q8_0/Q4_0` bandwidth, and 1–12 thread P/E-core scaling on `i7-1265U`. |

---

## 4. Acceptance Criteria

- [x] **AC-1 (Zero-Allocation Stateless FFI):** All C++20 kernels compile with `-std=c++20 -O3 -fno-exceptions -fno-rtti -Wall -Wextra -Werror` and link cleanly behind `inferx_kernels.h` with runtime CPUID dispatch.
- [x] **AC-2 (100% Parity vs. `CpuRefBackend` & PyTorch):** `CpuSimdBackend` passes all M01 `F32`/`F16`/`BF16` PyTorch golden fixtures and M02/M03 end-to-end KV-cached generation parity (`16/16` identical tokens).
- [x] **AC-3 (Quantization Accuracy):** `Q8_0` GEMV achieves cosine similarity `0.9999995` ($\ge 0.9999$) and `Q4_0` GEMV achieves `0.9999126` ($\ge 0.99$) vs. `F32` reference.
- [x] **AC-4 (Massive Measured Speedup & P/E-Core Scaling Report):** Raw telemetry recorded in `benchmarks/results/m04_simd_quant_roofline.json` and `docs/performance-reports/m04-cpu-simd-quantization-roofline.md` (`583.2x` prefill GEMM, `73.1x` `F16` decode GEMV, `154x` `Q8_0`, `473.9x` `Q4_0` on `i7-1265U`).
- [x] **AC-5 (CLI & CI Integration):** `inferx generate` supports `--backend simd` (default) vs. `--backend ref`, and all workspace lints/tests pass cleanly.
