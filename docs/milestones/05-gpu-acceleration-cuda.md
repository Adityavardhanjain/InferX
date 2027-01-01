# Milestone 5: GPU Acceleration (CUDA)

- **Phase:** 5 of 7
- **Prerequisites:** Completed Milestone 4 (`ComputeBackend` trait, `inferx-kernels` FFI contract, `Q8_0`/`Q4_0` block layouts)
- **Hardware Note:** Because the local development laptop (`Intel Core i7-1265U`) has no discrete NVIDIA GPU, Milestone 5 keeps 100% of host code compiling cleanly offline while isolating CUDA `.cu` compilation behind `--features cuda` and providing a reproducible cloud GPU runner (`scripts/run_cuda_bench.sh`) for T4 / L4 / A10G profiling with `Nsight Compute` (`ncu`).

---

## 1. Key GPU Systems Concepts

1. **Warp-Level Primitives (`__shfl_down_sync`):** Instead of slow shared-memory barriers on every reduction step, 32 threads in a warp exchange registers directly across the SIMD crossbar in 1–2 cycles for `RMSNorm` variance sums and `GEMV` dot products.
2. **Memory Coalescing & Hardware `__dp4a`:** On NVIDIA GPUs (SM 6.1+, including T4 `sm_75` and L4 `sm_89`), `__dp4a(a, b, c)` computes 4 INT8 multiply-accumulates in a single instruction. Assigning 1 warp per output row with 128-byte coalesced loads saturates HBM/GDDR6 bandwidth (`300 GB/s` on T4/L4).
3. **Host-Device Transfer Minimization:** Pinned host staging (`cudaHostAlloc`) and a pre-allocated device arena (`cudaMalloc`) eliminate per-step GPU allocations and keep weight tensors permanently resident in VRAM.
4. **Tiled Online-Softmax FlashDecoding (`flash_decode.cu`):** Streams KV-cache tokens through warp registers using Milakov & Gimelshein's $(m, \ell, \vec{o})$ recurrence without writing $[S_q, S_{kv}]$ score matrices to VRAM.

---

## 2. Exact Files Created

| Path | Responsibility |
| :--- | :--- |
| `kernels/include/inferx_cuda.h` | Narrow stateless `extern "C"` CUDA kernel & device-arena contract. |
| `kernels/cuda/device_arena.cu` | Device memory allocation, pinned staging, async H2D/D2H transfers, and `cudaGetDeviceProperties` query. |
| `kernels/cuda/ops_cuda.cu` | Warp-shuffle `RMSNorm`, split-half `RoPE`, `SwiGLU`, `__dp4a` `Q8_0`/`Q4_0` GEMV, and streaming GQA `causal_attention`. |
| `crates/inferx-kernels/src/cuda.rs` | `#[cfg(feature = "cuda")] CudaBackend` & `CudaBuffer` RAII wrapper + host-safe `cuda_compiled()` query. |
| `scripts/run_cuda_bench.sh` | One-command build, parity test, and `ncu` Nsight Compute roofline profiling script for cloud T4/L4 GPUs. |

---

## 3. Acceptance Criteria

- [x] **AC-1:** `kernels/cuda/*.cu` implement warp-shuffle `RMSNorm`, `RoPE`, `SwiGLU`, `__dp4a` `Q8_0`/`Q4_0` GEMV, and streaming GQA attention behind `inferx_cuda.h`.
- [x] **AC-2:** `crates/inferx-kernels/build.rs` compiles `.cu` sources via `nvcc` when `--features cuda` is enabled and skips cleanly on CPU-only hosts.
- [x] **AC-3:** `CudaBuffer` RAII wrapper enforces deterministic `cudaFree` drop semantics with zero leaks.
- [x] **AC-4:** Reproducible cloud GPU runner (`scripts/run_cuda_bench.sh`) ready for T4/L4 execution and `ncu` roofline capture.
