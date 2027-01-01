# ADR-0001: Hybrid Rust Control Plane with Stateless C++20 SIMD and CUDA Kernels

- **Status:** Proposed (Awaiting Phase 1 Sign-Off)
- **Date:** 2027-01-01
- **Deciders:** InferX Core Engineering

## Context

InferX aims to implement a high-performance, research-oriented LLM inference engine from scratch without wrapping existing inference runtimes (`ggml`, `llama.cpp`, `vLLM`, `ONNX Runtime`). We must balance:

1. **Systems Safety & Complexity Management:** Zero-copy `mmap` weight lifetimes, 64-byte aligned activation arenas, PagedAttention logical-to-physical block tables, continuous batching queues, and SSE streaming require deterministic lifetime safety and fearless concurrency.
2. **Low-Level Hardware Exploitation:** Peak CPU and GPU efficiency demands direct control over cache-blocked micro-kernels, `AVX2` + `FMA` + `F16C` + `AVX-VNNI` vector intrinsics, and CUDA `.cu` warp/shared-memory kernels inspectable with `Nsight Compute`.
3. **Scientific Verifiability:** Every operator and quantized representation requires bit-accurate or tolerance-bounded verification against established PyTorch/HuggingFace reference models.

## Options Considered

### Option A: Pure C++20
- **Advantages:** Direct access to SIMD intrinsics and `nvcc` CUDA compilation with zero FFI boundary.
- **Disadvantages:** High cognitive and debugging overhead for stateful control-plane components (block tables, dynamic request eviction, async streaming, binary parser fuzz-safety). Memory-safety bugs distract from numerical optimization.

### Option B: Pure Rust
- **Advantages:** Unified `cargo` build, memory safety, expressive traits and algebraic enums.
- **Disadvantages:** Verbose `std::arch` intrinsics compared to C++20 template micro-kernels; non-native CUDA kernel authoring and profiling workflow compared to standard `.cu` C++/CUDA toolchains.

### Option C: Rust Control Plane + Stateless C++20/CUDA Kernels via Narrow C-ABI + Out-of-Band Python Validation (Chosen)
- **Advantages:** Assigns each language exclusively to the layer where it excels while keeping Python completely out of the runtime binary.
- **Disadvantages:** Multi-language build (`cargo` + `cc`/`cmake`). Mitigated via a strict **Zero-Ownership FFI Contract**.

## Decision

We adopt **Option C** subject to four non-negotiable architectural invariants:

1. **Rust Owns All Allocations:** Every tensor buffer, arena, and KV-cache block is allocated and freed in Rust (with 64-byte alignment).
2. **Zero-Allocation, Exception-Free FFI (`extern "C"`):** C++20 and CUDA entrypoints accept flat aligned pointers, dimensions, and strides, perform stateless numerical computation, allocate zero heap memory (`malloc`/`new` forbidden), and are marked `noexcept` returning integer status codes.
3. **Reference-First Development:** Every operator in `ComputeBackend` is first implemented in pure safe Rust (`CpuRefBackend`) and verified against PyTorch golden fixtures before any C++20 SIMD or CUDA optimization is written.
4. **Out-of-Band Python:** Python is restricted to `python/` for deterministic fixture generation, parity verification, external baseline comparisons, and roofline plotting.

## Consequences

- **Positive:** Near-zero risk of cross-language memory leaks or use-after-free; clean hardware backend swapping (`CpuRefBackend`, `CpuSimdBackend`, `CudaBackend`); clear separation between mathematical specification and hardware-specific optimization.
- **Negative:** Requires both a Rust toolchain (`rustup`) and a C++20 compiler (`clang++`/`g++`) in CI and local development (`nvcc` optional behind `--features cuda`).
