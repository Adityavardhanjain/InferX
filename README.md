# InferX

**Research-oriented, high-performance LLM inference engine built from scratch.**

> **Operating Principle:** *Build, understand, measure, optimize, repeat.*

InferX is a ground-up systems engineering project exploring the mathematical, memory, compiler/SIMD, GPU, and scheduling internals of modern Large Language Model inference—without wrapping external inference engines.

---

## Core Design Philosophy

1. **Zero Black Boxes:** Every critical subsystem—64-byte aligned tensor arenas, zero-copy `mmap` Safetensors loading, Byte-Level BPE tokenization, cache-blocked SIMD & CUDA kernels, Paged KV-Cache management, continuous batching, and speculative decoding—is built, derived, and benchmarked from first principles.
2. **Hardware-Aware Engineering:** Designed for rigorous local development and roofline benchmarking on consumer CPU hardware (`AVX2` + `FMA` + `F16C` + `AVX-VNNI`, hybrid P/E-core topologies), with modular backend dispatch extending to CUDA GPUs.
3. **Strict Language Boundaries:**
   - **Rust (`crates/*`):** Memory ownership, arenas, zero-copy weight loading, BPE runtime, KV-cache block allocators, iteration-level scheduler, and benchmarking harness.
   - **C++20 (`kernels/cpu/*`):** Stateless, zero-allocation SIMD micro-kernels (`AVX2`, `FMA`, `F16C`, `AVX-VNNI`) invoked across a narrow `extern "C"` ABI.
   - **CUDA (`kernels/cuda/*`):** Stateless GPU execution kernels behind the `ComputeBackend` trait.
   - **Python (`python/*`):** Strictly out-of-band PyTorch golden fixture generation, numerical parity verification, and roofline visualization.
4. **Scientific Rigor:** Every optimization starts from an auditable pure-Rust mathematical reference (`CpuRefBackend`), enforces automated numerical parity gates against PyTorch, and preserves raw benchmark telemetry alongside hardware manifests.

---

## Roadmap

| Phase | Focus | Status |
| :--- | :--- | :---: |
| **Phase 0** | Feasibility Assessment, Architecture Blueprint & ADR-0001 | Done |
| **Phase 1** | Mathematical & Tensor Foundations (`DType`, 64B Arena, `TensorView`, `CpuRefBackend`, PyTorch Parity) | Done |
| **Phase 2** | Minimal Inference Runtime (`mmap` Safetensors, Byte-BPE, `SmolLM2` / `Llama-3.2` Forward & Decode CLI) | Done |
| **Phase 3** | Memory Architecture & Benchmarking (`inferx-bench`, Contiguous KV-Cache, Zero-Alloc Arena Reuse) | Done |
| **Phase 4** | CPU Performance Engineering (C++20 `AVX2`/`F16C`/`AVX-VNNI` GEMM/GEMV, Tiled Online-Softmax Attention, `Q8_0`/`Q4_0`) | Done |
| **Phase 5** | GPU Acceleration (`CudaBackend`, Pinned Staging, Custom Quantized GEMV & FlashDecoding Kernels) | Done |
| **Phase 6** | Production-Oriented Inference (Continuous Batching, Chunked Prefill, Concurrent HTTP/SSE Streaming) | Done |
| **Phase 7** | Advanced Research (Paged KV-Cache Block Allocator + CoW Prefix Sharing, Lossless Speculative Decoding) | Done |

---

## Documentation

- [System Architecture & Feasibility Blueprint](docs/architecture/00-blueprint.md)
- [ADR-0001: Hybrid Rust Control Plane + Stateless C++20/CUDA Kernels](docs/adr/0001-hybrid-rust-cpp-cuda-architecture.md)
- [Milestone 1: Mathematical & Tensor Foundations](docs/milestones/01-mathematical-and-tensor-foundations.md)
- [Milestone 2: Minimal Inference Runtime](docs/milestones/02-minimal-inference-runtime.md)
- [Milestone 3: Memory Architecture & Benchmarking](docs/milestones/03-memory-architecture-and-benchmarking.md)
- [Milestone 4: CPU Performance Engineering](docs/milestones/04-cpu-performance-engineering.md)
- [Milestone 5: GPU Acceleration (CUDA)](docs/milestones/05-gpu-acceleration-cuda.md)
- [Milestone 6: Production-Oriented Inference (Continuous Batching & SSE)](docs/milestones/06-production-continuous-batching.md)
- [Milestone 7: Paged KV-Cache & Speculative Decoding](docs/milestones/07-paged-kv-cache-and-speculative-decoding.md)
- [Performance Report M01: `CpuRefBackend` Roofline Baseline](docs/performance-reports/m01-ref-roofline-baseline.md)
- [Performance Report M03: KV-Cache Memory Architecture & Scaling](docs/performance-reports/m03-kv-cache-memory-and-scaling.md)
- [Performance Report M04: C++20 SIMD, `AVX-VNNI` Quantization & Hybrid P/E-Core Roofline](docs/performance-reports/m04-cpu-simd-quantization-roofline.md)

---

## License

Licensed under the [MIT License](LICENSE).
