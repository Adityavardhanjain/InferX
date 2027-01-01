<div align="center">

# ⚡ InferX

**A High-Performance, Research-Oriented LLM Inference Engine Built From First Principles**

*Rust Systems Control Plane · Stateless C++20 `AVX2`/`F16C`/`AVX-VNNI` Micro-Kernels · CUDA Kernels · Zero Wrapper Dependencies*

[![CI](https://github.com/Adityavardhanjain/InferX/actions/workflows/ci.yml/badge.svg)](https://github.com/Adityavardhanjain/InferX/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.85%2B-orange.svg)](rust-toolchain.toml)
[![C++20](https://img.shields.io/badge/C%2B%2B20-AVX2%20%7C%20F16C%20%7C%20AVX--VNNI-00599C.svg)](kernels/cpu/)
[![CUDA](https://img.shields.io/badge/CUDA-__dp4a%20%7C%20FlashDecoding-76B900.svg)](kernels/cuda/)

[**Architecture Blueprint**](docs/architecture/00-blueprint.md) ·
[**Performance Reports**](docs/performance-reports/m04-cpu-simd-quantization-roofline.md) ·
[**ADR-0001**](docs/adr/0001-hybrid-rust-cpp-cuda-architecture.md) ·
[**Milestones 1–7**](docs/milestones/01-mathematical-and-tensor-foundations.md)

</div>

---

## Why InferX?

Most "LLM engines" wrap `llama.cpp`, `ONNX Runtime`, `vLLM`, or `PyTorch`. **InferX wraps none of them.**

Every critical subsystem—64-byte cache-line aligned arenas, zero-copy `mmap` Safetensors loading, Byte-Level BPE tokenization, cache-tiled `AVX2`/`F16C`/`AVX-VNNI` and CUDA kernels, **PagedAttention** with Copy-on-Write prefix caching, **Orca-style continuous batching** with chunked prefill, **HTTP/SSE streaming**, and **lossless speculative decoding**—is built from scratch, verified numerically against PyTorch, and benchmarked against hardware roofline ceilings.

> **Operating Principle:** *Build, understand, measure, optimize, repeat.*

---

## Headline Empirical Results

Measured on a consumer laptop (**12th Gen Intel Core i7-1265U**: 2 P-cores + 8 E-cores, `AVX2 + FMA + F16C + AVX-VNNI`, 12 MiB L3, 32 GiB RAM) using canonical **`Llama-3.2-1B`** layer shapes (`hidden=2048`, `intermediate=8192`, `H_q=32`, `H_kv=8`, `head_dim=64`):

| Benchmark / Engineering Gate | Baseline (`CpuRef` / Uncached) | Optimized (`InferX`) | Gain / Verification |
| :--- | ---: | ---: | :--- |
| **Prefill GEMM** (`64×2048×2048`, `F32`) | `876.41 ms` (`0.61 GFLOP/s`) | **`1.503 ms` (`357.28 GFLOP/s`)** | **`583.2×` speedup** |
| **Decode GEMV** (`1×2048×8192`, `F16` via `F16C`) | `55.71 ms` (`0.60 GB/s`) | **`0.762 ms` (`44.07 GB/s`)** | **`73.1×` speedup** (DRAM saturated) |
| **Quantized Decode** (`Q8_0`, `AVX-VNNI`) | `55.71 ms` (`F16` ref) | **`0.362 ms` (`92.78 GFLOP/s`)** | **`154.0×` speedup** · `cos = 0.9999995` |
| **Quantized Decode** (`Q4_0`, `AVX-VNNI`) | `55.71 ms` (`F16` ref) | **`0.118 ms` (`285.44 GFLOP/s`)** | **`473.9×` speedup** · `cos = 0.9999126`* |
| **GQA Causal Attention** ($S_{kv}=512, 4:1$ GQA) | `4.710 ms` | **`0.086 ms` (`48.68 GFLOP/s`)** | **`54.7×` speedup** |
| **KV-Cache Scaling** (128 generated tokens) | `3582.68 ms` ($O(S^2)$) | **`60.92 ms`** ($O(S)$) | **`58.8×` speedup** · `0.000e0` diff |
| **Decode Heap Allocations** (16 steps, `CountingAlloc`) | Per-step allocs | **`0` allocs (`0` bytes)** | Proven via `#[global_allocator]` |
| **PagedAttention + CoW Prefix Sharing** | Contiguous KV | **Bit-exact (`0.000e0` diff)** | `0` leaked physical blocks |
| **Lossless Speculative Decoding** (`K=4`) | 24 target passes | **6 target passes (`4.00` tok/pass)** | **24 / 24 exact** target tokens |

*\*Honest Hardware Note: At `10.5 MB`, the `Q4_0` weight matrix fits inside the `i7-1265U`'s `12 MiB` L3 cache (`89.5 GB/s`), whereas DRAM-resident `F32` (`67.1 MB`) and `F16` (`33.6 MB`) saturate `~44–47 GB/s` of true dual-channel DRAM bandwidth. Full raw JSON telemetry and analysis live in [`benchmarks/results/`](benchmarks/results/) and [`docs/performance-reports/`](docs/performance-reports/).*

---

## System Architecture

```mermaid
flowchart TD
    subgraph Edge["Interfaces"]
        CLI["inferx-cli<br/>(inspect · streaming generate)"]
        SRV["inferx-server<br/>(HTTP/1.1 · SSE /v1/generate)"]
        BENCH["inferx-bench<br/>(TTFT · TPOT · VmHWM RSS)"]
    end

    subgraph Runtime["inferx-runtime (Rust Control Plane)"]
        SCHED["ContinuousBatchScheduler<br/>(Orca Iteration-Level + Chunked Prefill)"]
        KV["KV-Cache Layer<br/>(Contiguous + PagedAttention CoW BlockPool)"]
        SPEC["SpeculativeDecoder<br/>(Lossless Draft-Verify + O(1) Rollback)"]
        TOK["inferx-tokenizer<br/>(From-Scratch Byte-Level BPE + UTF-8 Streamer)"]
    end

    subgraph Model["inferx-model & inferx-core"]
        LLAMA["LlamaModel (SmolLM2 / Llama-3.2 / Qwen2)<br/>Zero-Copy mmap Safetensors · Pre-Bound Weights"]
        CORE["64B AlignedBuffer · BumpArena · Rank 1–4 TensorView<br/>ComputeBackend Trait"]
    end

    subgraph Kernels["Stateless Zero-Alloc Compute Backends (ADR-0001)"]
        REF["CpuRefBackend<br/>(Pure Rust Math Oracle)"]
        SIMD["CpuSimdBackend (C++20)<br/>AVX2 · FMA · F16C · AVX-VNNI · Hybrid P/E Pool"]
        CUDA["CudaBackend (.cu)<br/>Warp-Shuffle · __dp4a · FlashDecoding"]
    end

    CLI --> Runtime
    SRV --> SCHED
    BENCH --> Runtime
    SCHED --> KV
    SCHED --> LLAMA
    SPEC --> LLAMA
    Runtime --> TOK
    LLAMA --> CORE
    CORE --> REF
    CORE --> SIMD
    CORE --> CUDA
```

### Engineering Highlights Worth Reading in the Code

- **Compile-Time Use-After-Reset Prevention ([`alloc.rs`](crates/inferx-core/src/alloc.rs)):** `BumpArena::alloc_bytes(&self)` carves provably disjoint 64-byte aligned mutable slices via `Cell<usize>` and raw pointer provenance, while `BumpArena::reset(&mut self)` requires an exclusive borrow—making use-after-reset impossible at compile time.
- **Hybrid Alder Lake P-Core / E-Core Work-Stealing ([`thread_pool.hpp`](kernels/cpu/thread_pool.hpp)):** Atomic dynamic row-tile stealing balances fast Golden Cove P-cores and slower Gracemont E-cores automatically—empirically confirming `10` physical cores (`0.126 ms`) outperform `12` SMT threads (`0.132 ms`) due to Hyper-Threading execution-port contention.
- **Zero-Wrapper FFI Safety ([ADR-0001](docs/adr/0001-hybrid-rust-cpp-cuda-architecture.md)):** Rust owns 100% of memory lifetimes. C++20 and CUDA kernels are stateless, compiled with `-fno-exceptions -fno-rtti -Wall -Wextra -Werror`, never allocate heap memory, and dispatch via runtime CPUID (`__builtin_cpu_supports`).
- **Zero-Copy PagedAttention Prefix Sharing ([`paged_kv.rs`](crates/inferx-runtime/src/paged_kv.rs)):** `fork_prefix()` shares physical KV blocks (`ref_count += 1`) across requests sharing a system prompt and performs Copy-on-Write only on the partially-filled tail block upon divergence.

---

## 60-Second Quick Start

### Prerequisites
- Rust `1.85+` (`rustup`)
- C++20 compiler (`g++` or `clang++`)
- Python `3.10+` with CPU `torch`, `numpy`, `pytest` *(only for regenerating PyTorch golden parity fixtures)*

### 1. Run the Full Verification Suite (All 8 Crates + PyTorch Parity)
```bash
git clone https://github.com/Adityavardhanjain/InferX.git
cd InferX

# Export deterministic PyTorch golden fixtures & run fmt + strict clippy + all unit/integration tests
make all
```

### 2. Run Streaming Inference via CLI
```bash
# Inspect any HuggingFace Llama / SmolLM2 Safetensors checkpoint
cargo run --release --bin inferx -- inspect fixtures/m02_mini_llama/tied_f32

# Stream tokens using AVX2/F16C SIMD + KV-cache (compare with --backend ref or --no-kv-cache)
cargo run --release --bin inferx -- generate fixtures/m02_mini_llama/tied_f32 \
  --prompt "hello world! InferX" --max-tokens 16 --temperature 0.0 --backend simd
```

### 3. Launch the Continuous-Batching HTTP / SSE Server
```bash
cargo run --release --bin inferx-server -- fixtures/m02_mini_llama/tied_f32 --addr 127.0.0.1:8080 --max-batch 8

# In another terminal, stream tokens in real time via Server-Sent Events:
curl -N -X POST http://127.0.0.1:8080/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"hello world! InferX","max_tokens":16,"temperature":0.0,"stream":true}'
```

### 4. Reproduce Roofline & Scaling Benchmarks on Your Own CPU
```bash
make bench       # Milestone 1: single-thread pure-Rust reference baseline
make bench-kv    # Milestone 3: Uncached O(S^2) vs KV-Cached O(S) scaling
make bench-simd  # Milestone 4: AVX2 / F16C / AVX-VNNI roofline + P/E-core thread scaling
```

### 5. Run on Real Open-Weight Models (`SmolLM2-135M`, `Llama-3.2-1B`, `Llama-3.2-3B`)
Place a HuggingFace Safetensors model directory (`config.json`, `tokenizer.json`, `model.safetensors` or sharded `model.safetensors.index.json`) under `models/<model_name>/`:
```bash
cargo run --release --bin inferx -- inspect models/SmolLM2-135M
cargo run --release --bin inferx -- generate models/SmolLM2-135M --prompt "The capital of France is" --max-tokens 32
```

### 6. Optional NVIDIA CUDA Build (T4 / L4 / A10G / RTX)
```bash
./scripts/run_cuda_bench.sh
```

---

## Workspace Map

| Crate / Directory | Role |
| :--- | :--- |
| [`crates/inferx-core`](crates/inferx-core) | 64B `AlignedBuffer`, `BumpArena`, `F16`/`BF16` RNE codecs, rank 1–4 `TensorView`, `ComputeBackend`, `CpuRefBackend` (0 external deps) |
| [`crates/inferx-kernels`](crates/inferx-kernels) | FFI bridge compiling C++20 SIMD/VNNI (`kernels/cpu/`) & optional CUDA (`kernels/cuda/`), `CpuSimdBackend`, `Q8_0`/`Q4_0` quantization |
| [`crates/inferx-tokenizer`](crates/inferx-tokenizer) | From-scratch Byte-Level BPE encoder/decoder (`tokenizer.json`) & stateful UTF-8 `StreamingDecoder` |
| [`crates/inferx-model`](crates/inferx-model) | Zero-copy `mmap` Safetensors loader (single + sharded), `LlamaModel`, `DecodeWorkspace`, deterministic `Sampler` |
| [`crates/inferx-runtime`](crates/inferx-runtime) | `ContiguousKvCache` (with attention-sink eviction), `PagedKvSequence` + CoW `KvBlockPool`, `ContinuousBatchScheduler`, `SpeculativeDecoder` |
| [`crates/inferx-server`](crates/inferx-server) | Concurrent HTTP/1.1 + SSE streaming server (`GET /health`, `POST /v1/generate`) |
| [`crates/inferx-bench`](crates/inferx-bench) | Reproducible TTFT, TPOT, throughput, and Linux `VmHWM` peak RSS benchmark harness |
| [`crates/inferx-cli`](crates/inferx-cli) | `inferx` command-line tool (`inspect`, `generate`) |
| [`python/inferx_val`](python/inferx_val) | Out-of-band PyTorch golden fixture & mini-Llama checkpoint exporters (never linked into runtime) |

---

## Milestones & Technical Documentation

| Phase | Milestone & Documentation | Performance Report | Status |
| :---: | :--- | :--- | :---: |
| **0** | [Architecture Blueprint](docs/architecture/00-blueprint.md) & [ADR-0001](docs/adr/0001-hybrid-rust-cpp-cuda-architecture.md) | — | Done |
| **1** | [Mathematical & Tensor Foundations](docs/milestones/01-mathematical-and-tensor-foundations.md) | [M01 Baseline Roofline](docs/performance-reports/m01-ref-roofline-baseline.md) | Done |
| **2** | [Minimal Inference Runtime (`mmap` Safetensors + BPE + CLI)](docs/milestones/02-minimal-inference-runtime.md) | — | Done |
| **3** | [Memory Architecture & Benchmarking (`KV-Cache`, Zero-Alloc)](docs/milestones/03-memory-architecture-and-benchmarking.md) | [M03 KV-Cache Scaling](docs/performance-reports/m03-kv-cache-memory-and-scaling.md) | Done |
| **4** | [CPU Performance Engineering (`AVX2`/`F16C`/`AVX-VNNI`, `Q8`/`Q4`)](docs/milestones/04-cpu-performance-engineering.md) | [M04 SIMD/VNNI Roofline](docs/performance-reports/m04-cpu-simd-quantization-roofline.md) | Done |
| **5** | [GPU Acceleration (CUDA `.cu` Kernels & `CudaBuffer`)](docs/milestones/05-gpu-acceleration-cuda.md) | — | Done |
| **6** | [Production Serving (Continuous Batching + HTTP/SSE)](docs/milestones/06-production-continuous-batching.md) | — | Done |
| **7** | [Advanced Research (PagedAttention CoW + Speculative Decoding)](docs/milestones/07-paged-kv-cache-and-speculative-decoding.md) | [M07 Telemetry](benchmarks/results/m07_paged_and_speculative.json) | Done |

---

## Contributing

Issues, hardware benchmark reports (especially ARM NEON / Apple Silicon, AVX-512, and NVIDIA T4/L4/RTX CUDA runs), and kernel PRs are welcome! Please run `make all` before opening a pull request.

## License

Licensed under the [MIT License](LICENSE).
