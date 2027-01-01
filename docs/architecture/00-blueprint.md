# InferX — Feasibility Assessment, System Architecture & Milestone 1 Blueprint

> **Operating Principle:** *Build, understand, measure, optimize, repeat.*

---

## 1. Critical Feasibility Assessment

Building an LLM inference engine from scratch is one of the highest-signal systems engineering projects possible—**provided you aggressively prune scope traps that add boilerplate without teaching systems fundamentals.**

### 1.1 Host Hardware Audit & Roofline Reality

Before designing software, we audit the physical machine we are building on:

| Resource | Detected Host Specification | Architectural Implication |
| :--- | :--- | :--- |
| **CPU** | 12th Gen Intel Core i7-1265U (Alder Lake) | **Heterogeneous topology:** 2 Performance (Golden Cove) cores / 4 threads + 8 Efficient (Gracemont) cores / 8 threads = 10 physical cores, 12 logical threads. Naive static thread partitioning will bottleneck on E-cores or suffer SMT contention. |
| **Vector ISA** | `AVX2`, `FMA`, `F16C`, `AVX-VNNI` | **No AVX-512 / No AMX.** Peak FP32 throughput comes from 256-bit `FMA` (`_mm256_fmadd_ps`). `F16C` provides hardware `FP16 <-> FP32` vector conversion, halving memory traffic immediately. **`AVX-VNNI` (`VPDPBUSD`)** accelerates 256-bit INT8 dot-products directly in hardware. |
| **Cache Hierarchy** | L1d: 352 KiB (48 KiB/P, 32 KiB/E) · L2: 6.5 MiB · L3: 12 MiB | GEMM micro-kernel register/cache tiles ($M_c, K_c, N_c$) must be sized explicitly for a 32–48 KiB L1d and 1.25 MiB L2—not copied blindly from server Xeon configs. |
| **System Memory** | 31 GiB RAM (~21 GiB free) | **Major advantage:** Enough RAM to load 1B–3B models in FP32/FP16 and up to 7B–8B models in FP16 or INT8/INT4 without swap thrashing. |
| **GPU** | Intel Iris Xe (Alder Lake GT2, unified RAM); **no local NVIDIA GPU** | Local CUDA execution is impossible directly on this laptop. CUDA development must decouple clean host abstractions locally from ephemeral cloud GPU runs (T4/L4) for `.cu` kernel profiling. |

#### The Memory-Bandwidth Roofline for LLM Inference

LLM inference consists of two distinct computational regimes:

1. **Prefill (Prompt Processing, sequence length $S \gg 1$):** Matrix-Matrix multiplication ($\text{GEMM}$). High arithmetic intensity:
   $$\text{AI}_{\text{GEMM}} = \frac{2 M N K}{(M K + K N + M N) \cdot b} \approx \mathcal{O}(S) \text{ FLOPs/byte}$$
   Prefill is **compute-bound** on your laptop once $S \gtrsim 32\text{–}64$. SIMD tiling, FMA utilization, and multi-core scheduling dominate Time-To-First-Token (TTFT).

2. **Autoregressive Decode (Token Generation, batch size $B = 1, S = 1$):** Matrix-Vector multiplication ($\text{GEMV}$). Every generated token streams the entire model weight set $W$ through CPU caches once:
   $$\text{AI}_{\text{GEMV}} \approx \frac{2 \cdot N_{\text{params}}}{N_{\text{params}} \cdot b_{\text{weight}}} = \frac{2}{b_{\text{weight}}} \text{ FLOPs/byte}$$
   At $b_{\text{weight}} = 2$ bytes (FP16), arithmetic intensity is **$1\text{ FLOP/byte}$**—deeply **memory-bandwidth bound**. Assuming ~42 GB/s practical sustained DRAM read bandwidth on dual-channel laptop memory, our physical speed-of-light ceilings for $B=1$ decode are:

| Canonical Target Model | Params | FP32 (~4B/p) Ceiling | FP16 (~2B/p) Ceiling | INT8 (`Q8_0`, ~1.06B/p) Ceiling | INT4 (`Q4_0`, ~0.56B/p) Ceiling | Role in InferX |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SmolLM2-135M** | 135M | ~77 tok/s | ~155 tok/s | ~290 tok/s | ~550 tok/s | Fast CI, unit/parity tests (<2s), draft model |
| **Llama-3.2-1B** | 1.23B | ~8.5 tok/s | ~17 tok/s | ~32 tok/s | ~60 tok/s | Primary daily benchmark & optimization target |
| **Llama-3.2-3B** | 3.21B | ~3.2 tok/s | ~6.5 tok/s | ~12 tok/s | ~23 tok/s | Realistic mid-size workload & KV-cache stress test |
| **Llama-3.1-8B** | 8.03B | OOM / Swap | ~2.6 tok/s | ~4.9 tok/s | ~9.3 tok/s | Large-model validation & quantization showcase |

> [!IMPORTANT]
> Achieving **70–85% of theoretical DRAM bandwidth** on $B=1$ decode and **65–80% of theoretical AVX2 FMA peak FLOP/s** on prefill is the true mark of a principal-grade inference engine—far more impressive than wrapping `ggml` or `onnxruntime`.

### 1.2 Scope Audit: What to Build vs. Delegate vs. Defer

To keep the engine completely understandable by a single engineer, we draw hard boundaries:

| Subsystem | Decision | Rationale |
| :--- | :--- | :--- |
| **Tensor Arena, Views & Dtypes (`FP32`, `FP16`, `BF16`, `Q8_0`, `Q4_0`)** | **Build from scratch** | Core memory layout, alignment (64-byte cache-line aligned), and zero-copy views are the bedrock of inference systems. Restrict to ranks 1–4; **do not** build general N-D NumPy broadcasting or autograd. |
| **Safetensors Binary Loader (`mmap`)** | **Build from scratch** (over `memmap2` + `serde_json`) | The Safetensors format is an 8-byte little-endian `u64` header size + JSON tensor offset table + raw aligned byte buffers (~150 LoC). Writing it teaches virtual memory, page faults, `madvise`, and alignment. |
| **Byte-Level BPE Tokenizer Runtime** | **Build from scratch** (loading `tokenizer.json` via `serde_json`) | Implementing byte-level BPE encoding/decoding and regex pre-tokenization (~350 LoC) removes a major black box without wasting months training tokenizers. |
| **Math & Quantization Kernels (Rust Ref, C++20 SIMD, CUDA)** | **Build from scratch** | Primary learning objective: cache-blocked GEMM, AVX2+FMA+F16C+AVX-VNNI intrinsics, online softmax / FlashAttention tiling, fused RMSNorm/SwiGLU, and CUDA warps/shared memory. |
| **Model Architectures** | **Restrict to Llama-3 / SmolLM2 / Qwen-2 family** | Modern open-weight models have converged on `RMSNorm + RoPE + GQA + SwiGLU`. Supporting one canonical family deeply beats supporting 25 model quirks shallowly. |
| **KV-Cache & PagedAttention Allocator** | **Build from scratch** | Progressing from contiguous pre-allocated KV buffers to fixed-size logical->physical block tables mirrors the exact evolution from FasterTransformer to vLLM. |
| **Continuous Batching & Speculative Decoding** | **Build from scratch** | Iteration-level scheduling, ragged/batched attention, and draft-then-verify rejection sampling run cleanly on CPU and teach modern serving internals. |
| **CLI, Logging, JSON, HTTP Edge** | **Use established crates** (`clap`, `tracing`, `serde_json`, `axum`) | Zero systems-ML insight comes from writing a JSON parser or HTTP/1.1 framing layer. |
| **Multi-Node Distributed Inference** | **Defer / Strictly Bound** | Without a multi-GPU interconnect (NVLink/InfiniBand), multi-node distributed inference degrades into TCP socket plumbing. Keep single-node efficiency paramount; treat 2-process shared-memory Tensor Parallelism as an optional Phase 7 capsule. |

---

## 2. Proposed System Architecture

InferX uses a **strictly layered, zero-magic architecture** separating **control/memory ownership (Rust)** from **stateless numerical micro-kernels (C++20 / CUDA)** and **out-of-band verification (Python)**.

### Core Architectural Invariants

1. **Rust Owns All Memory:** Every weight buffer, activation arena, and KV-cache page is allocated (or `mmap`-ed) in Rust with 64-byte alignment (`align(64)`). C++ and CUDA kernels **never call `malloc`/`new`**; they receive raw aligned pointers, strides, and dimensions over a narrow `extern "C"` ABI and return status codes.
2. **Backend Polymorphism Without Dynamic Overhead in Inner Loops:** Dispatch occurs at the **operator level** (`gemm`, `rmsnorm`, `rope`, `attention_prefill`, `attention_decode`), where tensor sizes amortize a single trait call across thousands to millions of FLOPs.
3. **Every Optimized Kernel Must Pass a Golden Parity Gate:** No SIMD, fused, quantized, or CUDA kernel merges without passing automated numerical equivalence tests against the pure-Rust reference backend (`CpuRefBackend`) and PyTorch golden dumps.
4. **Synchronous Core, Async Edge:** The core engine (`inferx-runtime`) executes deterministic single-step iterations (`step(&BatchPlan) -> StepOutput`). Async concurrency (`tokio` / `axum`) exists *only* in the outer serving shell (`inferx-server`) in Phase 6.

---

## 3. Module-Level Architecture Diagram

```mermaid
flowchart TD
    subgraph Edge["User & Serving Interfaces"]
        CLI["inferx-cli<br/>(Interactive Gen, Inspect, Trace)"]
        BENCH["inferx-bench<br/>(Roofline, TTFT/TPOT, RSS Profiler)"]
        SRV["inferx-server (Phase 6)<br/>(HTTP / SSE Streaming Edge)"]
    end

    subgraph Runtime["inferx-runtime (Rust Control Plane)"]
        SCHED["Iteration Scheduler<br/>(Prefill/Decode State Machine & Continuous Batcher)"]
        TOK["Tokenizer Engine<br/>(Byte-Level BPE & Detokenizer Stream)"]
        SAMPLER["Logits Processor & Sampler<br/>(Greedy, Top-K, Top-P, Temperature, Speculative Verify)"]
        KVMGR["KV-Cache Manager<br/>(Contiguous Arena -> Paged Block Table Allocator)"]
    end

    subgraph Model["inferx-model (Graph & Weights)"]
        LOADER["Safetensors Zero-Copy Loader<br/>(mmap + Alignment + Weight Quantizer)"]
        LLAMA["Canonical Transformer Graph<br/>(Embedding -> N x [RMSNorm, GQA+RoPE, SwiGLU] -> LM Head)"]
    end

    subgraph Core["inferx-core (Tensors, Arenas & Backend Trait)"]
        TENSOR["TensorView / TensorBuf / DType<br/>(FP32, FP16, BF16, Q8_0, Q4_0)"]
        ARENA["64B-Aligned Bump Activation Arena<br/>(Zero Allocation During Decode)"]
        TRAIT["ComputeBackend Trait<br/>(gemm, gemv, rmsnorm, rope, attention, swiglu)"]
    end

    subgraph Backends["Stateless Compute Backends"]
        REF["CpuRefBackend (Pure Rust)<br/>Ground-Truth Mathematical Spec"]
        SIMD["CpuSimdBackend (C++20 via C-ABI)<br/>AVX2 + FMA + F16C + AVX-VNNI + ThreadPool"]
        CUDA["CudaBackend (CUDA C++ .cu, Phase 5)<br/>Device Arena, CuBLAS Baseline + Custom Kernels"]
    end

    subgraph PythonVal["python/ (Out-of-Band Verification & Research)"]
        PYGOLD["PyTorch / HF Golden Exporter<br/>(Layer-by-Layer Activation & Logit Fixtures)"]
        PYBENCH["External Baselines & Roofline Plotter<br/>(PyTorch CPU, llama.cpp Comparisons)"]
    end

    CLI --> Runtime
    BENCH --> Runtime
    BENCH --> Core
    SRV --> Runtime

    SCHED --> TOK
    SCHED --> LLAMA
    SCHED --> KVMGR
    SCHED --> SAMPLER

    LLAMA --> LOADER
    LLAMA --> ARENA
    LLAMA --> TRAIT
    LOADER --> TENSOR
    KVMGR --> TENSOR

    TRAIT --> REF
    TRAIT --> SIMD
    TRAIT --> CUDA

    PYGOLD -. "Safetensors Fixtures & JSON Tolerances" .-> BENCH
    PYGOLD -. "Integration Parity Tests" .-> Core
    PYBENCH -. "Comparative Reports" .-> BENCH
```

---

## 4. Detailed Repository Structure

```text
InferX/
├── Cargo.toml                      # Rust workspace manifest
├── rust-toolchain.toml             # Pinned stable Rust toolchain + clippy/rustfmt
├── CMakeLists.txt                  # Standalone C++20 / CUDA kernel test & micro-bench build
├── pyproject.toml                  # Python validation & plotting dependencies (uv / pip)
├── Makefile                        # Unified developer tasks (test, bench, lint, parity)
├── .github/
│   └── workflows/
│       ├── ci.yml                  # Rust fmt/clippy/test, C++ ASan/UBSan tests, Python parity
│       └── bench-smoke.yml         # Regression smoke check on micro-kernels
├── crates/
│   ├── inferx-core/                # DType, Shape, Stride, 64B AlignedBuf, Arena, ComputeBackend trait
│   │   ├── src/
│   │   │   ├── lib.rs
│   │   │   ├── dtype.rs            # f32, f16, bf16, BlockQ8_0, BlockQ4_0 bit layouts
│   │   │   ├── alloc.rs            # 64-byte aligned allocator & bump activation arena
│   │   │   ├── tensor.rs           # Typed & type-erased rank 1..=4 tensor views
│   │   │   ├── backend.rs          # ComputeBackend trait + CpuRefBackend (pure Rust)
│   │   │   └── ops_ref/            # Audited textbook implementations of every operator
│   │   └── tests/                  # Numerical unit tests against analytical & golden fixtures
│   ├── inferx-kernels/             # FFI bindings + build.rs compiling C++20 SIMD & optional CUDA
│   │   ├── build.rs
│   │   └── src/
│   │       ├── ffi.rs              # Narrow extern "C" declarations
│   │       ├── cpu_simd.rs         # CpuSimdBackend implementation + P/E-core aware thread pool
│   │       └── cuda.rs             # #[cfg(feature = "cuda")] CudaBackend implementation
│   ├── inferx-tokenizer/           # From-scratch Byte-Level BPE runtime + tokenizer.json loader
│   ├── inferx-model/               # Zero-copy Safetensors mmap loader, config, Llama/SmolLM2 blocks
│   ├── inferx-runtime/             # KV-cache (contiguous & paged), sampler, scheduler, engine loop
│   ├── inferx-bench/               # Reproducible harness: TTFT, TPOT, RSS, FLOP/s, hardware metadata
│   ├── inferx-cli/                 # CLI binary (`inferx run`, `inferx inspect`, `inferx quantize`)
│   └── inferx-server/              # Phase 6 HTTP/SSE streaming server over inferx-runtime
├── kernels/
│   ├── include/
│   │   └── inferx_kernels.h        # Pure C99/C++20 header defining the stateless FFI contract
│   ├── cpu/
│   │   ├── gemm_avx2.cpp           # Cache-blocked GotoBLAS-style micro-kernel (6x16 / 8x8 FMA)
│   │   ├── gemv_quant_vnni.cpp     # F16C & AVX-VNNI (Q8_0 / Q4_0) memory-bound decode kernels
│   │   ├── norm_rope_avx2.cpp      # Vectorized RMSNorm, RoPE, fused SwiGLU
│   │   └── attention_avx2.cpp      # Online-softmax FlashAttention-style tiled CPU attention
│   └── cuda/                       # Phase 5 CUDA kernels (.cu)
│       ├── device_arena.cu
│       ├── gemv_quant.cu
│       ├── flash_decode.cu
│       └── norm_rope_swiglu.cu
├── python/
│   ├── inferx_val/
│   │   ├── export_golden.py        # Exports deterministic PyTorch tensor & SmolLM2 layer fixtures
│   │   ├── compare_baselines.py    # Runs identical prompts against HF Transformers & llama.cpp
│   │   └── roofline_plot.py        # Plots measured FLOP/s & GB/s against host roofline ceilings
│   └── tests/
├── benchmarks/
│   ├── configs/                    # Versioned TOML benchmark scenarios (seed, prompt lengths, batch)
│   └── results/                    # Raw JSON outputs + hardware manifest (`lscpu`, git SHA, flags)
└── docs/
    ├── architecture/               # System blueprints & memory layout diagrams
    ├── adr/                        # Architecture Decision Records (0001-...)
    ├── milestones/                 # Step-by-step milestone specs, acceptance criteria & postmortems
    ├── research-notes/             # Mathematical derivations (RoPE, Online Softmax, Q8/Q4 error)
    └── performance-reports/        # Baseline vs. optimized ablation reports with raw data
```

---

## 5. Technology Selection & Trade-Off Analysis

### Candidates Evaluated

1. **Pure C++20 (e.g., `llama.cpp` / `ggml` style)**
   - *Pros:* Seamless SIMD & CUDA integration; zero FFI; mature OpenMP/intrinsics ecosystem.
   - *Cons:* Complex stateful subsystems—paged KV block tables, dynamic request eviction, async token streaming, error propagation, and binary file parsing—are error-prone in manual C++, distracting from numerical performance work with lifetime/UB debugging.
2. **Pure Rust (e.g., `candle` style)**
   - *Pros:* Fearless memory management, algebraic types (`Result`, `enum DType`), `cargo` testing/benchmarking ergonomics.
   - *Cons:* `std::arch` intrinsics are verbose compared to C++20 template micro-kernels; writing, debugging, and profiling custom CUDA kernels with `Nsight Compute` (`ncu`), warp intrinsics, and shared-memory templates is significantly cleaner in native `.cu` C++/CUDA than via Rust PTX wrappers.
3. **Hybrid Rust Control Plane + Stateless C++20/CUDA Kernels + Out-of-Band Python (Selected)**
   - *Pros:* Uses each language strictly where it is technically superior:
     - **Rust** handles ownership, `mmap` lifetimes, arena allocation, BPE data structures, PagedAttention block allocators, continuous batching state machines, and CLI/HTTP streaming.
     - **C++20** handles stateless, cache-blocked `AVX2`/`FMA`/`F16C`/`AVX-VNNI` micro-kernels compiled with `-O3 -mavx2 -mfma -mf16c -mavxvnni` and sanitized via `ASan`/`UBSan`.
     - **CUDA C++** handles GPU kernels (`.cu`) behind the exact same `ComputeBackend` trait.
     - **Python** stays 100% out of the production binary, acting purely as an oracle for golden PyTorch validation and roofline plotting.
   - *Trade-off & Mitigation:* FFI boundary complexity is eliminated by enforcing a **Zero-Ownership FFI Rule**: C++/CUDA functions take flat `const void*` / `void*` buffers and scalar dimensions, allocate zero heap memory, hold zero global state, and never throw C++ exceptions across `extern "C"` (`noexcept`).

---

## 6. Hardware-Aware Development Strategy

Tailored specifically to your **Intel Core i7-1265U (2P + 8E, AVX2/F16C/AVX-VNNI, 32 GiB RAM, no local NVIDIA GPU)**:

1. **Tiered Model Ladder for Rapid Iteration:**
   - **Tier 0 (Synthetic Micro-Fixtures, < 50 ms):** Deterministic 64–512 dimension matrices and single Transformer block fixtures exported from PyTorch for unit tests and CI.
   - **Tier 1 (`HuggingFaceTB/SmolLM2-135M`, ~270 MB FP16):** Runs end-to-end prefill + 64-token decode in seconds even on the unoptimized Phase 2 reference backend! Used for integration parity and speculative decoding draft model.
   - **Tier 2 (`meta-llama/Llama-3.2-1B` & `SmolLM2-1.7B`, ~2.4–3.4 GB FP16):** Primary daily performance engineering benchmark across Phases 3–7.
   - **Tier 3 (`meta-llama/Llama-3.2-3B` & `Llama-3.1-8B` Quantized):** Stress-tests memory bandwidth, KV-cache capacity, and `Q8_0`/`Q4_0` quantization scaling inside your 32 GiB RAM envelope.
2. **Exploiting Alder Lake's Specific ISA (`F16C` + `AVX-VNNI`):**
   - Because AVX2 lacks native FP16 arithmetic, storing weights in `FP16` and converting vector tiles on-the-fly in L1/registers via `_mm256_cvtph_ps` (`F16C`) into `FP32` FMA accumulators gives **2x memory bandwidth speedup** with near-FP32 accuracy.
   - In Phase 4, we target **`AVX-VNNI` (`_mm256_dpbusd_epi32`)** for INT8 (`Q8_0` weights $\times$ dynamically quantized `Q8_0` activations), unlocking hardware dot-product acceleration specific to 12th-gen+ Intel CPUs.
3. **Hybrid P-Core / E-Core Scheduling Experiment:**
   - Your CPU has 2 fast Golden Cove cores (with hyperthreading, CPUs 0–3) and 8 slower Gracemont E-cores (CPUs 4–11). In Phase 4, we will explicitly benchmark: (a) 2 P-cores only, (b) 10 physical cores (1 thread/core, disabling SMT siblings), (c) all 12 threads with static chunking vs. dynamic atomic work-stealing tiles. This turns your consumer laptop quirk into a standout systems research report.
4. **GPU Strategy Without a Local NVIDIA Card:**
   - All host-side GPU architecture (`DeviceBuffer`, stream synchronization traits, pinned memory staging, `CudaBackend` dispatch) compiles locally against a lightweight CPU mock/stub or optional Vulkan/`wgpu` experiment.
   - Actual `.cu` kernel compilation, correctness verification, and `ncu` (Nsight Compute) warp/memory-coalescing profiling run via a single reproducible script (`scripts/remote_cuda_bench.sh` / notebook runner) on ephemeral cloud T4/L4 GPUs (Google Colab / Modal / RunPod) only during Phase 5, keeping 95% of development 100% local and free.

---

## 7. Implementation Dependency Graph

Every box represents a concrete deliverable module; arrows denote hard prerequisites (`A --> B` means `A` must pass acceptance tests before `B` starts).

```mermaid
flowchart LR
    subgraph M1["Phase 1: Foundations"]
        DTYPE["DType & FP16/BF16<br/>Bit Conversions"]
        ARENA["64B-Aligned Buffer<br/>& Bump Arena"]
        TENSOR["Rank 1-4 TensorView<br/>& Stride Validation"]
        REFOPS["CpuRefBackend Ops<br/>(GEMM, RMSNorm, RoPE,<br/>Softmax, Causal Attn, SwiGLU)"]
        PYFIX["Python Golden<br/>Fixture Exporter"]
    end

    subgraph M2["Phase 2: Minimal Runtime"]
        SAFE["Zero-Copy mmap<br/>Safetensors Loader"]
        BPE["Byte-Level BPE<br/>Tokenizer"]
        BLOCK["Llama/SmolLM2<br/>Transformer Graph"]
        DECODE["Stateless Prefill &<br/>Naive Decode Loop + CLI"]
    end

    subgraph M3["Phase 3: Memory & Bench"]
        BENCH["inferx-bench Harness<br/>(TTFT, TPOT, RSS, Roofline)"]
        KVC["Contiguous KV-Cache<br/>(O(S) Decode Step)"]
        MEMPROF["Arena Lifetime Reuse<br/>& Zero-Alloc Decode"]
    end

    subgraph M4["Phase 4: CPU Perf Eng"]
        GEMM["C++20 AVX2+FMA+F16C<br/>Tiled GEMM/GEMV"]
        THREADS["P/E-Core Aware<br/>Work-Stealing Pool"]
        FLASHCPU["Tiled Online-Softmax<br/>CPU FlashAttention"]
        QUANT["Block Quantization<br/>(Q8_0, Q4_0 + AVX-VNNI)"]
        FUSION["Operator Fusion<br/>(RMSNorm+Quant, SwiGLU)"]
    end

    subgraph M5["Phase 5: GPU Backend"]
        CUDAFFI["DeviceBuffer &<br/>Host-Device Staging"]
        CUBLAS["cuBLAS / Naive CUDA<br/>Baseline"]
        CUKERN["Custom CUDA Kernels<br/>(RMSNorm, RoPE, Quant GEMV,<br/>Tiled Attention)"]
    end

    subgraph M6["Phase 6: Serving"]
        CBATCH["Iteration-Level<br/>Continuous Batcher"]
        STREAM["Async Token Channels<br/>& SSE Server"]
    end

    subgraph M7["Phase 7: Research"]
        PAGED["PagedAttention<br/>KV Block Allocator"]
        SPEC["Speculative Decoding<br/>(135M Draft -> 1.7B Target)"]
    end

    DTYPE --> ARENA --> TENSOR --> REFOPS
    PYFIX --> REFOPS
    REFOPS --> BLOCK
    SAFE --> BLOCK
    BPE --> DECODE
    BLOCK --> DECODE
    DECODE --> BENCH --> KVC --> MEMPROF
    MEMPROF --> GEMM --> THREADS --> FLASHCPU --> QUANT --> FUSION
    FUSION --> CUDAFFI --> CUBLAS --> CUKERN
    FUSION --> CBATCH --> STREAM
    KVC --> PAGED
    CBATCH --> PAGED --> SPEC
```

---

## 8. Critical Modification of Roadmap & Realistic Multi-Month Schedule

### Modifications Made to Your Initial Roadmap

1. **Moved BPE Tokenization out of Phase 1 into Phase 2:** Mixing string/regex BPE details into Phase 1 dilutes focus on linear algebra, floating-point numerics, cache memory layout, and attention math. Phase 1 is now purely **Tensors, Memory Layout, Numerics, and Reference Transformer Operators** verified against PyTorch.
2. **Moved `inferx-bench` into the start of Phase 3 (before KV-Cache & SIMD):** You cannot quantify the speedup of a KV-cache ($\mathcal{O}(S^2) \to \mathcal{O}(S)$ per step) or AVX2 kernels unless your reproducible TTFT/TPOT/RSS profiler already exists as the baseline ruler.
3. **Decoupled Phase 6 (Continuous Batching) from Phase 5 (CUDA):** Continuous batching and PagedAttention are *memory and scheduling architectures*—they run deterministically on `CpuSimdBackend` local to your laptop without waiting on cloud GPU access!
4. **Refocused Phase 7 on Paged KV-Cache + Speculative Decoding:** Both deliver massive, publication-grade ablations on a single 32 GiB laptop (e.g., `SmolLM2-135M` drafting $k=5$ tokens for `SmolLM2-1.7B`), whereas multi-node distributed inference without multi-GPU hardware produces synthetic results.

### 28-Week Engineering Schedule (~12–15 Focused Hours/Week)

| Phase | Timeline | Core Deliverables | Key Measurable Target |
| :--- | :---: | :--- | :--- |
| **Phase 1: Mathematical & Tensor Foundations** | Weeks 1–3 | `inferx-core` (`DType`, 64B `AlignedBuf`, `BumpArena`, `TensorView`), `CpuRefBackend` (all 8 core ops), Python PyTorch parity suite | 100% op parity vs. PyTorch ($\max |\Delta| < 10^{-5}$ FP32, $< 10^{-2}$ FP16); zero `unsafe` UB under Miri/ASan |
| **Phase 2: Minimal Inference Runtime** | Weeks 4–6 | Zero-copy `mmap` Safetensors loader, from-scratch Byte-BPE tokenizer, `SmolLM2` / `Llama-3.2` graph, greedy/top-p sampler, `inferx-cli` | Coherent text generation on `SmolLM2-135M` & `Llama-3.2-1B`; exact greedy token match vs. HuggingFace Transformers |
| **Phase 3: Memory Architecture & Benchmarking** | Weeks 7–9 | `inferx-bench` harness, contiguous KV-cache, prefill vs. decode split, static activation arena reuse, RSS/bandwidth profiler | **Zero heap allocations** during decode loop; measurable $\mathcal{O}(S)$ vs. $\mathcal{O}(S^2)$ scaling report across $S \in [64, 2048]$ |
| **Phase 4: CPU Performance Engineering** | Weeks 10–15 | C++20 `AVX2+FMA+F16C` tiled GEMM/GEMV, hybrid P/E-core thread pool, tiled online-softmax CPU FlashAttention, `Q8_0`/`Q4_0` + `AVX-VNNI`, operator fusion | **15x–40x speedup** over Phase 3 `CpuRefBackend`; reach **$\ge 65\%$ practical DRAM bandwidth** on `Llama-3.2-1B` decode; honest head-to-head comparison vs. `llama.cpp` |
| **Phase 5: GPU Acceleration (CUDA)** | Weeks 16–19 | `CudaBackend`, pinned host staging, cuBLAS baseline, custom CUDA RMSNorm, RoPE, `Q4_0`/`Q8_0` GEMV, tiled FlashDecoding kernel, `ncu` roofline report | Custom quantized GEMV beats naive FP16 GEMV on T4/L4; documented warp occupancy & DRAM coalescing analysis |
| **Phase 6: Production-Oriented Inference** | Weeks 20–23 | Iteration-level continuous batcher, chunked prefill, request preemption, cancellation, `inferx-server` SSE streaming, batch-scaling benchmarks | $\ge 3\times$ aggregate tok/s throughput at batch $B=8$ vs. sequential $B=1$ queuing with bounded P99 TPOT |
| **Phase 7: Advanced Research** | Weeks 24–28 | Paged KV-cache block table (zero external fragmentation + prefix caching), Speculative Decoding (draft + target verification), final comparative whitepaper | Near-zero KV memory waste (<4% internal block fragmentation); **1.5x–2.2x lossless decode speedup** via speculative decoding on CPU |

---

## 9. Milestone 1 Specification — Mathematical & Tensor Foundations

We do **not** touch Safetensors files, tokenizers, or C++ FFI in Milestone 1. Milestone 1 builds the bedrock memory layer, numerical representations, and auditable pure-Rust reference operators (`CpuRefBackend`), validated bit-for-bit/tolerance-for-tolerance against PyTorch.

### 9.1 Architectural Scope & Exact Files to Create (Upon Approval)

1. `Cargo.toml` & `rust-toolchain.toml` — Workspace setup with `inferx-core`.
2. `crates/inferx-core/src/dtype.rs` — `DType` enum (`F32`, `F16`, `BF16`), IEEE-754 half-precision (`f16`) & bfloat16 (`bf16`) software/hardware conversion routines + unit tests for subnormals, `NaN`, `±Inf`.
3. `crates/inferx-core/src/alloc.rs` — `AlignedBuffer` (64-byte cache-line aligned heap allocation using `std::alloc::Layout`) and `BumpArena` (fast O(1) linear resettable arena for ephemeral activations with peak high-water-mark tracking).
4. `crates/inferx-core/src/tensor.rs` — Fixed-capacity `Shape` & `Strides` (stack-allocated `[usize; 4]`, zero `Vec` heap allocation per tensor header!), `TensorBuf`, and borrowed `TensorView<'a>` / `TensorViewMut<'a>`.
5. `crates/inferx-core/src/backend.rs` — The `ComputeBackend` trait defining the exact signatures for:
   - `matmul` (2D GEMM & batched 3D/4D matmul with transposed RHS weight support $C = A B^T$)
   - `rmsnorm` ($y_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j} x_j^2 + \epsilon}} \cdot w_i$)
   - `rope_inplace` (Rotary Positional Embeddings for query/key heads at position offset `pos`)
   - `softmax` (Numerically stable 3-pass max-subtracted softmax, plus 2-pass **online softmax** building block)
   - `causal_attention` (Scaled Dot-Product Attention supporting **Grouped-Query Attention** where $H_q = g \cdot H_{kv}$, causal masking, and scale $1/\sqrt{d_k}$)
   - `silu_mul` (SwiGLU elementwise gate $\text{SiLU}(x) \odot \text{up}$, where $\text{SiLU}(x) = \frac{x}{1 + e^{-x}}$)
   - `add_inplace` / `embedding_lookup`
6. `crates/inferx-core/src/ops_ref/` — Clean, heavily documented pure-Rust `CpuRefBackend` implementations prioritizing mathematical clarity and numerical stability (FP32 accumulation even when inputs are FP16/BF16).
7. `python/inferx_val/export_golden.py` — Deterministic PyTorch script (fixed seed `42`) generating binary golden test cases (inputs + exact PyTorch outputs) for edge-case shapes, GQA head ratios ($H_q=32, H_{kv}=8$), large logits ($\pm 10^4$ overflow test for softmax), and RoPE position offsets.
8. `crates/inferx-core/benches/ref_baseline.rs` — Baseline throughput & latency recorder measuring naive `CpuRefBackend` GFLOP/s and GB/s on matrix shapes matching `Llama-3.2-1B` ($2048 \times 2048$, $2048 \times 8192$) to anchor our roofline chart from Day 1.

### 9.2 Explicit Acceptance Criteria for Milestone 1

Milestone 1 is **complete** if and only if all 6 gates pass:

- [ ] **AC-1 (Zero-Heap Tensor Headers & 64B Alignment):** `std::mem::size_of::<Shape>()` requires zero heap allocations; every `AlignedBuffer` and `BumpArena` slice satisfies `(ptr as usize) % 64 == 0`, verified by unit tests and `cargo +nightly miri test` (or address sanitizer).
- [ ] **AC-2 (Numerical Precision & Stability):** `f16` and `bf16` round-trip conversions handle normal values, zero, `±Inf`, and `NaN` accurately; `softmax` produces zero `NaN`/`Inf` on extreme inputs $[-1000.0, +1000.0]$.
- [ ] **AC-3 (PyTorch Golden Parity):** Automated integration tests load PyTorch-generated golden fixtures across `F32`, `F16`, and `BF16` inputs (accumulated in `F32`) and pass:
  - `F32` ops: $\max |y_{\text{InferX}} - y_{\text{PyTorch}}| \le 1 \times 10^{-5}$
  - `F16` / `BF16` ops: $\max |y_{\text{InferX}} - y_{\text{PyTorch}}| \le 5 \times 10^{-3}$ and cosine similarity $\ge 0.99999$.
- [ ] **AC-4 (GQA & RoPE Correctness):** `causal_attention` passes parity tests for both MHA ($H_q = H_{kv}$) and GQA ($H_q = 4 H_{kv}$, $H_q = 8 H_{kv}$) across prefill ($S_q = S_{kv} = 64$) and decode-with-history ($S_q = 1, S_{kv} = 129$) shapes; `rope_inplace` matches HuggingFace Llama-3 rotary slicing convention (split-half vs. interleaved pairs explicitly verified!).
- [ ] **AC-5 (Baseline Roofline Measurement Recorded):** `benchmarks/results/m01_ref_baseline.json` records raw single-thread `CpuRefBackend` GEMM GFLOP/s and RMSNorm GB/s alongside host CPU metadata—establishing the true baseline we will crush in Phase 4.
- [ ] **AC-6 (CI Green):** `cargo fmt --check`, `cargo clippy -- -D warnings`, and `cargo test --workspace` pass cleanly in GitHub Actions.

### 9.3 Common Implementation Mistakes to Watch Out For in Milestone 1

1. **The RoPE Pair-Layout Trap (Interleaved vs. Split-Half):** Meta's original Llama checkpoint format pairs $(x_{2i}, x_{2i+1})$, whereas HuggingFace Transformers `LlamaRotaryEmbedding` (`rotate_half`) pairs $(x_i, x_{i + d/2})$! Mixing these up produces subtly garbled text while compiling cleanly. Our PyTorch parity test catches this immediately.
2. **Accumulating `FP16` Dot Products in `FP16`:** Summing 2048+ products in IEEE FP16 (10 mantissa bits, max value $65504$) causes severe catastrophic precision loss and overflow. Always accumulate dot products and RMSNorm squares in **FP32**!
3. **Storing Weights Non-Transposed for Linear Layers:** PyTorch `nn.Linear(in_features, out_features)` stores weights as `[out_features, in_features]` (row-major). Computing $Y = X W^T$ directly reads each row of $X$ and each row of $W$ **contiguously** in memory! Physically transposing $W$ into `[in, out]` destroys spatial locality during $B=1$ GEMV decode.
4. **Softmax Underflow/Overflow Without Max-Subtraction:** Computing $\exp(x_i)$ directly overflows FP32 at $x_i > 88.72$. Always compute $m = \max_j x_j$ first (or maintain running $(m, \ell)$ in online softmax).

---

## 10. Reading & Learning Path for Milestone 1

Work through these in order—each directly informs code you will write in Milestone 1:

1. **Floating-Point & Memory Hierarchy Foundations**
   - *Paper / Guide:* David Goldberg, *"What Every Computer Scientist Should Know About Floating-Point Arithmetic"* (focus on precision, rounding error in summation, and catastrophic cancellation) + IEEE 754 `binary16` vs. `bfloat16` exponent/mantissa trade-offs (5e10m vs. 8e7m).
   - *Systems Reference:* Ulrich Drepper, *"What Every Programmer Should Know About Memory"* — Sections 2 & 3 (CPU caches, 64-byte cache lines, spatial/temporal locality, TLB) and Section 6.2 (cache-friendly matrix multiplication loop ordering `i-k-j` vs `i-j-k`).
2. **Roofline Performance Modeling**
   - *Paper:* Williams, Waterman, and Patterson (2009), *"Roofline: An Insightful Visual Performance Model for Multicore Architectures"* (Communications of the ACM). Learn how to compute Operational Intensity ($\text{FLOPs/Byte}$) so you can predict whether an operator is bandwidth-bound or compute-bound before writing a single intrinsic.
3. **Modern Transformer Mathematical Internals (Llama Architecture)**
   - *Paper 1 (Foundation):* Vaswani et al. (2017), *"Attention Is All You Need"* — Scaled Dot-Product Attention $\text{ softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$.
   - *Paper 2 (Normalization):* Zhang & Sennrich (2019), *"Root Mean Square Layer Normalization"* (RMSNorm) — why dropping mean-centering saves memory passes without hurting convergence.
   - *Paper 3 (Positional Encoding):* Su et al. (2021), *"RoFormer: Enhanced Transformer with Rotary Position Embedding"* (RoPE) — derive how 2D complex rotation $e^{i m \theta}$ makes $q_m^T k_n$ depend solely on relative distance $(m - n)$.
   - *Paper 4 (FFN Activation):* Shazeer (2020), *"GLU Variants Improve Transformer"* (SwiGLU) — why Llama uses 3 projections ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) with intermediate dimension $\approx \frac{8}{3} d_{\text{model}}$.
   - *Paper 5 (Attention Scaling):* Ainslie et al. (2023), *"GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"* — understand how multiple Query heads share a single Key/Value head to shrink KV-cache bandwidth by $4\times\text{–}8\times$.
4. **Online Softmax (Bridge to FlashAttention in Phase 4)**
   - *Paper:* Milakov & Gimelshein (2018), *"Online normalizer calculation for softmax"* — a short 5-page gem showing how to compute exact softmax max + sum in a **single streaming pass**, which is the core mathematical trick inside FlashAttention (Dao et al., 2022).
5. **Reference Code Inspection (Read, Don't Copy)**
   - Karpathy's `llama2.c` (`run.c`, ~700 lines of C) — read once end-to-end to see how clean a zero-abstraction forward pass looks when stripped of framework bloat.
   - HuggingFace `transformers/models/llama/modeling_llama.py` — inspect `LlamaRMSNorm`, `apply_rotary_pos_emb`, and `repeat_kv` so you understand the exact reference semantics our golden parity tests verify against.
