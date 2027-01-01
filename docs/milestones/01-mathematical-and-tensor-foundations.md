# Milestone 1: Mathematical & Tensor Foundations

- **Phase:** 1 of 7
- **Target Duration:** Weeks 1–3
- **Prerequisites:** Rust stable toolchain (`rustup`), Python 3.10+ with `torch` (for golden fixture generation only)

---

## 1. Objective

Build `inferx-core`—the foundational memory, data-type, tensor-view, and pure-Rust reference operator crate (`CpuRefBackend`)—alongside an automated PyTorch numerical parity harness and a baseline roofline micro-benchmark.

No Safetensors loading, BPE tokenization, or C++ SIMD FFI is introduced in Milestone 1. Every formula must be understood, implemented cleanly in safe Rust (with isolated, audited `alloc` alignment), and verified against PyTorch.

---

## 2. Deliverables & Exact Module Map

| Path | Responsibility |
| :--- | :--- |
| `Cargo.toml` / `rust-toolchain.toml` | Workspace root and pinned Rust toolchain (`clippy`, `rustfmt`). |
| `crates/inferx-core/src/dtype.rs` | `DType` (`F32`, `F16`, `BF16`), byte sizes, and IEEE-754 `f16` / `bf16` <-> `f32` conversions. |
| `crates/inferx-core/src/alloc.rs` | `AlignedBuffer` (64-byte cache-line aligned storage) and `BumpArena` (O(1) resettable linear activation arena with peak usage telemetry). |
| `crates/inferx-core/src/tensor.rs` | Stack-allocated `Shape` & `Strides` (rank 1..=4, zero heap overhead), contiguity checks, `TensorBuf`, `TensorView<'a>`, `TensorViewMut<'a>`. |
| `crates/inferx-core/src/backend.rs` | `ComputeBackend` trait + `CpuRefBackend` struct. |
| `crates/inferx-core/src/ops_ref/matmul.rs` | Reference 2D GEMM ($C = A B$ and $C = A B^T$ for `nn.Linear`) and batched attention matmuls with `F32` accumulation. |
| `crates/inferx-core/src/ops_ref/norm.rs` | `rmsnorm` ($y_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum x_j^2 + \epsilon}} w_i$). |
| `crates/inferx-core/src/ops_ref/rope.rs` | Rotary Position Embedding (`rope_inplace`) supporting HuggingFace split-half (`rotate_half`) layout and configurable $\theta_{\text{base}}$ (e.g., $10000.0$ / $500000.0$). |
| `crates/inferx-core/src/ops_ref/activation.rs` | Numerically stable 3-pass `softmax`, 2-pass `online_softmax`, and `silu_mul` (SwiGLU gate). |
| `crates/inferx-core/src/ops_ref/attention.rs` | `causal_attention` supporting Multi-Head ($H_q = H_{kv}$) and Grouped-Query Attention ($H_q = g \cdot H_{kv}$) across prefill ($S_q > 1$) and decode ($S_q = 1, S_{kv} \ge 1$). |
| `python/inferx_val/export_golden.py` | Deterministic PyTorch golden fixture generator writing compact binary test cases + JSON metadata. |
| `crates/inferx-core/benches/ref_baseline.rs` | Baseline single-threaded GFLOP/s & GB/s measurements on canonical `Llama-3.2-1B` tensor dimensions. |

---

## 3. Implementation Steps

1. **Step 1.1 — Aligned Memory & Arena:** Implement `AlignedBuffer` (`align = 64`) and `BumpArena`; test alignment invariants, zero-cost reset, out-of-capacity error handling, and Miri memory safety.
2. **Step 1.2 — Numeric Types (`F32`, `F16`, `BF16`):** Implement bit-level `f16` (1-5-10) and `bf16` (1-8-7) conversions; test normal numbers, subnormals, signed zeros, `±Inf`, and `NaN` preservation.
3. **Step 1.3 — Rank 1..=4 Tensor Views:** Implement `Shape`, row-major `Strides`, zero-copy slicing/reshaping, and shape/dtype validation errors (`InferxError`).
4. **Step 1.4 — Core Linear & Elementwise Reference Ops:** Implement `matmul` ($A B$ and $A B^T$), `embedding_lookup`, `add_inplace`, `rmsnorm`, `softmax` (standard + online), and `silu_mul`.
5. **Step 1.5 — RoPE & Grouped-Query Causal Attention:** Implement `rope_inplace` and `causal_attention` (explicitly handling GQA head broadcasting without materializing duplicated KV tensors).
6. **Step 1.6 — PyTorch Parity Gate & Baseline Benchmark:** Run `export_golden.py`, verify all Rust parity integration tests pass tolerances, record `benchmarks/results/m01_ref_baseline.json`, and configure `.github/workflows/ci.yml`.

---

## 4. Acceptance Criteria

- [x] **AC-1:** Zero heap allocations inside `Shape`/`Strides`; 100% of allocated tensor buffers are 64-byte aligned.
- [x] **AC-2:** `softmax` and `online_softmax` agree to within $10^{-6}$ and survive extreme logits ($\pm 1000.0$) without `NaN` or `Inf`.
- [x] **AC-3:** All 8 core operators match PyTorch golden fixtures ($\max |\Delta| \le 10^{-5}$ for `F32`; $\max |\Delta| \le 5 \times 10^{-3}$ and cosine similarity $\ge 0.99999$ for `F16`/`BF16` accumulated in `F32`).
- [x] **AC-4:** GQA ratios $1:1$, $4:1$, and $8:1$ pass causal masking parity for both square prefill ($S_q = S_{kv}$) and rectangular decode ($S_q = 1, S_{kv} = 129$).
- [x] **AC-5:** Baseline single-thread GFLOP/s and effective memory bandwidth (GB/s) recorded with full CPU metadata (`i7-1265U`) in `benchmarks/results/m01_ref_baseline.json`.
- [x] **AC-6:** CI workflow (`fmt`, `clippy -D warnings`, `test`) configured and verified locally.
