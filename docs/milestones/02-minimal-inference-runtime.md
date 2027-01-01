# Milestone 2: Minimal Inference Runtime

- **Phase:** 2 of 7
- **Target Duration:** Weeks 4–6
- **Prerequisites:** Completed Milestone 1 (`inferx-core` passing all 6 acceptance criteria)

---

## 1. Learning Prerequisites & Technical Concepts

1. **Virtual Memory & Zero-Copy `mmap` Loading:**
   - Why loading a 3 GB `model.safetensors` file with `std::fs::read` wastes 3 GB of private anonymous RAM and stalls startup with full-file `read()` syscalls, whereas `mmap(PROT_READ, MAP_PRIVATE)` maps file pages directly into the process address space and faults pages in lazily on first touch.
   - **Safetensors Wire Format:** `[8-byte little-endian u64 header_len][UTF-8 JSON tensor directory][raw contiguous tensor bytes]`.
2. **Byte-Level BPE Tokenization (Sennrich et al., 2016; Radford et al., 2019):**
   - **Byte-to-Unicode Bijection:** Mapping all 256 raw UTF-8 bytes onto printable Unicode codepoints (`0x20` $\to$ `Ġ`, `0x0A` $\to$ `Ċ`) so any arbitrary byte stream encodes without `<unk>`.
   - **Pre-Tokenization & Special Tokens:** Splitting special tokens atomically (`<|begin_of_text|>`, `<|end_of_text|>`) and segmenting text into word/contraction/number/punctuation runs before iterative lowest-rank pair merging.
   - **Incremental UTF-8 Detokenization:** Buffering raw decoded bytes until complete UTF-8 codepoints form so multi-byte characters/emojis split across BPE tokens stream cleanly.
3. **Canonical Pre-Norm Decoder-Only Transformer (`SmolLM2` / `Llama-3.2` / `Qwen2`):**
   - Residual stream architecture:
     $$h' = h + W_o \cdot \text{GQA}(\text{RoPE}(W_q \cdot \text{RMSNorm}(h)), \text{RoPE}(W_k \cdot \text{RMSNorm}(h)), W_v \cdot \text{RMSNorm}(h))$$
     $$h_{\text{out}} = h' + W_{\text{down}} \cdot \left(\text{SiLU}(W_{\text{gate}} \cdot \text{RMSNorm}(h')) \odot W_{\text{up}} \cdot \text{RMSNorm}(h')\right)$$
   - **Tied Embeddings:** When `tie_word_embeddings == true` (`SmolLM2-135M`, `Llama-3.2-1B`), `lm_head.weight` is omitted from Safetensors and aliases `model.embed_tokens.weight`.
   - **Last-Token Logits Optimization:** During autoregressive generation, projecting only the final sequence row `h[S - 1, :]` through `lm_head` saves $(S - 1) \times V \times D$ FLOPs on prefill.
4. **Autoregressive Decoding & Sampling:**
   - Greedy (`argmax`), Temperature scaling ($z_i / T$), Top-K truncation, and Nucleus (Top-P) cumulative probability filtering with deterministic seeded PRNG (`SplitMix64`).

---

## 2. Recommended Reading

- Radford et al. (2019), *Language Models are Unsupervised Multitask Learners* (GPT-2 Byte-Level BPE motivation).
- Touvron et al. (2023), *LLaMA: Open and Efficient Foundation Language Models* (Pre-norm RMSNorm + RoPE + SwiGLU architecture).
- HuggingFace Safetensors Design Spec (`https://huggingface.co/docs/safetensors/index`): zero-copy security & offset validation invariants.

---

## 3. Exact Modules to Create

| Crate / File | Responsibility |
| :--- | :--- |
| `crates/inferx-tokenizer/src/byte_level.rs` | GPT-2 / Llama-3 256-byte $\leftrightarrow$ Unicode bijection table. |
| `crates/inferx-tokenizer/src/bpe.rs` | From-scratch Byte-Level BPE encoder, pre-tokenizer, special-token matcher, and streaming UTF-8 detokenizer loading standard `tokenizer.json`. |
| `crates/inferx-model/src/safetensors.rs` | Zero-copy `mmap` single-file and sharded Safetensors loader with bounds & alignment validation. |
| `crates/inferx-model/src/config.rs` | `ModelConfig` parser for HuggingFace `config.json` (including `tie_word_embeddings`, `rope_theta`, multi-EOS). |
| `crates/inferx-model/src/llama.rs` | `LlamaModel` weight binder and `BumpArena`-backed stateless forward pass producing last-token logits. |
| `crates/inferx-model/src/sampler.rs` | Deterministic PRNG (`SplitMix64`) + Greedy, Temperature, Top-K, Top-P sampler. |
| `crates/inferx-cli/src/main.rs` | `inferx inspect <dir>` and `inferx generate <dir> --prompt ...` streaming CLI. |
| `python/inferx_val/export_mini_llama.py` | Generates a deterministic 2-layer Llama-3.2 Safetensors + `tokenizer.json` fixture + PyTorch golden logits & 8 greedy tokens. |
| `crates/inferx-model/tests/mini_llama_e2e.rs` | End-to-end integration test proving exact tokenizer, logit, and 8-token greedy parity against PyTorch. |

---

## 4. Acceptance Criteria

- [x] **AC-1 (Zero-Copy `mmap` Loading):** `SafetensorsFile` loads single and sharded checkpoints via `mmap` without copying weight payloads; malformed headers or out-of-bounds offsets return typed `InferxError`s.
- [x] **AC-2 (From-Scratch Byte-Level BPE):** Tokenizer encodes arbitrary ASCII, Unicode, emojis, and special tokens from `tokenizer.json` and round-trips losslessly with streaming UTF-8 detokenization.
- [x] **AC-3 (Tied & Untied Weights):** `LlamaModel` supports both `tie_word_embeddings: true` and explicit `lm_head.weight`.
- [x] **AC-4 (End-to-End PyTorch Parity):** Full 2-layer mini-Llama Safetensors checkpoint matches PyTorch last-token logits (`tied_f32`: $\max |\Delta| = 1.91 \times 10^{-6}$, `untied_f16`: $\max |\Delta| = 0.000$, cosine similarity `1.0000000`) and reproduces all 8 greedily generated tokens identically.
- [x] **AC-5 (Working CLI & CI):** `inferx inspect` and `inferx generate` execute cleanly on checkpoints, and `fmt`, `clippy -D warnings`, `cargo test --workspace`, and `pytest` pass in GitHub Actions.

---

## 5. Common Implementation Mistakes

1. **Forgetting `tie_word_embeddings: true`:** Fails with `missing tensor "lm_head.weight"` on `SmolLM2-135M` and `Llama-3.2-1B`.
2. **Unaligned Safetensors JSON Header Offsets:** A Safetensors JSON header length $N$ is not guaranteed to be a multiple of 4; `8 + N + offset` can be 2-byte or 1-byte aligned on synthetic files. Validate alignment explicitly and copy into an `AlignedBuffer` only on the rare unaligned fallback.
3. **Naively Decoding Each Token Independently to `String::from_utf8_lossy`:** Splits 4-byte UTF-8 emojis across BPE tokens into `` instead of buffering raw bytes until a valid UTF-8 boundary completes.
4. **Computing `lm_head` Across All $S$ Prompt Tokens:** Wastes $O(S \cdot V \cdot D)$ FLOPs when only the final token position `S - 1` predicts the next token.
