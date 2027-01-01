//! End-to-End PyTorch Parity Test for Milestone 2 (`LlamaModel` + `SafetensorsStore` + BPE).
//!
//! Verifies both `tied_f32` (`tie_word_embeddings: true`) and `untied_f16` (explicit `lm_head`)
//! 2-layer Llama-3.2 Safetensors checkpoints against PyTorch ground-truth prompt logits and
//! 8-step greedy autoregressive generation.

use std::fs;
use std::path::{Path, PathBuf};

use inferx_core::fixture::load_golden_tensor;
use inferx_core::{BumpArena, CpuRefBackend, DType};
use inferx_model::{LlamaModel, Sampler, SamplerConfig};
use inferx_tokenizer::ByteLevelBpeTokenizer;
use serde::Deserialize;

#[derive(Deserialize)]
struct GoldenReference {
    prompt: String,
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
}

fn mini_llama_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("fixtures")
        .join("m02_mini_llama")
}

fn verify_checkpoint(variant_dir: &Path, tol_abs: f32, min_cos: f64) {
    assert!(
        variant_dir.exists(),
        "Mini-Llama fixture {:?} missing! Run `make golden` first.",
        variant_dir
    );

    let golden: GoldenReference = serde_json::from_str(
        &fs::read_to_string(variant_dir.join("golden_reference.json")).unwrap(),
    )
    .unwrap();
    let expected_logits = load_golden_tensor(variant_dir.join("golden_logits.ifxgold")).unwrap();

    // 1. Load zero-copy mmap Safetensors checkpoint and Byte-Level BPE tokenizer
    let model = LlamaModel::load(variant_dir).unwrap();
    let tokenizer = ByteLevelBpeTokenizer::from_file(variant_dir.join("tokenizer.json")).unwrap();

    // 2. Verify exact BPE encoding (with BOS prepend) matches reference token IDs
    let mut encoded = vec![model.config().bos_token_id.unwrap()];
    encoded.extend(tokenizer.encode(&golden.prompt));
    assert_eq!(
        encoded, golden.prompt_ids,
        "BPE tokenization mismatch for {:?}",
        variant_dir
    );
    assert_eq!(tokenizer.decode(&encoded, true), golden.prompt);

    // 3. Run prompt forward pass & verify exact last-token logits parity
    let backend = CpuRefBackend::new();
    let mut arena = BumpArena::with_capacity(model.recommended_arena_bytes(32)).unwrap();
    let actual_logits = model
        .forward_last_logits(&backend, &encoded, &mut arena)
        .unwrap();

    let got_f32 = actual_logits.to_f32_vec();
    let exp_f32 = expected_logits.to_f32_vec();
    assert_eq!(got_f32.len(), exp_f32.len());

    let mut max_err = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&a, &b) in got_f32.iter().zip(exp_f32.iter()) {
        max_err = max_err.max((a - b).abs());
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);

    println!(
        "  [E2E-PARITY] {:<14} ({:<4}) | max_logit_err={:.3e} (<= {:.1e}) | cos={:.7} | peak_arena={}B",
        variant_dir.file_name().unwrap().to_string_lossy(),
        model.dtype().as_str(),
        max_err,
        tol_abs,
        cos,
        arena.peak_used_bytes()
    );
    assert!(
        max_err <= tol_abs,
        "max_logit_err {max_err:.3e} exceeded {tol_abs:.3e}"
    );
    assert!(cos >= min_cos, "cosine similarity {cos:.7} < {min_cos:.7}");

    // 4. Verify 8-step greedy autoregressive generation matches PyTorch token-for-token!
    let mut sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });
    let mut seq = encoded;
    let mut generated = Vec::with_capacity(golden.generated_ids.len());
    for step in 0..golden.generated_ids.len() {
        let logits = if step == 0 {
            actual_logits.to_f32_vec()
        } else {
            model
                .forward_last_logits(&backend, &seq, &mut arena)
                .unwrap()
                .to_f32_vec()
        };
        let next_tok = sampler.sample(&logits);
        generated.push(next_tok);
        seq.push(next_tok);
    }

    assert_eq!(
        generated, golden.generated_ids,
        "8-step greedy token sequence diverged from PyTorch on {:?}",
        variant_dir
    );
}

#[test]
fn test_mini_llama_tied_f32_and_untied_f16_end_to_end() {
    let root = mini_llama_root();
    println!("\n=== InferX Milestone 2 — End-to-End Mini-Llama PyTorch Parity ===");
    verify_checkpoint(&root.join("tied_f32"), 1.0e-4, 0.999_999);
    verify_checkpoint(&root.join("untied_f16"), 5.0e-3, 0.999_99);
    assert_eq!(DType::F32.size_bytes(), 4);
}
