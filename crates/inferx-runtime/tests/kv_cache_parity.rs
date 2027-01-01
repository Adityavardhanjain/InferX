//! Milestone 3 — AC-1: Exact KV-Cache Parity Gate.
//!
//! Proves that prefill + 16-step KV-cached autoregressive decoding (`ContiguousKvCache`)
//! produces identical greedy tokens and numerically equivalent logits to full stateless
//! Milestone 2 recomputation across both `tied_f32` and `untied_f16` checkpoints.

use std::path::{Path, PathBuf};

use inferx_core::{BumpArena, CpuRefBackend};
use inferx_model::{DecodeWorkspace, LlamaModel, Sampler, SamplerConfig};
use inferx_runtime::{ContiguousKvCache, InferenceEngine};
use inferx_tokenizer::ByteLevelBpeTokenizer;

fn mini_llama_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("fixtures")
        .join("m02_mini_llama")
}

fn verify_kv_cache_matches_stateless(variant_dir: &Path, tol: f32) {
    let model = LlamaModel::load(variant_dir).unwrap();
    let tokenizer = ByteLevelBpeTokenizer::from_file(variant_dir.join("tokenizer.json")).unwrap();
    let backend = CpuRefBackend::new();

    let mut prompt_ids = vec![model.config().bos_token_id.unwrap()];
    prompt_ids.extend(tokenizer.encode("hello world! InferX"));

    let gen_steps = 16usize;

    // 1. Run Milestone 2 stateless full-context recomputation (ground truth)
    let mut stateless_arena =
        BumpArena::with_capacity(model.recommended_arena_bytes(prompt_ids.len() + gen_steps))
            .unwrap();
    let mut stateless_sampler = Sampler::new(SamplerConfig::default());
    let mut stateless_seq = prompt_ids.clone();
    let mut stateless_tokens = Vec::with_capacity(gen_steps);
    let mut stateless_step_logits = Vec::with_capacity(gen_steps);

    for _ in 0..gen_steps {
        let logits = model
            .forward_last_logits(&backend, &stateless_seq, &mut stateless_arena)
            .unwrap()
            .to_f32_vec();
        let next = stateless_sampler.sample(&logits);
        stateless_step_logits.push(logits);
        stateless_tokens.push(next);
        stateless_seq.push(next);
    }

    // 2. Run Milestone 3 KV-cached prefill + 1-token decode step-by-step and compare EVERY step!
    let mut kv = ContiguousKvCache::for_model(&model, prompt_ids.len() + gen_steps).unwrap();
    let mut ws = DecodeWorkspace::new(&model, prompt_ids.len()).unwrap();
    let mut cached_sampler = Sampler::new(SamplerConfig::default());
    let mut max_logit_diff = 0.0_f32;
    let mut cached_tokens = Vec::with_capacity(gen_steps);

    for (step, expected_logits) in stateless_step_logits.iter().enumerate() {
        let input_slice: &[u32] = if step == 0 {
            &prompt_ids
        } else {
            &cached_tokens[step - 1..step]
        };
        model
            .forward_cached_into(&backend, input_slice, &mut kv, &mut ws)
            .unwrap();
        let got_logits = ws.logits_f32();
        for (&a, &b) in got_logits.iter().zip(expected_logits.iter()) {
            max_logit_diff = max_logit_diff.max((a - b).abs());
        }
        let next = cached_sampler.sample(got_logits);
        cached_tokens.push(next);
    }

    assert_eq!(cached_tokens, stateless_tokens, "KV-cache tokens diverged!");
    assert!(
        max_logit_diff <= tol,
        "KV-cache max logit diff {max_logit_diff:.3e} exceeded {tol:.3e}"
    );

    // 3. Also verify high-level `InferenceEngine::generate` matches identically
    let mut engine =
        InferenceEngine::new(&model, prompt_ids.len() + gen_steps, prompt_ids.len()).unwrap();
    let (engine_tokens, metrics) = engine
        .generate(
            &model,
            &backend,
            &prompt_ids,
            gen_steps,
            SamplerConfig::default(),
            |_| {},
        )
        .unwrap();
    assert_eq!(engine_tokens, stateless_tokens);

    println!(
        "  [KV-PARITY] {:<12} ({:<4}) | 16/16 tokens EXACT | max_logit_diff={:.3e} | kv={}B | peak_arena={}B",
        variant_dir.file_name().unwrap().to_string_lossy(),
        model.dtype().as_str(),
        max_logit_diff,
        metrics.kv_cache_bytes,
        metrics.peak_arena_bytes
    );
}

#[test]
fn test_kv_cache_parity_tied_f32_and_untied_f16() {
    let root = mini_llama_root();
    println!("\n=== InferX Milestone 3 — KV-Cache vs. Stateless Parity Gate ===");
    verify_kv_cache_matches_stateless(&root.join("tied_f32"), 1.0e-5);
    verify_kv_cache_matches_stateless(&root.join("untied_f16"), 5.0e-3);
}
