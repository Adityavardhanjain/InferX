//! Milestone 7 — Lossless Speculative Decoding Parity & Acceptance Telemetry Gate.

use std::fs;
use std::path::Path;

use inferx_core::CpuRefBackend;
use inferx_model::{LlamaModel, SamplerConfig};
use inferx_runtime::{InferenceEngine, SpeculativeConfig, SpeculativeDecoder};
use inferx_tokenizer::ByteLevelBpeTokenizer;

#[test]
fn test_speculative_decoding_lossless_greedy_equivalence() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let tied_dir = root
        .join("fixtures")
        .join("m02_mini_llama")
        .join("tied_f32");
    let untied_dir = root
        .join("fixtures")
        .join("m02_mini_llama")
        .join("untied_f16");

    let target_model = LlamaModel::load(&tied_dir).unwrap();
    // Use `untied_f16` (independent random weights) as a divergent draft model to stress-test
    // rejection sampling + KV-cache truncation rollbacks!
    let divergent_draft = LlamaModel::load(&untied_dir).unwrap();
    let tok = ByteLevelBpeTokenizer::from_file(tied_dir.join("tokenizer.json")).unwrap();
    let backend = CpuRefBackend::new();

    let mut prompt = vec![target_model.config().bos_token_id.unwrap()];
    prompt.extend(tok.encode("hello world! InferX"));
    let gen_len = 24usize;

    // 1. Standard target model greedy baseline (24 tokens = 24 target forward passes)
    let mut base_eng =
        InferenceEngine::new(&target_model, prompt.len() + gen_len + 8, prompt.len()).unwrap();
    let (expected_tokens, _) = base_eng
        .generate(
            &target_model,
            &backend,
            &prompt,
            gen_len,
            SamplerConfig::default(),
            |_| {},
        )
        .unwrap();

    // 2. High-acceptance speculative regime (matched draft, K=4 -> up to 5 tokens/target pass!)
    let mut spec_matched = SpeculativeDecoder::new(
        &target_model,
        &target_model,
        prompt.len() + gen_len + 16,
        prompt.len(),
        4,
        42,
    )
    .unwrap();
    let (toks_matched, stats_matched) = spec_matched
        .generate(
            &target_model,
            &target_model,
            &backend,
            &prompt,
            gen_len,
            SpeculativeConfig {
                draft_k: 4,
                temperature: 0.0,
                seed: 42,
            },
        )
        .unwrap();
    assert_eq!(
        toks_matched, expected_tokens,
        "Matched speculative decoding diverged from exact target output!"
    );
    assert_eq!(stats_matched.acceptance_rate, 1.0);
    assert!(
        stats_matched.tokens_per_target_pass >= 4.0,
        "Expected >= 4.0 tokens/target pass at 100% acceptance, got {:.2}",
        stats_matched.tokens_per_target_pass
    );

    // 3. Partial/low-acceptance regime (divergent draft weights -> heavy KV rollback stress test!)
    let mut spec_div = SpeculativeDecoder::new(
        &divergent_draft,
        &target_model,
        prompt.len() + gen_len + 16,
        prompt.len(),
        4,
        42,
    )
    .unwrap();
    let (toks_div, stats_div) = spec_div
        .generate(
            &divergent_draft,
            &target_model,
            &backend,
            &prompt,
            gen_len,
            SpeculativeConfig {
                draft_k: 4,
                temperature: 0.0,
                seed: 42,
            },
        )
        .unwrap();
    assert_eq!(
        toks_div, expected_tokens,
        "Divergent-draft speculative decoding must STILL be 100% lossless vs target!"
    );

    println!(
        "\n=== InferX Milestone 7 — Lossless Speculative Decoding Verification ===\n  \
         [MATCHED-DRAFT  K=4] 24/24 EXACT | accept={:.1}% | target_passes={} | toks/pass={:.2}\n  \
         [DIVERGENT-DRFT K=4] 24/24 EXACT | accept={:.1}% | target_passes={} | toks/pass={:.2}",
        stats_matched.acceptance_rate * 100.0,
        stats_matched.target_forward_passes,
        stats_matched.tokens_per_target_pass,
        stats_div.acceptance_rate * 100.0,
        stats_div.target_forward_passes,
        stats_div.tokens_per_target_pass
    );

    // Persist reproducible M07 verification telemetry
    let out_dir = root.join("benchmarks").join("results");
    let _ = fs::create_dir_all(&out_dir);
    let json = format!(
        "{{\n  \"milestone\": \"M07-paged-kv-and-speculative-decoding\",\n  \"matched_draft_k4\": {{ \"tokens\": {}, \"target_passes\": {}, \"acceptance_rate\": {:.4}, \"tokens_per_target_pass\": {:.3} }},\n  \"divergent_draft_k4\": {{ \"tokens\": {}, \"target_passes\": {}, \"acceptance_rate\": {:.4}, \"tokens_per_target_pass\": {:.3} }}\n}}\n",
        stats_matched.total_generated,
        stats_matched.target_forward_passes,
        stats_matched.acceptance_rate,
        stats_matched.tokens_per_target_pass,
        stats_div.total_generated,
        stats_div.target_forward_passes,
        stats_div.acceptance_rate,
        stats_div.tokens_per_target_pass,
    );
    let _ = fs::write(out_dir.join("m07_paged_and_speculative.json"), json);
}
