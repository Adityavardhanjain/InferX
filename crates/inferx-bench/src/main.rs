//! `inferx-bench` — Reproducible LLM inference benchmarking & memory profiling harness.
//!
//! Compares Milestone 2 stateless recomputation ($O(S^2)$) vs. Milestone 3 KV-cached decoding
//! ($O(S)$) across increasing generation horizons, measuring TTFT, TPOT, Prefill/Decode tok/s,
//! KV-cache footprint, peak `BumpArena` scratch bytes, and Linux `VmHWM` peak RSS.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use inferx_core::{BumpArena, CpuRefBackend};
use inferx_model::{LlamaModel, Sampler, SamplerConfig};
use inferx_runtime::{read_peak_rss_kib, InferenceEngine};

fn detect_cpu_model() -> String {
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
        for line in cpuinfo.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some((_, val)) = rest.split_once(':') {
                    return val.trim().to_string();
                }
            }
        }
    }
    "unknown-cpu".to_string()
}

struct ScalingRow {
    prompt_len: usize,
    gen_len: usize,
    uncached_total_ms: f64,
    uncached_tpot_ms: f64,
    cached_total_ms: f64,
    cached_ttft_ms: f64,
    cached_tpot_ms: f64,
    cached_decode_tps: f64,
    speedup: f64,
    kv_cache_bytes: usize,
    peak_arena_bytes: usize,
    peak_rss_kib: usize,
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let model_dir = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("fixtures/m02_mini_llama/tied_f32"));
    let out_json = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("benchmarks/results/m03_kv_cache_scaling.json"));

    let t_load = Instant::now();
    let model = match LlamaModel::load(&model_dir) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("fatal: failed to load {:?}: {e}", model_dir);
            process::exit(1);
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let backend = CpuRefBackend::new();
    let cpu_model = detect_cpu_model();

    let prompt_len = 16usize;
    let prompt_ids: Vec<u32> = (0..prompt_len)
        .map(|i| ((i * 7 + 11) % model.config().vocab_size) as u32)
        .collect();
    let gen_lengths = [16usize, 32, 64, 128];

    println!("\n=== InferX Milestone 3 — Uncached O(S^2) vs. KV-Cached O(S) Scaling Benchmark ===");
    println!("Host CPU:      {cpu_model}");
    println!(
        "Checkpoint:    {} (dtype={}, layers={}, hidden={}, load={load_ms:.2}ms)",
        model_dir.display(),
        model.dtype(),
        model.config().num_hidden_layers,
        model.config().hidden_size
    );
    println!(
        "{:<10} | {:>12} | {:>12} | {:>10} | {:>10} | {:>9} | {:>10}",
        "Gen Toks", "Uncached ms", "Cached ms", "Speedup", "TPOT ms", "Dec tok/s", "KV KiB"
    );
    println!("{}", "-".repeat(90));

    let mut rows = Vec::new();
    let mut engine = InferenceEngine::new(&model, prompt_len + 160, prompt_len).unwrap();

    for &gen_len in &gen_lengths {
        // 1. Uncached O(S^2) baseline (stateless recomputation)
        let mut arena =
            BumpArena::with_capacity(model.recommended_arena_bytes(prompt_len + gen_len)).unwrap();
        let mut sampler = Sampler::new(SamplerConfig::default());
        let mut seq = prompt_ids.clone();
        let t_uncached = Instant::now();
        for _ in 0..gen_len {
            let logits = model
                .forward_last_logits(&backend, &seq, &mut arena)
                .unwrap()
                .to_f32_vec();
            let next = sampler.sample(&logits);
            seq.push(next);
        }
        let uncached_total_ms = t_uncached.elapsed().as_secs_f64() * 1000.0;
        let uncached_tpot_ms = uncached_total_ms / gen_len as f64;

        // 2. KV-Cached O(S) engine (zero-alloc decode)
        let (_, metrics) = engine
            .generate(
                &model,
                &backend,
                &prompt_ids,
                gen_len,
                SamplerConfig::default(),
                |_| {},
            )
            .unwrap();

        let speedup = uncached_total_ms / metrics.total_ms.max(1e-6);
        let peak_rss_kib = read_peak_rss_kib().unwrap_or(0);

        println!(
            "{:<10} | {:>12.2} | {:>12.2} | {:>9.2}x | {:>10.3} | {:>9.1} | {:>10.2}",
            gen_len,
            uncached_total_ms,
            metrics.total_ms,
            speedup,
            metrics.tpot_ms,
            metrics.decode_tok_per_s,
            metrics.kv_cache_bytes as f64 / 1024.0
        );

        rows.push(ScalingRow {
            prompt_len,
            gen_len,
            uncached_total_ms,
            uncached_tpot_ms,
            cached_total_ms: metrics.total_ms,
            cached_ttft_ms: metrics.ttft_ms,
            cached_tpot_ms: metrics.tpot_ms,
            cached_decode_tps: metrics.decode_tok_per_s,
            speedup,
            kv_cache_bytes: metrics.kv_cache_bytes,
            peak_arena_bytes: metrics.peak_arena_bytes,
            peak_rss_kib,
        });
    }

    if let Some(parent) = out_json.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"milestone\": \"M03-memory-architecture-and-benchmarking\",\n");
    json.push_str("  \"backend\": \"cpu-ref\",\n");
    json.push_str(&format!(
        "  \"host_cpu\": \"{}\",\n",
        cpu_model.replace('"', "\\\"")
    ));
    json.push_str(&format!("  \"load_ms\": {load_ms:.4},\n"));
    json.push_str(&format!(
        "  \"kv_bytes_per_token\": {},\n",
        engine.kv_cache().bytes_per_token()
    ));
    json.push_str("  \"scaling\": [\n");
    for (i, r) in rows.iter().enumerate() {
        let comma = if i + 1 == rows.len() { "" } else { "," };
        json.push_str(&format!(
            "    {{ \"prompt_len\": {}, \"gen_len\": {}, \"uncached_total_ms\": {:.4}, \"uncached_tpot_ms\": {:.4}, \"cached_total_ms\": {:.4}, \"cached_ttft_ms\": {:.4}, \"cached_tpot_ms\": {:.4}, \"cached_decode_tok_per_s\": {:.2}, \"speedup\": {:.3}, \"kv_cache_bytes\": {}, \"peak_arena_bytes\": {}, \"peak_rss_kib\": {} }}{}\n",
            r.prompt_len,
            r.gen_len,
            r.uncached_total_ms,
            r.uncached_tpot_ms,
            r.cached_total_ms,
            r.cached_ttft_ms,
            r.cached_tpot_ms,
            r.cached_decode_tps,
            r.speedup,
            r.kv_cache_bytes,
            r.peak_arena_bytes,
            r.peak_rss_kib,
            comma
        ));
    }
    json.push_str("  ]\n}\n");
    fs::write(&out_json, json).unwrap();
    println!("\nSaved raw M03 scaling report -> {:?}\n", out_json);
}
