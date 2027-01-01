//! Reproducible Milestone 1 Roofline Baseline Benchmark (`CpuRefBackend`).
//!
//! Records raw single-threaded GFLOP/s and effective memory bandwidth (GB/s) of the
//! unoptimized pure-Rust reference operators on shapes derived from `Llama-3.2-1B`
//! (`hidden_dim = 2048`, `intermediate_dim = 8192`, `H_q = 32`, `H_kv = 8`, `head_dim = 64`),
//! preserving host CPU metadata in `benchmarks/results/m01_ref_baseline.json`.
//!
//! Run via: `cargo test --release --package inferx-core --test ref_baseline_bench -- --ignored --nocapture`

use std::fs;
use std::path::Path;
use std::time::Instant;

use inferx_core::{ComputeBackend, CpuRefBackend, DType, Shape, TensorBuf};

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

fn fill_deterministic(shape: Shape, dtype: DType, seed_offset: usize) -> TensorBuf {
    let n = shape.numel();
    let vals: Vec<f32> = (0..n)
        .map(|i| (((i.wrapping_mul(131).wrapping_add(seed_offset)) % 251) as f32 - 125.0) * 0.004)
        .collect();
    TensorBuf::from_f32_slice(shape, dtype, &vals).unwrap()
}

struct BenchRecord {
    name: &'static str,
    dtype: &'static str,
    iters: usize,
    median_ms: f64,
    gflops: f64,
    gb_per_sec: f64,
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

#[test]
#[ignore = "benchmark target: invoke explicitly in --release via `make bench`"]
fn record_milestone_01_ref_baseline() {
    let backend = CpuRefBackend::new();
    let cpu_model = detect_cpu_model();
    let mut records: Vec<BenchRecord> = Vec::new();

    println!("\n=== InferX Milestone 1 — CpuRefBackend Roofline Baseline ===");
    println!("Host CPU: {cpu_model}");

    // 1. Prefill Linear Projection (M=64, K=2048, N=2048 — Llama-3.2-1B W_q)
    {
        let (m, k, n, iters) = (64usize, 2048usize, 2048usize, 5usize);
        let a = fill_deterministic(Shape::new(&[m, k]).unwrap(), DType::F32, 1);
        let b = fill_deterministic(Shape::new(&[n, k]).unwrap(), DType::F32, 7);
        let mut c = TensorBuf::zeros(Shape::new(&[m, n]).unwrap(), DType::F32).unwrap();

        // Warmup
        backend
            .matmul(&a.view(), &b.view(), true, &mut c.view_mut())
            .unwrap();

        let mut samples_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            backend
                .matmul(&a.view(), &b.view(), true, &mut c.view_mut())
                .unwrap();
            samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let med_ms = median(samples_ms);
        let secs = med_ms / 1000.0;
        let flops = (2 * m * n * k) as f64;
        let bytes = ((m * k + n * k + m * n) * 4) as f64;
        records.push(BenchRecord {
            name: "gemm_prefill_64x2048x2048",
            dtype: "F32",
            iters,
            median_ms: med_ms,
            gflops: flops / secs / 1e9,
            gb_per_sec: bytes / secs / 1e9,
        });
    }

    // 2. Decode GEMV Projection (M=1, K=2048, N=8192 — Llama-3.2-1B MLP W_gate) in F32 and F16!
    for (dt, tag, b_elem) in [(DType::F32, "F32", 4usize), (DType::F16, "F16", 2usize)] {
        let (m, k, n, iters) = (1usize, 2048usize, 8192usize, 9usize);
        let a = fill_deterministic(Shape::new(&[m, k]).unwrap(), dt, 3);
        let b = fill_deterministic(Shape::new(&[n, k]).unwrap(), dt, 11);
        let mut c = TensorBuf::zeros(Shape::new(&[m, n]).unwrap(), dt).unwrap();

        backend
            .matmul(&a.view(), &b.view(), true, &mut c.view_mut())
            .unwrap();

        let mut samples_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            backend
                .matmul(&a.view(), &b.view(), true, &mut c.view_mut())
                .unwrap();
            samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let med_ms = median(samples_ms);
        let secs = med_ms / 1000.0;
        let flops = (2 * m * n * k) as f64;
        let bytes = ((m * k + n * k + m * n) * b_elem) as f64;
        records.push(BenchRecord {
            name: "gemv_decode_1x2048x8192",
            dtype: tag,
            iters,
            median_ms: med_ms,
            gflops: flops / secs / 1e9,
            gb_per_sec: bytes / secs / 1e9,
        });
    }

    // 3. RMSNorm (S=512, D=2048)
    {
        let (s, d, iters) = (512usize, 2048usize, 25usize);
        let x = fill_deterministic(Shape::new(&[s, d]).unwrap(), DType::F32, 19);
        let w = fill_deterministic(Shape::new(&[d]).unwrap(), DType::F32, 23);
        let mut y = TensorBuf::zeros(Shape::new(&[s, d]).unwrap(), DType::F32).unwrap();

        backend
            .rmsnorm(&x.view(), &w.view(), 1e-5, &mut y.view_mut())
            .unwrap();

        let mut samples_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            backend
                .rmsnorm(&x.view(), &w.view(), 1e-5, &mut y.view_mut())
                .unwrap();
            samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let med_ms = median(samples_ms);
        let secs = med_ms / 1000.0;
        let flops = (4 * s * d) as f64;
        // Reads x + w, writes y
        let bytes = ((2 * s * d + d) * 4) as f64;
        records.push(BenchRecord {
            name: "rmsnorm_512x2048",
            dtype: "F32",
            iters,
            median_ms: med_ms,
            gflops: flops / secs / 1e9,
            gb_per_sec: bytes / secs / 1e9,
        });
    }

    // 4. GQA Causal Attention Decode (S_q=1, S_kv=512, H_q=32, H_kv=8, head_dim=64)
    {
        let (sq, skv, hq, hkv, d, iters) = (1usize, 512usize, 32usize, 8usize, 64usize, 25usize);
        let q = fill_deterministic(Shape::new(&[sq, hq, d]).unwrap(), DType::F32, 29);
        let k = fill_deterministic(Shape::new(&[skv, hkv, d]).unwrap(), DType::F32, 31);
        let v = fill_deterministic(Shape::new(&[skv, hkv, d]).unwrap(), DType::F32, 37);
        let mut out = TensorBuf::zeros(Shape::new(&[sq, hq, d]).unwrap(), DType::F32).unwrap();

        backend
            .causal_attention(
                &q.view(),
                &k.view(),
                &v.view(),
                skv - 1,
                &mut out.view_mut(),
            )
            .unwrap();

        let mut samples_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            backend
                .causal_attention(
                    &q.view(),
                    &k.view(),
                    &v.view(),
                    skv - 1,
                    &mut out.view_mut(),
                )
                .unwrap();
            samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let med_ms = median(samples_ms);
        let secs = med_ms / 1000.0;
        let flops = (4 * sq * skv * hq * d) as f64;
        // Unique DRAM bytes touched (K and V have only H_kv heads!)
        let bytes = ((sq * hq * d + 2 * skv * hkv * d + sq * hq * d) * 4) as f64;
        records.push(BenchRecord {
            name: "gqa_causal_attn_decode_skv512_hq32_hkv8_d64",
            dtype: "F32",
            iters,
            median_ms: med_ms,
            gflops: flops / secs / 1e9,
            gb_per_sec: bytes / secs / 1e9,
        });
    }

    println!(
        "{:<44} | {:<5} | {:>10} | {:>10} | {:>10}",
        "Kernel", "DType", "Median ms", "GFLOP/s", "Eff. GB/s"
    );
    println!("{}", "-".repeat(92));
    for r in &records {
        println!(
            "{:<44} | {:<5} | {:>10.3} | {:>10.3} | {:>10.3}",
            r.name, r.dtype, r.median_ms, r.gflops, r.gb_per_sec
        );
    }

    // Persist reproducible JSON report (zero fabricated numbers, raw measurements + host CPU).
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let results_dir = root.join("benchmarks").join("results");
    fs::create_dir_all(&results_dir).unwrap();
    let out_json = results_dir.join("m01_ref_baseline.json");

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"milestone\": \"M01-mathematical-and-tensor-foundations\",\n");
    json.push_str("  \"backend\": \"cpu-ref\",\n");
    json.push_str("  \"threads\": 1,\n");
    json.push_str(&format!(
        "  \"host_cpu\": \"{}\",\n",
        cpu_model.replace('"', "\\\"")
    ));
    json.push_str("  \"benchmarks\": [\n");
    for (idx, r) in records.iter().enumerate() {
        let comma = if idx + 1 == records.len() { "" } else { "," };
        json.push_str(&format!(
            "    {{ \"name\": \"{}\", \"dtype\": \"{}\", \"iters\": {}, \"median_ms\": {:.4}, \"gflops\": {:.4}, \"effective_gb_per_sec\": {:.4} }}{}\n",
            r.name, r.dtype, r.iters, r.median_ms, r.gflops, r.gb_per_sec, comma
        ));
    }
    json.push_str("  ]\n}\n");

    fs::write(&out_json, json).unwrap();
    println!("\nSaved raw baseline report -> {:?}\n", out_json);
}
