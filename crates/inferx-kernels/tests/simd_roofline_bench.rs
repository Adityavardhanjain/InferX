//! Milestone 4 — Reproducible Roofline & Hybrid P/E-Core Scaling Benchmark (`CpuSimdBackend` + `Q8_0`/`Q4_0`).
//!
//! Runs the exact canonical `Llama-3.2-1B` kernel shapes from Milestone 1 (`hidden=2048`,
//! `intermediate=8192`, `H_q=32`, `H_kv=8`, `head_dim=64`) and records raw measurements +
//! 1..12 thread scaling into `benchmarks/results/m04_simd_quant_roofline.json`.
//!
//! Run via: `cargo test --release --package inferx-kernels --test simd_roofline_bench -- --ignored --nocapture`

use std::fs;
use std::path::Path;
use std::time::Instant;

use inferx_core::{ComputeBackend, DType, Shape, TensorBuf};
use inferx_kernels::{
    detect_cpu_caps, quantize_vector_q8, CpuSimdBackend, QuantizedMatrixQ4, QuantizedMatrixQ8,
};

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

fn fill_f32(len: usize, seed_offset: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i.wrapping_mul(131).wrapping_add(seed_offset)) % 251) as f32 - 125.0) * 0.004)
        .collect()
}

fn median(mut s: Vec<f64>) -> f64 {
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

struct KernelRecord {
    name: &'static str,
    dtype: &'static str,
    threads: usize,
    median_ms: f64,
    gflops: f64,
    gb_per_sec: f64,
    speedup_vs_m01: f64,
}

#[test]
#[ignore = "benchmark target: invoke in --release via `make bench-simd`"]
fn record_milestone_04_simd_quant_roofline() {
    let caps = detect_cpu_caps();
    let cpu_model = detect_cpu_model();
    // Use physical core count (10 on i7-1265U) or auto (0) for headline comparison.
    let best_threads = 0usize;
    let simd = CpuSimdBackend::with_threads(best_threads);
    let mut records: Vec<KernelRecord> = Vec::new();

    println!("\n=== InferX Milestone 4 — CpuSimdBackend + AVX-VNNI Roofline Benchmark ===");
    println!(
        "Host CPU: {cpu_model} (avx2={}, fma={}, f16c={}, avx_vnni={}, hw_threads={})",
        caps.avx2(),
        caps.fma(),
        caps.f16c(),
        caps.avx_vnni(),
        caps.hardware_threads
    );

    // 1. Prefill GEMM: 64x2048x2048 (F32) — M01 baseline: 876.413 ms
    {
        let (m, k, n, iters) = (64, 2048, 2048, 15);
        let a = TensorBuf::from_f32_slice(
            Shape::new(&[m, k]).unwrap(),
            DType::F32,
            &fill_f32(m * k, 1),
        )
        .unwrap();
        let b = TensorBuf::from_f32_slice(
            Shape::new(&[n, k]).unwrap(),
            DType::F32,
            &fill_f32(n * k, 7),
        )
        .unwrap();
        let mut c = TensorBuf::zeros(Shape::new(&[m, n]).unwrap(), DType::F32).unwrap();

        simd.matmul(&a.view(), &b.view(), true, &mut c.view_mut())
            .unwrap();
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            simd.matmul(&a.view(), &b.view(), true, &mut c.view_mut())
                .unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let ms = median(samples);
        let s = ms / 1000.0;
        let flops = (2 * m * n * k) as f64;
        let bytes = ((m * k + n * k + m * n) * 4) as f64;
        records.push(KernelRecord {
            name: "gemm_prefill_64x2048x2048",
            dtype: "F32",
            threads: caps.hardware_threads as usize,
            median_ms: ms,
            gflops: flops / s / 1e9,
            gb_per_sec: bytes / s / 1e9,
            speedup_vs_m01: 876.413 / ms,
        });
    }

    // 2. Decode GEMV: 1x2048x8192 (F32, F16, Q8_0, Q4_0) — M01 baselines: F32=54.345ms, F16=55.709ms
    let (m, k, n, iters) = (1usize, 2048usize, 8192usize, 25usize);
    let a_vec = fill_f32(k, 3);
    let b_vec = fill_f32(n * k, 11);

    for (dt, tag, b_elem, m01_ms) in [
        (DType::F32, "F32", 4usize, 54.345_f64),
        (DType::F16, "F16", 2usize, 55.709_f64),
    ] {
        let a = TensorBuf::from_f32_slice(Shape::new(&[m, k]).unwrap(), dt, &a_vec).unwrap();
        let b = TensorBuf::from_f32_slice(Shape::new(&[n, k]).unwrap(), dt, &b_vec).unwrap();
        let mut c = TensorBuf::zeros(Shape::new(&[m, n]).unwrap(), dt).unwrap();

        simd.matmul(&a.view(), &b.view(), true, &mut c.view_mut())
            .unwrap();
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            simd.matmul(&a.view(), &b.view(), true, &mut c.view_mut())
                .unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let ms = median(samples);
        let s = ms / 1000.0;
        let flops = (2 * m * n * k) as f64;
        let bytes = ((m * k + n * k + m * n) * b_elem) as f64;
        records.push(KernelRecord {
            name: "gemv_decode_1x2048x8192",
            dtype: tag,
            threads: caps.hardware_threads as usize,
            median_ms: ms,
            gflops: flops / s / 1e9,
            gb_per_sec: bytes / s / 1e9,
            speedup_vs_m01: m01_ms / ms,
        });
    }

    // 2b. Q8_0 and Q4_0 AVX-VNNI Decode GEMV (1x2048x8192)
    let x_q8 = quantize_vector_q8(&a_vec).unwrap();
    let w_q8 = QuantizedMatrixQ8::from_f32(n, k, &b_vec).unwrap();
    let w_q4 = QuantizedMatrixQ4::from_f32(n, k, &b_vec).unwrap();
    let mut out_q = vec![0.0_f32; n];

    {
        w_q8.gemv(&x_q8, &mut out_q, best_threads).unwrap();
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            w_q8.gemv(&x_q8, &mut out_q, best_threads).unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let ms = median(samples);
        let s = ms / 1000.0;
        let flops = (2 * n * k) as f64;
        let bytes = (w_q8.size_bytes() + x_q8.len() * 36 + n * 4) as f64;
        records.push(KernelRecord {
            name: "gemv_decode_1x2048x8192",
            dtype: "Q8_0",
            threads: caps.hardware_threads as usize,
            median_ms: ms,
            gflops: flops / s / 1e9,
            gb_per_sec: bytes / s / 1e9,
            speedup_vs_m01: 55.709 / ms,
        });
    }
    {
        w_q4.gemv(&x_q8, &mut out_q, best_threads).unwrap();
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            w_q4.gemv(&x_q8, &mut out_q, best_threads).unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let ms = median(samples);
        let s = ms / 1000.0;
        let flops = (2 * n * k) as f64;
        let bytes = (w_q4.size_bytes() + x_q8.len() * 36 + n * 4) as f64;
        records.push(KernelRecord {
            name: "gemv_decode_1x2048x8192",
            dtype: "Q4_0",
            threads: caps.hardware_threads as usize,
            median_ms: ms,
            gflops: flops / s / 1e9,
            gb_per_sec: bytes / s / 1e9,
            speedup_vs_m01: 55.709 / ms,
        });
    }

    // 3. RMSNorm (512x2048) — M01 baseline: 6.617 ms
    {
        let (s_len, d, it) = (512, 2048, 35);
        let x = TensorBuf::from_f32_slice(
            Shape::new(&[s_len, d]).unwrap(),
            DType::F32,
            &fill_f32(s_len * d, 19),
        )
        .unwrap();
        let w = TensorBuf::from_f32_slice(Shape::new(&[d]).unwrap(), DType::F32, &fill_f32(d, 23))
            .unwrap();
        let mut y = TensorBuf::zeros(Shape::new(&[s_len, d]).unwrap(), DType::F32).unwrap();
        simd.rmsnorm(&x.view(), &w.view(), 1e-5, &mut y.view_mut())
            .unwrap();
        let mut samples = Vec::with_capacity(it);
        for _ in 0..it {
            let t0 = Instant::now();
            simd.rmsnorm(&x.view(), &w.view(), 1e-5, &mut y.view_mut())
                .unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let ms = median(samples);
        let secs = ms / 1000.0;
        records.push(KernelRecord {
            name: "rmsnorm_512x2048",
            dtype: "F32",
            threads: 1,
            median_ms: ms,
            gflops: ((4 * s_len * d) as f64) / secs / 1e9,
            gb_per_sec: (((2 * s_len * d + d) * 4) as f64) / secs / 1e9,
            speedup_vs_m01: 6.617 / ms,
        });
    }

    // 4. GQA Causal Attention Decode (S_kv=512, H_q=32, H_kv=8, d=64) — M01 baseline: 4.710 ms
    {
        let (sq, skv, hq, hkv, d, it) = (1, 512, 32, 8, 64, 35);
        let q = TensorBuf::from_f32_slice(
            Shape::new(&[sq, hq, d]).unwrap(),
            DType::F32,
            &fill_f32(sq * hq * d, 29),
        )
        .unwrap();
        let kv_k = TensorBuf::from_f32_slice(
            Shape::new(&[skv, hkv, d]).unwrap(),
            DType::F32,
            &fill_f32(skv * hkv * d, 31),
        )
        .unwrap();
        let kv_v = TensorBuf::from_f32_slice(
            Shape::new(&[skv, hkv, d]).unwrap(),
            DType::F32,
            &fill_f32(skv * hkv * d, 37),
        )
        .unwrap();
        let mut out = TensorBuf::zeros(Shape::new(&[sq, hq, d]).unwrap(), DType::F32).unwrap();
        simd.causal_attention(
            &q.view(),
            &kv_k.view(),
            &kv_v.view(),
            skv - 1,
            &mut out.view_mut(),
        )
        .unwrap();
        let mut samples = Vec::with_capacity(it);
        for _ in 0..it {
            let t0 = Instant::now();
            simd.causal_attention(
                &q.view(),
                &kv_k.view(),
                &kv_v.view(),
                skv - 1,
                &mut out.view_mut(),
            )
            .unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let ms = median(samples);
        let secs = ms / 1000.0;
        let flops = (4 * sq * skv * hq * d) as f64;
        let bytes = ((sq * hq * d + 2 * skv * hkv * d + sq * hq * d) * 4) as f64;
        records.push(KernelRecord {
            name: "gqa_causal_attn_decode_skv512_hq32_hkv8_d64",
            dtype: "F32",
            threads: caps.hardware_threads as usize,
            median_ms: ms,
            gflops: flops / secs / 1e9,
            gb_per_sec: bytes / secs / 1e9,
            speedup_vs_m01: 4.710 / ms,
        });
    }

    println!(
        "{:<44} | {:<5} | {:>9} | {:>9} | {:>9} | {:>10}",
        "Kernel", "DType", "Median ms", "GFLOP/s", "Eff. GB/s", "vs M01 Ref"
    );
    println!("{}", "-".repeat(102));
    for r in &records {
        println!(
            "{:<44} | {:<5} | {:>9.3} | {:>9.2} | {:>9.2} | {:>9.1}x",
            r.name, r.dtype, r.median_ms, r.gflops, r.gb_per_sec, r.speedup_vs_m01
        );
    }

    // 5. Hybrid Alder Lake P-Core / E-Core Thread Scaling Sweep on Q4_0 Decode GEMV (1x2048x8192)
    let thread_counts = [1usize, 2, 4, 8, 10, 12];
    let mut scaling: Vec<(usize, f64, f64)> = Vec::new();
    println!("\n--- Hybrid P/E-Core Thread Scaling Sweep (Q4_0 GEMV 1x2048x8192) ---");
    for &tc in &thread_counts {
        if tc > caps.hardware_threads as usize {
            continue;
        }
        w_q4.gemv(&x_q8, &mut out_q, tc).unwrap();
        let mut samples = Vec::with_capacity(25);
        for _ in 0..25 {
            let t0 = Instant::now();
            w_q4.gemv(&x_q8, &mut out_q, tc).unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let ms = median(samples);
        let gb_s = ((w_q4.size_bytes() + x_q8.len() * 36 + n * 4) as f64) / (ms / 1000.0) / 1e9;
        println!("  threads={tc:<2} | median={ms:>7.3} ms | eff_bandwidth={gb_s:>6.2} GB/s");
        scaling.push((tc, ms, gb_s));
    }

    // Persist raw JSON report
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let results_dir = root.join("benchmarks").join("results");
    fs::create_dir_all(&results_dir).unwrap();
    let out_json = results_dir.join("m04_simd_quant_roofline.json");

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"milestone\": \"M04-cpu-performance-engineering\",\n");
    json.push_str(&format!(
        "  \"host_cpu\": \"{}\",\n",
        cpu_model.replace('"', "\\\"")
    ));
    json.push_str(&format!(
        "  \"cpuid\": {{ \"avx2\": {}, \"fma\": {}, \"f16c\": {}, \"avx_vnni\": {}, \"hardware_threads\": {} }},\n",
        caps.avx2(), caps.fma(), caps.f16c(), caps.avx_vnni(), caps.hardware_threads
    ));
    json.push_str("  \"benchmarks\": [\n");
    for (i, r) in records.iter().enumerate() {
        let comma = if i + 1 == records.len() { "" } else { "," };
        json.push_str(&format!(
            "    {{ \"name\": \"{}\", \"dtype\": \"{}\", \"threads\": {}, \"median_ms\": {:.4}, \"gflops\": {:.3}, \"effective_gb_per_sec\": {:.3}, \"speedup_vs_m01\": {:.2} }}{}\n",
            r.name, r.dtype, r.threads, r.median_ms, r.gflops, r.gb_per_sec, r.speedup_vs_m01, comma
        ));
    }
    json.push_str("  ],\n  \"thread_scaling_q4_gemv\": [\n");
    for (i, &(tc, ms, gbs)) in scaling.iter().enumerate() {
        let comma = if i + 1 == scaling.len() { "" } else { "," };
        json.push_str(&format!(
            "    {{ \"threads\": {}, \"median_ms\": {:.4}, \"effective_gb_per_sec\": {:.3} }}{}\n",
            tc, ms, gbs, comma
        ));
    }
    json.push_str("  ]\n}\n");
    fs::write(&out_json, json).unwrap();
    println!("\nSaved raw M04 roofline report -> {:?}\n", out_json);
}
