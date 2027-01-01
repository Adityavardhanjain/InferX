//! Milestone 4 — AC-2 & AC-3: SIMD (`AVX2`/`FMA`/`F16C`) & Quantization (`Q8_0`/`Q4_0` `AVX-VNNI`) Parity Gate.

use std::path::{Path, PathBuf};

use inferx_core::fixture::load_golden_tensor;
use inferx_core::{ComputeBackend, CpuRefBackend, DType, Shape, TensorBuf};
use inferx_kernels::{
    detect_cpu_caps, quantize_vector_q8, CpuSimdBackend, QuantizedMatrixQ4, QuantizedMatrixQ8,
};
use inferx_model::{LlamaModel, SamplerConfig};
use inferx_runtime::InferenceEngine;
use inferx_tokenizer::ByteLevelBpeTokenizer;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn cosine_and_max_err(a: &[f32], b: &[f32]) -> (f32, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_err = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite());
        max_err = max_err.max((x - y).abs());
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    (max_err, cos)
}

#[test]
fn test_simd_backend_matches_pytorch_golden_and_mini_llama_e2e() {
    let caps = detect_cpu_caps();
    println!(
        "\n=== InferX Milestone 4 — CpuSimdBackend Parity Gate ===\n  \
         CPUID: avx2={}, fma={}, f16c={}, avx_vnni={}, hw_threads={}",
        caps.avx2(),
        caps.fma(),
        caps.f16c(),
        caps.avx_vnni(),
        caps.hardware_threads
    );

    let simd = CpuSimdBackend::new();
    let ref_b = CpuRefBackend::new();
    let gdir = workspace_root().join("fixtures").join("m01_golden");

    // 1. MatMul NN & NT (F32 & F16)
    for (dt, tag, tol) in [(DType::F32, "f32", 1e-5_f32), (DType::F16, "f16", 5e-3_f32)] {
        let a = load_golden_tensor(gdir.join(format!("matmul_nn_a_{tag}.ifxgold"))).unwrap();
        let b = load_golden_tensor(gdir.join(format!("matmul_nn_b_{tag}.ifxgold"))).unwrap();
        let exp = load_golden_tensor(gdir.join(format!("matmul_nn_out_{tag}.ifxgold"))).unwrap();
        let mut out = TensorBuf::zeros(exp.shape(), dt).unwrap();
        simd.matmul(&a.view(), &b.view(), false, &mut out.view_mut())
            .unwrap();
        let (err, cos) = cosine_and_max_err(&out.to_f32_vec(), &exp.to_f32_vec());
        assert!(
            err <= tol && cos >= 0.999_99,
            "matmul_nn {tag}: err={err}, cos={cos}"
        );

        let lx = load_golden_tensor(gdir.join(format!("matmul_nt_a_{tag}.ifxgold"))).unwrap();
        let lw = load_golden_tensor(gdir.join(format!("matmul_nt_b_{tag}.ifxgold"))).unwrap();
        let lexp = load_golden_tensor(gdir.join(format!("matmul_nt_out_{tag}.ifxgold"))).unwrap();
        let mut lout = TensorBuf::zeros(lexp.shape(), dt).unwrap();
        simd.matmul(&lx.view(), &lw.view(), true, &mut lout.view_mut())
            .unwrap();
        let (lerr, lcos) = cosine_and_max_err(&lout.to_f32_vec(), &lexp.to_f32_vec());
        assert!(
            lerr <= tol && lcos >= 0.999_99,
            "matmul_nt {tag}: err={lerr}, cos={lcos}"
        );
    }

    // 2. RMSNorm, SwiGLU, and Causal Attention (F32)
    {
        let x = load_golden_tensor(gdir.join("rmsnorm_x_f32.ifxgold")).unwrap();
        let w = load_golden_tensor(gdir.join("rmsnorm_w_f32.ifxgold")).unwrap();
        let exp = load_golden_tensor(gdir.join("rmsnorm_out_f32.ifxgold")).unwrap();
        let mut out = TensorBuf::zeros(exp.shape(), DType::F32).unwrap();
        simd.rmsnorm(&x.view(), &w.view(), 1e-5, &mut out.view_mut())
            .unwrap();
        let (err, cos) = cosine_and_max_err(&out.to_f32_vec(), &exp.to_f32_vec());
        assert!(
            err <= 1e-5 && cos >= 0.999_999,
            "rmsnorm: err={err}, cos={cos}"
        );
    }
    {
        let g = load_golden_tensor(gdir.join("swiglu_gate_f32.ifxgold")).unwrap();
        let u = load_golden_tensor(gdir.join("swiglu_up_f32.ifxgold")).unwrap();
        let exp = load_golden_tensor(gdir.join("swiglu_out_f32.ifxgold")).unwrap();
        let mut out = TensorBuf::zeros(exp.shape(), DType::F32).unwrap();
        simd.silu_mul(&g.view(), &u.view(), &mut out.view_mut())
            .unwrap();
        let (err, cos) = cosine_and_max_err(&out.to_f32_vec(), &exp.to_f32_vec());
        assert!(
            err <= 1e-5 && cos >= 0.999_999,
            "swiglu: err={err}, cos={cos}"
        );
    }
    for (name, sp) in [
        ("mha_prefill", 0usize),
        ("gqa_prefill", 0usize),
        ("gqa_decode", 128usize),
    ] {
        let q = load_golden_tensor(gdir.join(format!("attn_{name}_q_f32.ifxgold"))).unwrap();
        let k = load_golden_tensor(gdir.join(format!("attn_{name}_k_f32.ifxgold"))).unwrap();
        let v = load_golden_tensor(gdir.join(format!("attn_{name}_v_f32.ifxgold"))).unwrap();
        let exp = load_golden_tensor(gdir.join(format!("attn_{name}_out_f32.ifxgold"))).unwrap();
        let mut out = TensorBuf::zeros(exp.shape(), DType::F32).unwrap();
        simd.causal_attention(&q.view(), &k.view(), &v.view(), sp, &mut out.view_mut())
            .unwrap();
        let (err, cos) = cosine_and_max_err(&out.to_f32_vec(), &exp.to_f32_vec());
        assert!(
            err <= 1e-5 && cos >= 0.999_999,
            "attn {name}: err={err}, cos={cos}"
        );
    }

    // 3. End-to-end mini-Llama KV-cached generation parity: CpuSimdBackend vs CpuRefBackend
    let mdir = workspace_root().join("fixtures").join("m02_mini_llama");
    for variant in ["tied_f32", "untied_f16"] {
        let vdir = mdir.join(variant);
        let model = LlamaModel::load(&vdir).unwrap();
        let tok = ByteLevelBpeTokenizer::from_file(vdir.join("tokenizer.json")).unwrap();
        let mut prompt = vec![model.config().bos_token_id.unwrap()];
        prompt.extend(tok.encode("hello world! InferX"));

        let mut eng_ref = InferenceEngine::new(&model, prompt.len() + 16, prompt.len()).unwrap();
        let mut eng_simd = InferenceEngine::new(&model, prompt.len() + 16, prompt.len()).unwrap();

        let (toks_ref, _) = eng_ref
            .generate(
                &model,
                &ref_b,
                &prompt,
                16,
                SamplerConfig::default(),
                |_| {},
            )
            .unwrap();
        let (toks_simd, _) = eng_simd
            .generate(&model, &simd, &prompt, 16, SamplerConfig::default(), |_| {})
            .unwrap();

        assert_eq!(
            toks_simd, toks_ref,
            "CpuSimdBackend diverged from CpuRefBackend on {variant}"
        );
        println!("  [SIMD-E2E]  {variant:<12} | 16/16 KV-cached greedy tokens IDENTICAL");
    }
}

#[test]
fn test_quantized_q8_0_and_q4_0_vnni_accuracy() {
    let (n, k) = (256usize, 1024usize);
    let x: Vec<f32> = (0..k)
        .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.01)
        .collect();
    let w: Vec<f32> = (0..n * k)
        .map(|i| (((i * 73 + 19) % 257) as f32 - 128.0) * 0.008)
        .collect();

    // F32 ground truth GEMV
    let a_t = TensorBuf::from_f32_slice(Shape::new(&[1, k]).unwrap(), DType::F32, &x).unwrap();
    let b_t = TensorBuf::from_f32_slice(Shape::new(&[n, k]).unwrap(), DType::F32, &w).unwrap();
    let mut ref_out = TensorBuf::zeros(Shape::new(&[1, n]).unwrap(), DType::F32).unwrap();
    CpuRefBackend::new()
        .matmul(&a_t.view(), &b_t.view(), true, &mut ref_out.view_mut())
        .unwrap();
    let expected = ref_out.to_f32_vec();

    let x_q8 = quantize_vector_q8(&x).unwrap();
    let w_q8 = QuantizedMatrixQ8::from_f32(n, k, &w).unwrap();
    let w_q4 = QuantizedMatrixQ4::from_f32(n, k, &w).unwrap();

    let mut out_q8 = vec![0.0_f32; n];
    let mut out_q4 = vec![0.0_f32; n];
    w_q8.gemv(&x_q8, &mut out_q8, 0).unwrap();
    w_q4.gemv(&x_q8, &mut out_q4, 0).unwrap();

    let (err_q8, cos_q8) = cosine_and_max_err(&out_q8, &expected);
    let (err_q4, cos_q4) = cosine_and_max_err(&out_q4, &expected);

    println!(
        "  [QUANT-Q8]  compression={:.2}x | max_err={err_q8:.4e} | cos={cos_q8:.7}",
        (n * k * 4) as f64 / w_q8.size_bytes() as f64
    );
    println!(
        "  [QUANT-Q4]  compression={:.2}x | max_err={err_q4:.4e} | cos={cos_q4:.7}",
        (n * k * 4) as f64 / w_q4.size_bytes() as f64
    );

    assert!(cos_q8 >= 0.9999, "Q8_0 cosine similarity too low: {cos_q8}");
    assert!(cos_q4 >= 0.99, "Q4_0 cosine similarity too low: {cos_q4}");
}
