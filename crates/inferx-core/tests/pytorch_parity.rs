//! Automated PyTorch Golden Parity Gate (Milestone 1 — AC-3 & AC-4).
//!
//! Verifies that `CpuRefBackend` matches deterministic PyTorch reference tensors across
//! `F32`, `F16`, and `BF16` for every individual operator AND an end-to-end pre-norm
//! Llama-3.2 / SmolLM2 Transformer decoder block.

use std::path::{Path, PathBuf};

use inferx_core::fixture::load_golden_tensor;
use inferx_core::{
    BumpArena, ComputeBackend, CpuRefBackend, DType, Shape, TensorBuf, TensorViewMut,
};

#[derive(Debug, Clone, Copy)]
struct ParityMetrics {
    max_abs_err: f32,
    mean_abs_err: f32,
    cosine_sim: f64,
}

fn compute_metrics(actual: &[f32], expected: &[f32]) -> ParityMetrics {
    assert_eq!(actual.len(), expected.len(), "element count mismatch");
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;

    for (&a, &b) in actual.iter().zip(expected.iter()) {
        assert!(a.is_finite(), "non-finite actual output: {a}");
        assert!(b.is_finite(), "non-finite expected output: {b}");
        let diff = (a - b).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        sum_abs += diff as f64;
        dot += (a as f64) * (b as f64);
        norm_a += (a as f64) * (a as f64);
        norm_b += (b as f64) * (b as f64);
    }

    let denom = (norm_a.sqrt() * norm_b.sqrt()).max(1e-30);
    ParityMetrics {
        max_abs_err: max_abs,
        mean_abs_err: (sum_abs / (actual.len() as f64)) as f32,
        cosine_sim: dot / denom,
    }
}

fn assert_parity(case_name: &str, dtype: DType, actual: &TensorBuf, expected: &TensorBuf) {
    assert_eq!(
        actual.shape(),
        expected.shape(),
        "{case_name}: shape mismatch"
    );
    assert_eq!(
        actual.dtype(),
        expected.dtype(),
        "{case_name}: dtype mismatch"
    );

    let m = compute_metrics(&actual.to_f32_vec(), &expected.to_f32_vec());
    let (tol_abs, min_cos) = match dtype {
        DType::F32 => (1.0e-5_f32, 0.999_999_9_f64),
        DType::F16 | DType::BF16 => (5.0e-3_f32, 0.999_99_f64),
    };

    println!(
        "  [PASS-CHECK] {:<32} ({:<4}) | max_err={:.3e} (<= {:.1e}) | mean_err={:.3e} | cos={:.7}",
        case_name,
        dtype.as_str(),
        m.max_abs_err,
        tol_abs,
        m.mean_abs_err,
        m.cosine_sim
    );

    assert!(
        m.max_abs_err <= tol_abs,
        "{case_name} ({dtype}) exceeded max_abs_err tolerance: {:.6e} > {:.6e}",
        m.max_abs_err,
        tol_abs
    );
    assert!(
        m.cosine_sim >= min_cos,
        "{case_name} ({dtype}) fell below cosine similarity threshold: {:.7} < {:.7}",
        m.cosine_sim,
        min_cos
    );
}

fn fixtures_dir() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("fixtures")
        .join("m01_golden")
}

#[test]
fn test_all_operators_against_pytorch_golden() {
    let dir = fixtures_dir();
    assert!(
        dir.exists(),
        "Golden fixtures directory {:?} missing! Run `make golden` first.",
        dir
    );

    let backend = CpuRefBackend::new();
    let dtypes = [
        (DType::F32, "f32"),
        (DType::F16, "f16"),
        (DType::BF16, "bf16"),
    ];

    println!("\n=== InferX Milestone 1 — PyTorch Golden Numerical Parity Report ===");

    // 1. Embedding Lookup
    let token_ids = [0_u32, 7, 42, 127, 13, 42, 1];
    for (dt, tag) in dtypes {
        let w = load_golden_tensor(dir.join(format!("emb_weight_{tag}.ifxgold"))).unwrap();
        let exp = load_golden_tensor(dir.join(format!("emb_out_{tag}.ifxgold"))).unwrap();
        let mut out = TensorBuf::zeros(exp.shape(), dt).unwrap();
        backend
            .embedding_lookup(&w.view(), &token_ids, &mut out.view_mut())
            .unwrap();
        assert_parity("embedding_lookup", dt, &out, &exp);
    }

    // 2. RMSNorm
    for (dt, tag) in dtypes {
        let x = load_golden_tensor(dir.join(format!("rmsnorm_x_{tag}.ifxgold"))).unwrap();
        let w = load_golden_tensor(dir.join(format!("rmsnorm_w_{tag}.ifxgold"))).unwrap();
        let exp = load_golden_tensor(dir.join(format!("rmsnorm_out_{tag}.ifxgold"))).unwrap();
        let mut out = TensorBuf::zeros(exp.shape(), dt).unwrap();
        backend
            .rmsnorm(&x.view(), &w.view(), 1e-5, &mut out.view_mut())
            .unwrap();
        assert_parity("rmsnorm", dt, &out, &exp);
    }

    // 3. MatMul (NN and Transposed Linear NT) + Batched 3Dx2D
    for (dt, tag) in dtypes {
        let a = load_golden_tensor(dir.join(format!("matmul_nn_a_{tag}.ifxgold"))).unwrap();
        let b = load_golden_tensor(dir.join(format!("matmul_nn_b_{tag}.ifxgold"))).unwrap();
        let exp = load_golden_tensor(dir.join(format!("matmul_nn_out_{tag}.ifxgold"))).unwrap();
        let mut out = TensorBuf::zeros(exp.shape(), dt).unwrap();
        backend
            .matmul(&a.view(), &b.view(), false, &mut out.view_mut())
            .unwrap();
        assert_parity("matmul (C = A * B)", dt, &out, &exp);

        let lx = load_golden_tensor(dir.join(format!("matmul_nt_a_{tag}.ifxgold"))).unwrap();
        let lw = load_golden_tensor(dir.join(format!("matmul_nt_b_{tag}.ifxgold"))).unwrap();
        let lexp = load_golden_tensor(dir.join(format!("matmul_nt_out_{tag}.ifxgold"))).unwrap();
        let mut lout = TensorBuf::zeros(lexp.shape(), dt).unwrap();
        backend
            .matmul(&lx.view(), &lw.view(), true, &mut lout.view_mut())
            .unwrap();
        assert_parity("matmul_linear (C = A * B^T)", dt, &lout, &lexp);
    }

    {
        let a3 = load_golden_tensor(dir.join("matmul_3d2d_a_f32.ifxgold")).unwrap();
        let b2 = load_golden_tensor(dir.join("matmul_3d2d_b_f32.ifxgold")).unwrap();
        let exp3 = load_golden_tensor(dir.join("matmul_3d2d_out_f32.ifxgold")).unwrap();
        let mut out3 = TensorBuf::zeros(exp3.shape(), DType::F32).unwrap();
        backend
            .matmul(&a3.view(), &b2.view(), true, &mut out3.view_mut())
            .unwrap();
        assert_parity("matmul_3d2d_batched", DType::F32, &out3, &exp3);
    }

    // 4. RoPE (Prefill & Decode with offset)
    for (dt, tag) in dtypes {
        let mut xp = load_golden_tensor(dir.join(format!("rope_pre_in_{tag}.ifxgold"))).unwrap();
        let exp_p = load_golden_tensor(dir.join(format!("rope_pre_out_{tag}.ifxgold"))).unwrap();
        backend
            .rope_inplace(&mut xp.view_mut(), 0, 500_000.0)
            .unwrap();
        assert_parity("rope_prefill (pos=0)", dt, &xp, &exp_p);

        let mut xd = load_golden_tensor(dir.join(format!("rope_dec_in_{tag}.ifxgold"))).unwrap();
        let exp_d = load_golden_tensor(dir.join(format!("rope_dec_out_{tag}.ifxgold"))).unwrap();
        backend
            .rope_inplace(&mut xd.view_mut(), 137, 10_000.0)
            .unwrap();
        assert_parity("rope_decode (pos=137)", dt, &xd, &exp_d);
    }

    // 5. Softmax, Online Softmax & SwiGLU
    for (dt, tag) in dtypes {
        let sx = load_golden_tensor(dir.join(format!("softmax_in_{tag}.ifxgold"))).unwrap();
        let sexp = load_golden_tensor(dir.join(format!("softmax_out_{tag}.ifxgold"))).unwrap();
        let mut sout = TensorBuf::zeros(sexp.shape(), dt).unwrap();
        backend.softmax(&sx.view(), &mut sout.view_mut()).unwrap();
        assert_parity("softmax_3pass", dt, &sout, &sexp);

        let mut oout = TensorBuf::zeros(sexp.shape(), dt).unwrap();
        backend
            .online_softmax(&sx.view(), &mut oout.view_mut())
            .unwrap();
        assert_parity("online_softmax_2pass", dt, &oout, &sexp);

        let g = load_golden_tensor(dir.join(format!("swiglu_gate_{tag}.ifxgold"))).unwrap();
        let u = load_golden_tensor(dir.join(format!("swiglu_up_{tag}.ifxgold"))).unwrap();
        let sw_exp = load_golden_tensor(dir.join(format!("swiglu_out_{tag}.ifxgold"))).unwrap();
        let mut sw_out = TensorBuf::zeros(sw_exp.shape(), dt).unwrap();
        backend
            .silu_mul(&g.view(), &u.view(), &mut sw_out.view_mut())
            .unwrap();
        assert_parity("swiglu (silu_mul)", dt, &sw_out, &sw_exp);
    }

    // 6. Causal Attention (MHA 1:1, GQA 4:1 Prefill, GQA 8:1 Decode with KV history)
    for (name, sp) in [
        ("mha_prefill", 0usize),
        ("gqa_prefill", 0usize),
        ("gqa_decode", 128usize),
    ] {
        for (dt, tag) in dtypes {
            let q = load_golden_tensor(dir.join(format!("attn_{name}_q_{tag}.ifxgold"))).unwrap();
            let k = load_golden_tensor(dir.join(format!("attn_{name}_k_{tag}.ifxgold"))).unwrap();
            let v = load_golden_tensor(dir.join(format!("attn_{name}_v_{tag}.ifxgold"))).unwrap();
            let exp =
                load_golden_tensor(dir.join(format!("attn_{name}_out_{tag}.ifxgold"))).unwrap();
            let mut out = TensorBuf::zeros(exp.shape(), dt).unwrap();
            backend
                .causal_attention(&q.view(), &k.view(), &v.view(), sp, &mut out.view_mut())
                .unwrap();
            assert_parity(&format!("causal_attn::{name}"), dt, &out, &exp);
        }
    }

    // 7. End-to-End Llama-3.2 Micro-Block Forward Pass Using BumpArena!
    {
        let blk_x = load_golden_tensor(dir.join("block_x_f32.ifxgold")).unwrap();
        let blk_rms1 = load_golden_tensor(dir.join("block_rms1_f32.ifxgold")).unwrap();
        let blk_wq = load_golden_tensor(dir.join("block_wq_f32.ifxgold")).unwrap();
        let blk_wk = load_golden_tensor(dir.join("block_wk_f32.ifxgold")).unwrap();
        let blk_wv = load_golden_tensor(dir.join("block_wv_f32.ifxgold")).unwrap();
        let blk_wo = load_golden_tensor(dir.join("block_wo_f32.ifxgold")).unwrap();
        let blk_rms2 = load_golden_tensor(dir.join("block_rms2_f32.ifxgold")).unwrap();
        let blk_wgate = load_golden_tensor(dir.join("block_wgate_f32.ifxgold")).unwrap();
        let blk_wup = load_golden_tensor(dir.join("block_wup_f32.ifxgold")).unwrap();
        let blk_wdown = load_golden_tensor(dir.join("block_wdown_f32.ifxgold")).unwrap();
        let blk_exp = load_golden_tensor(dir.join("block_out_f32.ifxgold")).unwrap();

        let (s_len, d_model, h_q, h_kv, h_dim, d_ff) = (12, 128, 8, 2, 16, 384);
        let mut arena = BumpArena::with_capacity(256 * 1024).unwrap();

        let residual = {
            let s_hd = Shape::new(&[s_len, d_model]).unwrap();
            let s_q2d = Shape::new(&[s_len, h_q * h_dim]).unwrap();
            let s_kv2d = Shape::new(&[s_len, h_kv * h_dim]).unwrap();
            let s_q3d = Shape::new(&[s_len, h_q, h_dim]).unwrap();
            let s_kv3d = Shape::new(&[s_len, h_kv, h_dim]).unwrap();
            let s_ff = Shape::new(&[s_len, d_ff]).unwrap();

            let mut h1 = TensorViewMut::from_arena(&arena, s_hd, DType::F32).unwrap();
            backend
                .rmsnorm(&blk_x.view(), &blk_rms1.view(), 1e-5, &mut h1)
                .unwrap();

            let mut q2 = TensorViewMut::from_arena(&arena, s_q2d, DType::F32).unwrap();
            let mut k2 = TensorViewMut::from_arena(&arena, s_kv2d, DType::F32).unwrap();
            let mut v2 = TensorViewMut::from_arena(&arena, s_kv2d, DType::F32).unwrap();
            backend
                .matmul(&h1.as_view(), &blk_wq.view(), true, &mut q2)
                .unwrap();
            backend
                .matmul(&h1.as_view(), &blk_wk.view(), true, &mut k2)
                .unwrap();
            backend
                .matmul(&h1.as_view(), &blk_wv.view(), true, &mut v2)
                .unwrap();

            let mut q3 = q2.reshape(s_q3d).unwrap();
            let mut k3 = k2.reshape(s_kv3d).unwrap();
            let v3 = v2.reshape(s_kv3d).unwrap();
            backend.rope_inplace(&mut q3, 0, 500_000.0).unwrap();
            backend.rope_inplace(&mut k3, 0, 500_000.0).unwrap();

            let mut attn3 = TensorViewMut::from_arena(&arena, s_q3d, DType::F32).unwrap();
            backend
                .causal_attention(&q3.as_view(), &k3.as_view(), &v3.as_view(), 0, &mut attn3)
                .unwrap();
            let attn2 = attn3.reshape(s_q2d).unwrap();

            let mut o_proj = TensorViewMut::from_arena(&arena, s_hd, DType::F32).unwrap();
            backend
                .matmul(&attn2.as_view(), &blk_wo.view(), true, &mut o_proj)
                .unwrap();

            let mut res = blk_x.clone();
            backend
                .add_inplace(&mut res.view_mut(), &o_proj.as_view())
                .unwrap();

            let mut h2 = TensorViewMut::from_arena(&arena, s_hd, DType::F32).unwrap();
            backend
                .rmsnorm(&res.view(), &blk_rms2.view(), 1e-5, &mut h2)
                .unwrap();

            let mut gate = TensorViewMut::from_arena(&arena, s_ff, DType::F32).unwrap();
            let mut up = TensorViewMut::from_arena(&arena, s_ff, DType::F32).unwrap();
            let mut act = TensorViewMut::from_arena(&arena, s_ff, DType::F32).unwrap();
            let mut down = TensorViewMut::from_arena(&arena, s_hd, DType::F32).unwrap();

            backend
                .matmul(&h2.as_view(), &blk_wgate.view(), true, &mut gate)
                .unwrap();
            backend
                .matmul(&h2.as_view(), &blk_wup.view(), true, &mut up)
                .unwrap();
            backend
                .silu_mul(&gate.as_view(), &up.as_view(), &mut act)
                .unwrap();
            backend
                .matmul(&act.as_view(), &blk_wdown.view(), true, &mut down)
                .unwrap();
            backend
                .add_inplace(&mut res.view_mut(), &down.as_view())
                .unwrap();
            res
        };

        let peak_bytes = arena.peak_used_bytes();
        let alloc_cnt = arena.active_allocations();
        // Verify compile-time-safe O(1) reset once ephemeral activation views drop:
        arena.reset();
        assert_eq!(arena.used_bytes(), 0);

        assert_parity("llama3_decoder_block_e2e", DType::F32, &residual, &blk_exp);
        println!(
            "  [ARENA-TELEMETRY] Peak BumpArena activation footprint: {} bytes ({} allocations)\n",
            peak_bytes, alloc_cnt
        );
    }
}
