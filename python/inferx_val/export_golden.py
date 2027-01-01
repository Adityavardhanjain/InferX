#!/usr/bin/env python3
"""Deterministic PyTorch golden fixture exporter for Milestone 1 (`inferx-core`).

Generates `.ifxgold` binary tensors across F32, F16, and BF16 for all core Transformer
operators—plus a full end-to-end Llama-3.2 / SmolLM2 decoder block—using exact PyTorch /
HuggingFace reference mathematics with FP32 internal reductions.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import torch
import torch.nn.functional as F

MAGIC = b"IFXG"
VERSION = 1

DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}

DTYPE_TO_TAG: dict[torch.dtype, str] = {
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
}


def save_ifxgold(path: Path, tensor: torch.Tensor) -> None:
    """Serialize a contiguous 1D..4D PyTorch tensor into the 48-byte `.ifxgold` format."""
    t = tensor.detach().cpu().contiguous()
    rank = t.ndim
    if not (1 <= rank <= 4):
        raise ValueError(f"IFXG only supports ranks 1..=4, got rank {rank}")
    if t.dtype not in DTYPE_TO_CODE:
        raise ValueError(f"Unsupported dtype {t.dtype}")

    dims = list(t.shape) + [0] * (4 - rank)
    header = struct.pack(
        "<4sIII4Q",
        MAGIC,
        VERSION,
        DTYPE_TO_CODE[t.dtype],
        rank,
        dims[0],
        dims[1],
        dims[2],
        dims[3],
    )

    if t.dtype == torch.bfloat16:
        # NumPy has no native bfloat16 dtype; reinterpret raw 16-bit IEEE words.
        payload = t.view(torch.uint16).numpy().tobytes()
    else:
        payload = t.numpy().tobytes()

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + payload)


def ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Canonical RMSNorm with FP32 variance & reciprocal-sqrt accumulation."""
    x_f = x.to(torch.float32)
    w_f = weight.to(torch.float32)
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((x_f * inv_rms) * w_f).to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """HuggingFace Llama `rotate_half` split-half convention."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def ref_rope(x: torch.Tensor, start_pos: int, theta_base: float) -> torch.Tensor:
    """Canonical HuggingFace Llama split-half RoPE computed in FP32 and cast back."""
    x_f = x.to(torch.float32)
    seq_len = x_f.shape[-3]
    head_dim = x_f.shape[-1]
    inv_freq = 1.0 / (
        theta_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(start_pos, start_pos + seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [seq_len, head_dim/2]
    emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(-2)  # [seq_len, 1, head_dim]
    cos = emb.cos()
    sin = emb.sin()
    out = (x_f * cos) + (rotate_half(x_f) * sin)
    return out.to(x.dtype)


def ref_gqa_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    start_pos: int,
) -> torch.Tensor:
    """Reference Scaled Dot-Product Causal Attention with GQA (accumulated in FP32).

    Input layout: `[seq, heads, head_dim]` (matching InferX `[S, H, D]`).
    """
    q_f = q.to(torch.float32)  # [Sq, Hq, D]
    k_f = k.to(torch.float32)  # [Skv, Hkv, D]
    v_f = v.to(torch.float32)  # [Skv, Hkv, D]

    seq_q, h_q, d = q_f.shape
    seq_kv, h_kv, _ = k_f.shape
    group = h_q // h_kv

    # Expand KV heads via repeat_interleave for ground-truth PyTorch comparison.
    k_rep = k_f.repeat_interleave(group, dim=1)  # [Skv, Hq, D]
    v_rep = v_f.repeat_interleave(group, dim=1)  # [Skv, Hq, D]

    # Permute to [Hq, Sq, D] and [Hq, D, Skv]
    q_h = q_f.permute(1, 0, 2)
    k_h = k_rep.permute(1, 2, 0)
    v_h = v_rep.permute(1, 0, 2)

    scores = torch.matmul(q_h, k_h) / (d**0.5)  # [Hq, Sq, Skv]

    q_pos = torch.arange(start_pos, start_pos + seq_q).unsqueeze(1)  # [Sq, 1]
    k_pos = torch.arange(0, seq_kv).unsqueeze(0)  # [1, Skv]
    causal_mask = k_pos <= q_pos  # [Sq, Skv]
    scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out_h = torch.matmul(probs, v_h)  # [Hq, Sq, D]
    return out_h.permute(1, 0, 2).contiguous().to(q.dtype)


def export_all(out_dir: Path) -> None:
    torch.manual_seed(42)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Embedding lookup (F32 & F16)
    emb_w_base = torch.randn(128, 64)
    token_ids = [0, 7, 42, 127, 13, 42, 1]
    idx_t = torch.tensor(token_ids, dtype=torch.long)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        tag = DTYPE_TO_TAG[dt]
        w = emb_w_base.to(dt)
        y = F.embedding(idx_t, w)
        save_ifxgold(out_dir / f"emb_weight_{tag}.ifxgold", w)
        save_ifxgold(out_dir / f"emb_out_{tag}.ifxgold", y)

    # 2. RMSNorm
    rms_x_base = torch.randn(17, 128) * 1.8
    rms_w_base = torch.randn(128) * 0.5 + 1.0
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        tag = DTYPE_TO_TAG[dt]
        x = rms_x_base.to(dt)
        w = rms_w_base.to(dt)
        y = ref_rmsnorm(x, w, eps=1e-5)
        save_ifxgold(out_dir / f"rmsnorm_x_{tag}.ifxgold", x)
        save_ifxgold(out_dir / f"rmsnorm_w_{tag}.ifxgold", w)
        save_ifxgold(out_dir / f"rmsnorm_out_{tag}.ifxgold", y)

    # 3. MatMul: non-transposed [23, 64] x [64, 48] and transposed Linear [19, 128] x [96, 128]^T
    mm_a_base = torch.randn(23, 64) * 0.5
    mm_b_base = torch.randn(64, 48) * 0.5
    lin_x_base = torch.randn(19, 128) * 0.5
    lin_w_base = torch.randn(96, 128) * 0.5
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        tag = DTYPE_TO_TAG[dt]
        a, b = mm_a_base.to(dt), mm_b_base.to(dt)
        out_nn = torch.matmul(a.float(), b.float()).to(dt)
        save_ifxgold(out_dir / f"matmul_nn_a_{tag}.ifxgold", a)
        save_ifxgold(out_dir / f"matmul_nn_b_{tag}.ifxgold", b)
        save_ifxgold(out_dir / f"matmul_nn_out_{tag}.ifxgold", out_nn)

        lx, lw = lin_x_base.to(dt), lin_w_base.to(dt)
        out_nt = F.linear(lx.float(), lw.float()).to(dt)
        save_ifxgold(out_dir / f"matmul_nt_a_{tag}.ifxgold", lx)
        save_ifxgold(out_dir / f"matmul_nt_b_{tag}.ifxgold", lw)
        save_ifxgold(out_dir / f"matmul_nt_out_{tag}.ifxgold", out_nt)

    # 3b. Batched 3D x 2D Linear projection [3, 11, 64] x [48, 64]^T
    b3_x = (torch.randn(3, 11, 64) * 0.5).to(torch.float32)
    b3_w = (torch.randn(48, 64) * 0.5).to(torch.float32)
    b3_out = F.linear(b3_x, b3_w)
    save_ifxgold(out_dir / "matmul_3d2d_a_f32.ifxgold", b3_x)
    save_ifxgold(out_dir / "matmul_3d2d_b_f32.ifxgold", b3_w)
    save_ifxgold(out_dir / "matmul_3d2d_out_f32.ifxgold", b3_out)

    # 4. RoPE (Prefill start_pos=0 theta=500000.0 & Decode offset start_pos=137 theta=10000.0)
    rope_pre_base = torch.randn(16, 8, 64)
    rope_dec_base = torch.randn(1, 8, 64)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        tag = DTYPE_TO_TAG[dt]
        xp = rope_pre_base.to(dt)
        yp = ref_rope(xp, start_pos=0, theta_base=500000.0)
        save_ifxgold(out_dir / f"rope_pre_in_{tag}.ifxgold", xp)
        save_ifxgold(out_dir / f"rope_pre_out_{tag}.ifxgold", yp)

        xd = rope_dec_base.to(dt)
        yd = ref_rope(xd, start_pos=137, theta_base=10000.0)
        save_ifxgold(out_dir / f"rope_dec_in_{tag}.ifxgold", xd)
        save_ifxgold(out_dir / f"rope_dec_out_{tag}.ifxgold", yd)

    # 5. Softmax & SwiGLU (silu_mul)
    sm_x_base = torch.randn(9, 127) * 3.5
    gate_base = torch.randn(15, 192) * 1.5
    up_base = torch.randn(15, 192) * 1.5
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        tag = DTYPE_TO_TAG[dt]
        sx = sm_x_base.to(dt)
        sy = torch.softmax(sx.float(), dim=-1).to(dt)
        save_ifxgold(out_dir / f"softmax_in_{tag}.ifxgold", sx)
        save_ifxgold(out_dir / f"softmax_out_{tag}.ifxgold", sy)

        g, u = gate_base.to(dt), up_base.to(dt)
        sw = (F.silu(g.float()) * u.float()).to(dt)
        save_ifxgold(out_dir / f"swiglu_gate_{tag}.ifxgold", g)
        save_ifxgold(out_dir / f"swiglu_up_{tag}.ifxgold", u)
        save_ifxgold(out_dir / f"swiglu_out_{tag}.ifxgold", sw)

    # 6. Causal Attention: MHA prefill (8:8), GQA prefill (16:4), and GQA decode (32:4, S_kv=129)
    attn_cases = [
        ("mha_prefill", 32, 32, 8, 8, 64, 0),
        ("gqa_prefill", 64, 64, 16, 4, 64, 0),
        ("gqa_decode", 1, 129, 32, 4, 64, 128),
    ]
    for name, sq, skv, hq, hkv, d, sp in attn_cases:
        q_base = torch.randn(sq, hq, d) * 0.5
        k_base = torch.randn(skv, hkv, d) * 0.5
        v_base = torch.randn(skv, hkv, d) * 0.5
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            tag = DTYPE_TO_TAG[dt]
            q, k, v = q_base.to(dt), k_base.to(dt), v_base.to(dt)
            y = ref_gqa_causal_attention(q, k, v, start_pos=sp)
            save_ifxgold(out_dir / f"attn_{name}_q_{tag}.ifxgold", q)
            save_ifxgold(out_dir / f"attn_{name}_k_{tag}.ifxgold", k)
            save_ifxgold(out_dir / f"attn_{name}_v_{tag}.ifxgold", v)
            save_ifxgold(out_dir / f"attn_{name}_out_{tag}.ifxgold", y)

    # 7. End-to-End Llama-3.2 Micro-Block Composition Parity (S=12, D=128, Hq=8, Hkv=2, Hd=16, Inter=384)
    s_len, d_model, h_q, h_kv, h_dim, d_ff = 12, 128, 8, 2, 16, 384
    blk_x = torch.randn(s_len, d_model) * 0.4
    blk_rms1 = torch.ones(d_model) + torch.randn(d_model) * 0.1
    blk_wq = torch.randn(h_q * h_dim, d_model) * 0.08
    blk_wk = torch.randn(h_kv * h_dim, d_model) * 0.08
    blk_wv = torch.randn(h_kv * h_dim, d_model) * 0.08
    blk_wo = torch.randn(d_model, h_q * h_dim) * 0.08
    blk_rms2 = torch.ones(d_model) + torch.randn(d_model) * 0.1
    blk_wgate = torch.randn(d_ff, d_model) * 0.08
    blk_wup = torch.randn(d_ff, d_model) * 0.08
    blk_wdown = torch.randn(d_model, d_ff) * 0.08

    # Forward through canonical pre-norm Llama-3.2 decoder block:
    h = ref_rmsnorm(blk_x, blk_rms1, eps=1e-5)
    q = F.linear(h, blk_wq).view(s_len, h_q, h_dim)
    k = F.linear(h, blk_wk).view(s_len, h_kv, h_dim)
    v = F.linear(h, blk_wv).view(s_len, h_kv, h_dim)
    q = ref_rope(q, start_pos=0, theta_base=500000.0)
    k = ref_rope(k, start_pos=0, theta_base=500000.0)
    attn_out = ref_gqa_causal_attention(q, k, v, start_pos=0).view(s_len, d_model)
    res1 = blk_x + F.linear(attn_out, blk_wo)
    h2 = ref_rmsnorm(res1, blk_rms2, eps=1e-5)
    ffn = F.linear(F.silu(F.linear(h2, blk_wgate)) * F.linear(h2, blk_wup), blk_wdown)
    blk_out = res1 + ffn

    for name, tensor in [
        ("block_x", blk_x),
        ("block_rms1", blk_rms1),
        ("block_wq", blk_wq),
        ("block_wk", blk_wk),
        ("block_wv", blk_wv),
        ("block_wo", blk_wo),
        ("block_rms2", blk_rms2),
        ("block_wgate", blk_wgate),
        ("block_wup", blk_wup),
        ("block_wdown", blk_wdown),
        ("block_out", blk_out),
    ]:
        save_ifxgold(out_dir / f"{name}_f32.ifxgold", tensor)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Milestone 1 PyTorch golden fixtures")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("fixtures/m01_golden"),
        help="Destination directory for .ifxgold fixture files",
    )
    args = parser.parse_args()
    export_all(args.out_dir)
    count = len(list(args.out_dir.glob("*.ifxgold")))
    print(f"[inferx-val] Exported {count} deterministic PyTorch golden fixtures to {args.out_dir}")


if __name__ == "__main__":
    main()
