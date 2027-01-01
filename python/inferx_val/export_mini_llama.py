#!/usr/bin/env python3
"""Deterministic mini-Llama Safetensors checkpoint + PyTorch golden reference exporter.

Exports two self-contained 2-layer Llama-3.2 checkpoints (no external downloads required):
  1. `tied_f32/`   — F32 weights with `tie_word_embeddings: true` (like SmolLM2-135M / Llama-3.2-1B)
  2. `untied_f16/` — F16 weights with explicit `lm_head.weight`

Each directory contains:
  - `config.json`
  - `model.safetensors` (written directly in canonical Safetensors binary format)
  - `tokenizer.json` (Byte-Level BPE covering all 256 bytes + word merges + BOS/EOS)
  - `golden_logits.ifxgold` (PyTorch last-token logits after prompt prefill)
  - `golden_reference.json` (prompt text, encoded token IDs, and 8 greedily generated tokens)
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import torch
import torch.nn.functional as F

from inferx_val.export_golden import (
    ref_gqa_causal_attention,
    ref_rmsnorm,
    ref_rope,
    save_ifxgold,
)

ST_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
}


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_mini_tokenizer_json(vocab_size: int) -> dict:
    """Build a valid Byte-Level BPE `tokenizer.json` with exact `vocab_size` tokens."""
    b2u = bytes_to_unicode()
    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}
    next_id = 256

    merges: list[str] = []
    # Register deterministic word merges used in our test prompt ("hello world! InferX")
    merge_chain = [
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        (b2u[32], "w"),
        (b2u[32] + "w", "o"),
        (b2u[32] + "wo", "r"),
        (b2u[32] + "wor", "l"),
        (b2u[32] + "worl", "d"),
        (b2u[32], "I"),
        (b2u[32] + "I", "n"),
        (b2u[32] + "In", "f"),
        (b2u[32] + "Inf", "e"),
        (b2u[32] + "Infe", "r"),
        (b2u[32] + "Infer", "X"),
    ]
    for a, b in merge_chain:
        merges.append(f"{a} {b}")
        vocab[a + b] = next_id
        next_id += 1

    bos_id = next_id
    eos_id = next_id + 1
    vocab["<|begin_of_text|>"] = bos_id
    vocab["<|end_of_text|>"] = eos_id
    next_id += 2

    while next_id < vocab_size:
        vocab[f"<|pad_{next_id}|>"] = next_id
        next_id += 1

    return {
        "version": "1.0",
        "added_tokens": [
            {"id": bos_id, "content": "<|begin_of_text|>", "special": True},
            {"id": eos_id, "content": "<|end_of_text|>", "special": True},
        ],
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
        "_bos_id": bos_id,
        "_eos_id": eos_id,
    }


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Write a canonical `.safetensors` file (zero external `safetensors` dependency)."""
    header_meta: dict[str, dict] = {}
    payload_parts: list[bytes] = []
    offset = 0

    for name, tensor in tensors.items():
        t = tensor.detach().cpu().contiguous()
        raw = (
            t.view(torch.uint16).numpy().tobytes()
            if t.dtype == torch.bfloat16
            else t.numpy().tobytes()
        )
        end = offset + len(raw)
        header_meta[name] = {
            "dtype": ST_DTYPE_NAMES[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, end],
        }
        payload_parts.append(raw)
        offset = end

    header_bytes = json.dumps(header_meta, separators=(",", ":")).encode("utf-8")
    # Pad JSON header with trailing spaces so (8 + header_len) is 8-byte aligned (HF convention)
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for part in payload_parts:
            f.write(part)


def pytorch_llama_forward_last_logits(
    weights: dict[str, torch.Tensor],
    cfg: dict,
    token_ids: list[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Exact PyTorch forward pass returning `[vocab_size]` logits for the last token."""
    idx = torch.tensor(token_ids, dtype=torch.long)
    hidden = F.embedding(idx, weights["model.embed_tokens.weight"])  # [S, D]
    s_len = len(token_ids)
    h_q = cfg["num_attention_heads"]
    h_kv = cfg["num_key_value_heads"]
    h_dim = cfg["hidden_size"] // h_q
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]

    for l in range(cfg["num_hidden_layers"]):
        h_norm = ref_rmsnorm(hidden, weights[f"model.layers.{l}.input_layernorm.weight"], eps)
        q = F.linear(h_norm.float(), weights[f"model.layers.{l}.self_attn.q_proj.weight"].float()).to(dtype)
        k = F.linear(h_norm.float(), weights[f"model.layers.{l}.self_attn.k_proj.weight"].float()).to(dtype)
        v = F.linear(h_norm.float(), weights[f"model.layers.{l}.self_attn.v_proj.weight"].float()).to(dtype)

        q = ref_rope(q.view(s_len, h_q, h_dim), start_pos=0, theta_base=theta)
        k = ref_rope(k.view(s_len, h_kv, h_dim), start_pos=0, theta_base=theta)
        v = v.view(s_len, h_kv, h_dim)

        attn = ref_gqa_causal_attention(q, k, v, start_pos=0).view(s_len, cfg["hidden_size"])
        o_proj = F.linear(attn.float(), weights[f"model.layers.{l}.self_attn.o_proj.weight"].float()).to(dtype)
        hidden = (hidden.float() + o_proj.float()).to(dtype)

        h2 = ref_rmsnorm(
            hidden, weights[f"model.layers.{l}.post_attention_layernorm.weight"], eps
        )
        gate = F.linear(h2.float(), weights[f"model.layers.{l}.mlp.gate_proj.weight"].float()).to(dtype)
        up = F.linear(h2.float(), weights[f"model.layers.{l}.mlp.up_proj.weight"].float()).to(dtype)
        act = (F.silu(gate.float()) * up.float()).to(dtype)
        down = F.linear(act.float(), weights[f"model.layers.{l}.mlp.down_proj.weight"].float()).to(dtype)
        hidden = (hidden.float() + down.float()).to(dtype)

    last_h = ref_rmsnorm(hidden[-1:, :], weights["model.norm.weight"], eps)
    lm_w = (
        weights["model.embed_tokens.weight"]
        if cfg["tie_word_embeddings"]
        else weights["lm_head.weight"]
    )
    logits = F.linear(last_h.float(), lm_w.float()).to(dtype).squeeze(0)
    return logits


def export_variant(out_dir: Path, dtype: torch.dtype, tie_embeddings: bool, seed: int) -> None:
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab_size = 320
    hidden_size = 64
    intermediate_size = 192
    num_layers = 2
    num_heads = 4
    num_kv_heads = 2
    head_dim = hidden_size // num_heads

    tok_data = build_mini_tokenizer_json(vocab_size)
    bos_id = tok_data.pop("_bos_id")
    eos_id = tok_data.pop("_eos_id")

    cfg = {
        "model_type": "llama",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "max_position_embeddings": 512,
        "tie_word_embeddings": tie_embeddings,
        "bos_token_id": bos_id,
        "eos_token_id": [eos_id],
    }

    weights: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (torch.randn(vocab_size, hidden_size) * 0.15).to(dtype),
        "model.norm.weight": (torch.ones(hidden_size) + torch.randn(hidden_size) * 0.05).to(dtype),
    }
    if not tie_embeddings:
        weights["lm_head.weight"] = (torch.randn(vocab_size, hidden_size) * 0.15).to(dtype)

    for l in range(num_layers):
        weights[f"model.layers.{l}.input_layernorm.weight"] = (
            torch.ones(hidden_size) + torch.randn(hidden_size) * 0.05
        ).to(dtype)
        weights[f"model.layers.{l}.self_attn.q_proj.weight"] = (
            torch.randn(num_heads * head_dim, hidden_size) * 0.1
        ).to(dtype)
        weights[f"model.layers.{l}.self_attn.k_proj.weight"] = (
            torch.randn(num_kv_heads * head_dim, hidden_size) * 0.1
        ).to(dtype)
        weights[f"model.layers.{l}.self_attn.v_proj.weight"] = (
            torch.randn(num_kv_heads * head_dim, hidden_size) * 0.1
        ).to(dtype)
        weights[f"model.layers.{l}.self_attn.o_proj.weight"] = (
            torch.randn(hidden_size, num_heads * head_dim) * 0.1
        ).to(dtype)
        weights[f"model.layers.{l}.post_attention_layernorm.weight"] = (
            torch.ones(hidden_size) + torch.randn(hidden_size) * 0.05
        ).to(dtype)
        weights[f"model.layers.{l}.mlp.gate_proj.weight"] = (
            torch.randn(intermediate_size, hidden_size) * 0.1
        ).to(dtype)
        weights[f"model.layers.{l}.mlp.up_proj.weight"] = (
            torch.randn(intermediate_size, hidden_size) * 0.1
        ).to(dtype)
        weights[f"model.layers.{l}.mlp.down_proj.weight"] = (
            torch.randn(hidden_size, intermediate_size) * 0.1
        ).to(dtype)

    # Prompt: "<|begin_of_text|>hello world! InferX"
    vocab = tok_data["model"]["vocab"]
    b2u = bytes_to_unicode()
    prompt_text = "hello world! InferX"
    prompt_ids = [
        bos_id,
        vocab["hello"],
        vocab[b2u[32] + "world"],
        vocab["!"],
        vocab[b2u[32] + "InferX"],
    ]

    first_logits = pytorch_llama_forward_last_logits(weights, cfg, prompt_ids, dtype)

    # Run 8 greedy autoregressive steps in PyTorch
    seq = list(prompt_ids)
    generated_ids: list[int] = []
    for step in range(8):
        logits = (
            first_logits
            if step == 0
            else pytorch_llama_forward_last_logits(weights, cfg, seq, dtype)
        )
        next_tok = int(torch.argmax(logits.float()).item())
        generated_ids.append(next_tok)
        seq.append(next_tok)

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_data, indent=2) + "\n")
    write_safetensors(out_dir / "model.safetensors", weights)
    save_ifxgold(out_dir / "golden_logits.ifxgold", first_logits)
    (out_dir / "golden_reference.json").write_text(
        json.dumps(
            {
                "prompt": prompt_text,
                "prompt_ids": prompt_ids,
                "generated_ids": generated_ids,
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Milestone 2 mini-Llama golden checkpoints")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("fixtures/m02_mini_llama"),
        help="Destination directory for mini-Llama checkpoints",
    )
    args = parser.parse_args()
    export_variant(args.out_dir / "tied_f32", torch.float32, tie_embeddings=True, seed=101)
    export_variant(args.out_dir / "untied_f16", torch.float16, tie_embeddings=False, seed=202)
    print(f"[inferx-val] Exported mini-Llama Safetensors checkpoints to {args.out_dir}")


if __name__ == "__main__":
    main()
