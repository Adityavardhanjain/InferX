"""Unit tests for the Python golden fixture exporter and mathematical properties."""

from __future__ import annotations

import struct
from pathlib import Path

import torch

from inferx_val.export_golden import ref_rope, save_ifxgold


def test_ifxgold_header_layout(tmp_path: Path) -> None:
    t = torch.arange(24, dtype=torch.bfloat16).reshape(2, 3, 4)
    out = tmp_path / "sample.ifxgold"
    save_ifxgold(out, t)

    raw = out.read_bytes()
    assert len(raw) == 48 + 24 * 2
    magic, version, dtype_code, rank, d0, d1, d2, d3 = struct.unpack("<4sIII4Q", raw[:48])
    assert magic == b"IFXG"
    assert version == 1
    assert dtype_code == 2  # BF16
    assert rank == 3
    assert (d0, d1, d2, d3) == (2, 3, 4, 0)


def test_rope_relative_distance_invariance() -> None:
    """Verify Su et al. (2021) defining property: <RoPE(q, m), RoPE(k, n)> depends only on (m - n)."""
    torch.manual_seed(7)
    q = torch.randn(1, 1, 64)
    k = torch.randn(1, 1, 64)

    q_10 = ref_rope(q, start_pos=10, theta_base=10000.0)
    k_3 = ref_rope(k, start_pos=3, theta_base=10000.0)

    q_110 = ref_rope(q, start_pos=110, theta_base=10000.0)
    k_103 = ref_rope(k, start_pos=103, theta_base=10000.0)

    dot_a = (q_10 * k_3).sum()
    dot_b = (q_110 * k_103).sum()
    assert torch.allclose(dot_a, dot_b, atol=1e-5)
