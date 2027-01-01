#!/usr/bin/env bash
# Reproducible cloud GPU runner for Milestone 5 (NVIDIA T4 / L4 / A10G).
# Compiles InferX with `--features cuda`, verifies GPU kernel parity, and captures
# Nsight Compute (`ncu`) roofline metrics if `ncu` is installed.
set -euo pipefail

ARCH="${CUDA_ARCH:-sm_75}"
echo "[inferx-cuda] Detecting NVIDIA GPU..."
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader

echo "[inferx-cuda] Building inferx-kernels with --features cuda (CUDA_ARCH=${ARCH})..."
CUDA_ARCH="${ARCH}" cargo test --release --package inferx-kernels --features cuda -- --nocapture

if command -v ncu >/dev/null 2>&1; then
    echo "[inferx-cuda] Capturing Nsight Compute roofline telemetry..."
    ncu --set roofline --target-processes all \
        cargo test --release --package inferx-kernels --features cuda --test simd_parity -- --nocapture
else
    echo "[inferx-cuda] ncu not found on PATH; skipping Nsight Compute capture."
fi
