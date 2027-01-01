.PHONY: all fmt lint test golden parity bench clean

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
CARGO  ?= cargo

all: lint golden test

fmt:
	$(CARGO) fmt --all -- --check

lint: fmt
	$(CARGO) clippy --workspace --all-targets -- -D warnings

golden:
	PYTHONPATH=python $(PYTHON) python/inferx_val/export_golden.py --out-dir fixtures/m01_golden
	PYTHONPATH=python $(PYTHON) python/inferx_val/export_mini_llama.py --out-dir fixtures/m02_mini_llama

test:
	$(CARGO) test --workspace
	$(PYTEST) python/tests

parity: golden
	$(CARGO) test --package inferx-core --test pytorch_parity -- --nocapture

bench:
	$(CARGO) test --release --package inferx-core --test ref_baseline_bench -- --ignored --nocapture

bench-kv:
	$(CARGO) run --release --bin inferx-bench -- fixtures/m02_mini_llama/tied_f32 benchmarks/results/m03_kv_cache_scaling.json

bench-simd:
	$(CARGO) test --release --package inferx-kernels --test simd_roofline_bench -- --ignored --nocapture

clean:
	$(CARGO) clean
	rm -rf fixtures/m01_golden
