.PHONY: test test-demo demo parity latency bench bench-onnx audit clean
PY := PYTHONPATH=. python3

test:
	$(PY) -m pytest tests/ -q

# The subset that needs only requirements-demo.txt (no corpus libraries).
test-demo:
	$(PY) -m pytest tests/test_feature_parity.py tests/test_audio_intake.py \
		tests/test_runtime_and_cascade.py tests/test_repository_health.py -q

demo:
	$(PY) demo.py

# Reproduces the train/inference feature mismatch documented in docs/AUDIT.md.
parity:
	$(PY) -m scripts.check_feature_parity

# End-to-end demo latency on this machine (decode + features + forward).
latency:
	$(PY) -m scripts.measure_demo_latency --runs 25 --out reports/demo_latency_cpu.json

bench:
	$(PY) -m benchmarks.latency --heads reference --contexts 8 4 2 1 --runs 60 --warmup 10

bench-onnx:
	$(PY) -m benchmarks.latency --heads reference --contexts 8 2 --runs 100 --warmup 20 --onnx \
		--out reports/latency_onnx.json

audit:
	$(PY) -m scripts.audit_data --dataset pipecat-ai/smart-turn-data-v3.2-train

clean:
	rm -rf weights/bench __pycache__ */__pycache__ .pytest_cache

dev-sample:
	$(PY) -m scripts.build_dev_sample --target 32000 --seed 42 --skip-cache \
		--out results/dev_sampling_preview

a1-smoke:
	bash scripts/run_a1_real.sh smoke

a1-dev:
	bash scripts/run_a1_real.sh dev

meta-bench:
	$(PY) -m scripts.build_dev_sample --benchmark-shards 1 5 10 --out results/dev_sampling_bench

diagnose-parquet:
	$(PY) -m scripts.diagnose_parquet_reads --shards 8

inspect-metadata:
	$(PY) -m scripts.inspect_metadata
