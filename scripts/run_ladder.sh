#!/usr/bin/env bash
# Full experiment ladder. Run on a GPU box; ~fill in your own paths.
# Each stage writes to output/<run_name>/ and reports/.
set -euo pipefail
export PYTHONPATH=.

echo "=== 0. data ==="
python -m scripts.prepare_data --dataset pipecat-ai/smart-turn-data-v3.2-train --out data/cache/train
python -m scripts.prepare_data --dataset pipecat-ai/smart-turn-data-v3.2-test  --out data/cache/test
python -m scripts.audit_data   --dataset pipecat-ai/smart-turn-data-v3.2-train

echo "=== A0 baseline ==="
python -m benchmarks.vad_baseline --train-cache data/cache/train --eval-cache data/cache/test

echo "=== A1 reference reproduction (+ leakage comparison) ==="
python -m training.train --config configs/a1_reference.yaml
python -m training.train --config configs/a1_reference_grouped.yaml

echo "=== A2 temporal candidates ==="
for h in dw_temporal gru tail_weighted; do
  python -m training.train --config configs/a2_${h}.yaml
done

echo "=== A3 multi-task ==="
python -m training.train --config configs/a3_multitask.yaml

echo "=== eval: tune on validation, then touch test ONCE per model ==="
for run in a1_reference a1_reference_grouped a2_dw_temporal a2_gru a2_tail_weighted a3_multitask; do
  python -m evaluation.evaluate --checkpoint output/${run}/best.pt \
      --cache data/cache/train --split val --out reports/eval_${run}_val.json
done

echo "=== export + quantize + post-quantization verification ==="
python -m scripts.export_onnx --checkpoint output/a1_reference_grouped/best.pt \
  --mode static --calibration-cache data/cache/train --verify-cache data/cache/test

echo "=== latency ==="
python -m benchmarks.latency --heads reference --contexts 8 4 2 --runs 200 --warmup 30 --onnx
