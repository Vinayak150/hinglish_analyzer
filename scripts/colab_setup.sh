#!/usr/bin/env bash
# Colab environment setup for the A1 real-data run.
#
# Installs only what Colab does not already ship. Colab images already carry a
# CUDA-enabled torch, pandas, numpy and scikit-learn; reinstalling torch there is
# a ~2 GB download that can also downgrade CUDA support, so this script leaves it
# alone and installs the gaps.
#
# Usage (from the repo root):
#     bash scripts/colab_setup.sh

set -euo pipefail

echo "=== HinglishTurn :: Colab setup ==="

python - <<'PY'
import sys
print(f"python  {sys.version.split()[0]}")
try:
    import torch
    print(f"torch   {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu     {torch.cuda.get_device_name(0)}")
    else:
        print("gpu     NONE -- set Runtime > Change runtime type > GPU before continuing")
except ImportError:
    print("torch   NOT INSTALLED")
PY

echo
echo "--- installing dependencies (torch left untouched) ---"

# `datasets` + `torchcodec` do the audio decoding. Recent `datasets` releases
# decode audio through torchcodec rather than soundfile, and the reference repo
# pins it for the same reason; without it, `row["audio"]["array"]` raises.
pip install -q --upgrade \
    "transformers>=4.48" \
    "datasets>=3.0" \
    "torchcodec" \
    "librosa>=0.10" \
    "soundfile>=0.12" \
    "onnx>=1.16" \
    "onnxruntime>=1.18" \
    "pyarrow>=14" \
    "pyyaml" \
    "psutil" \
    "pytest>=8.0"

# FFmpeg backend for torchcodec. Colab usually has it; installing is cheap insurance.
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "--- installing ffmpeg ---"
    apt-get -qq update && apt-get -qq install -y ffmpeg
fi

echo
echo "--- verifying imports ---"
python - <<'PY'
import importlib
mods = ["torch", "transformers", "datasets", "torchcodec", "numpy", "pandas",
        "pyarrow", "sklearn", "onnxruntime", "yaml", "librosa", "soundfile"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  ok   {m:<14} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        bad.append(m)
        print(f"  FAIL {m:<14} {type(e).__name__}: {e}")
if bad:
    raise SystemExit(f"missing/broken: {bad}")
PY

echo
echo "--- running unit tests (no data required) ---"
PYTHONPATH=. python -m pytest tests/ -q

echo
echo "=== setup complete ==="
echo "Next: authenticate with Hugging Face if needed, then run scripts/run_a1_real.sh smoke"
