#!/usr/bin/env bash
# A1 reference reproduction on the real Smart Turn v3.2 corpus.
#
#   bash scripts/run_a1_real.sh smoke    # ~1,500 examples  -- run this first
#   bash scripts/run_a1_real.sh dev      # ~32,000 examples -- the development baseline
#   bash scripts/run_a1_real.sh full     # 270,946 examples -- deliberate launch only
#
#   bash scripts/run_a1_real.sh dev 50000 results/dev_sampling_50k
#       reuse an existing manifest instead of re-sampling. The manifest is read
#       only; features are built for exactly its ids.
#
# smoke reads ONE parquet shard rather than streaming the whole corpus to find
# scattered ids -- fast, but shard-local and not corpus-representative. It also
# disables protected-language floors and stage-B duration refinement: a smoke
# sample has no statistical job. Its report is stamped
# "PIPELINE SMOKE ONLY - NOT FOR BENCHMARKING" and no metric from it belongs in
# any results table.
#
# Feature caches are reused if present, never rebuilt. Delete
# data/cache/a1_<scale>_ctx8 to force a rebuild.
#
# The official v3.2-TEST split is not loaded by this script. Validation is a
# held-out slice of the train repo. Thresholds are not tuned here.

set -euo pipefail

SCALE="${1:-smoke}"
TARGET="${2:-}"          # optional: override the scale preset's sample size
SAMPLE_DIR="${3:-}"      # optional: reuse an existing manifest dir, e.g. results/dev_sampling_50k
export PYTHONPATH=.

case "$SCALE" in
  smoke) EXAMPLES="~1,500";   EXPECT="minutes (reads 1 of 83 shards)" ;;
  dev)   EXAMPLES="~${TARGET:-32,000}"; EXPECT="1-3 GPU-hours" ;;
  full)  EXAMPLES="270,946";  EXPECT="12+ GPU-hours, ~33 GB cache" ;;
  *) echo "usage: $0 {smoke|dev|full}" >&2; exit 2 ;;
esac

echo "=== A1 :: scale=$SCALE ($EXAMPLES examples, expect $EXPECT) ==="

if [ "$SCALE" = "full" ]; then
  echo
  echo "The full run is expensive and should only follow a successful dev run."
  echo "Confirm the dev artifacts exist and look right first:"
  echo "    results/a1_reference_dev/README.md"
  echo
  read -r -p "Proceed with the full 270,946-example run? [y/N] " reply
  case "$reply" in
    [yY]|[yY][eE][sS]) ;;
    *) echo "aborted."; exit 0 ;;
  esac
fi

# Commit state matters: the run manifest records the git SHA, and a dirty tree
# means that SHA does not fully describe what ran.
if git rev-parse --git-dir >/dev/null 2>&1; then
  if [ -n "$(git status --porcelain)" ]; then
    echo "[warn] working tree is dirty -- the recorded git SHA will not fully describe this run"
  fi
  echo "[info] git SHA: $(git rev-parse --short HEAD 2>/dev/null || echo 'no commit')"
fi

python -m scripts.run_a1 \
  --scale "$SCALE" \
  ${TARGET:+--target "$TARGET"} \
  ${SAMPLE_DIR:+--sample-dir "$SAMPLE_DIR"} \
  --dataset pipecat-ai/smart-turn-data-v3.2-train \
  --split train \
  --context-seconds 8 \
  --run-name "a1_reference_${SCALE}" \
  --results-dir results \
  --seed 42

echo
RUN_TAG="${SCALE}"
echo "=== done: results/a1_reference_${RUN_TAG}/ ==="
echo "Read results/a1_reference_${SCALE}/README.md first."
echo
echo "Reminder: STOP here. Do not start A2/A3/A4 until A1 has been inspected."
