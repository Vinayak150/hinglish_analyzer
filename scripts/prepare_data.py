"""
Download the Smart Turn corpus and build feature caches.

This is the first data-touching step and the one that needs network access to
huggingface.co. Run it once per (split, context length) pair.

Cache footprint at 8 s context is 128 KB/sample:
    full train  (270,946 rows) ~ 33 GB
    full test   ( 31,527 rows) ~  3.9 GB
    Indic only  (~27,000 rows) ~  3.3 GB
so --languages exists for good reason. The 2 s cache needed by the cascade
experiment is a quarter of those figures.

Usage:
    python -m scripts.prepare_data --dataset pipecat-ai/smart-turn-data-v3.2-train --out data/cache/train
    python -m scripts.prepare_data --dataset pipecat-ai/smart-turn-data-v3.2-test  --out data/cache/test
    python -m scripts.prepare_data --dataset pipecat-ai/smart-turn-data-v3.2-train \
        --out data/cache/train_ctx2 --context-seconds 2
    python -m scripts.prepare_data --dataset pipecat-ai/smart-turn-data-v3.2-train \
        --out data/cache/train_indic --languages hin mar ben
"""

from __future__ import annotations

import argparse
from pathlib import Path

from training.data import build_cache

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--context-seconds", type=float, default=8.0)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--languages", nargs="+", default=None)
    ap.add_argument("--from-disk", action="store_true")
    args = ap.parse_args()

    from datasets import load_dataset, load_from_disk

    if args.from_disk:
        ds = load_from_disk(args.dataset)
        ds = ds[args.split] if hasattr(ds, "keys") else ds
    else:
        ds = load_dataset(args.dataset)[args.split]

    print(f"loaded {args.dataset} split={args.split}: {len(ds):,} rows")
    build_cache(
        ds,
        REPO_ROOT / args.out,
        context_seconds=args.context_seconds,
        max_samples=args.max_samples,
        languages=args.languages,
    )


if __name__ == "__main__":
    main()
