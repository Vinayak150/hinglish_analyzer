"""
Generate a synthetic corpus in the cache format, for smoke-testing only.

This exists so the whole pipeline -- split -> train -> evaluate -> export -- can
be exercised end to end before any GPU time is spent on the real corpus. It is a
*plumbing* test, not a modelling test.

The synthetic signal is deliberately learnable-but-not-trivial: "complete" clips
end with a falling energy contour and a lower final pitch, "incomplete" clips end
with sustained energy and a rising contour. That is a caricature of the real
prosodic cue described in the Smart Turn contribution guide. A model that cannot
fit this has a bug; a model that fits it has learned nothing about turn-taking.

**No number produced from this corpus may appear in any report.** Every output
directory is prefixed `synthetic_` for that reason.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from training.data import META_COLUMNS, extract_features, make_feature_extractor

REPO_ROOT = Path(__file__).resolve().parents[1]
SR = 16_000

LANGUAGES = ["eng", "hin", "mar", "ben", "spa", "deu"]
SOURCES = ["chirp3_1", "chirp3_2", "liva_1", "human_5", "orpheus_midfiller_1", "midcentury_1"]
# Mirrors the real corpus: filler annotation is a property of the source, so the
# smoke test also exercises the masked auxiliary loss path.
SOURCES_WITHOUT_FILLER_LABELS = {"liva_1", "midcentury_1"}


def synth_clip(rng: np.random.Generator, complete: bool, duration_s: float) -> np.ndarray:
    n = int(duration_s * SR)
    t = np.arange(n) / SR

    f0 = rng.uniform(90, 210)
    # Pitch contour: falls into the endpoint when complete, rises when not.
    contour = np.linspace(1.0, 0.82 if complete else 1.18, n)
    voiced = np.sin(2 * np.pi * f0 * contour * t)
    voiced += 0.4 * np.sin(2 * np.pi * 2 * f0 * contour * t)

    # Syllable-rate amplitude modulation.
    syllable_hz = rng.uniform(3.0, 6.0)
    env = 0.6 + 0.4 * np.sin(2 * np.pi * syllable_hz * t + rng.uniform(0, 6.28))

    # Energy decay into the endpoint when complete; sustained when not.
    tail = np.ones(n)
    tail_len = min(int(0.6 * SR), n)
    tail[-tail_len:] = np.linspace(1.0, 0.15 if complete else 0.9, tail_len)

    audio = voiced * env * tail
    audio += rng.normal(0, 0.01, n)

    # ~200 ms of trailing silence, as the real dataset specifies.
    silence = np.zeros(int(0.2 * SR))
    audio = np.concatenate([audio, silence])
    return (audio / (np.abs(audio).max() + 1e-8) * 0.9).astype(np.float32)


def build(out_dir: Path, n: int, context_seconds: float, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(context_seconds * 100))
    fe = make_feature_extractor(context_seconds)

    feats = np.lib.format.open_memmap(
        out_dir / "features.f16.npy", mode="w+", dtype=np.float16, shape=(n, 80, n_frames)
    )
    meta: dict[str, list] = {"endpoint": [], "duration": []}
    for c in META_COLUMNS:
        meta[c] = []

    for i in range(n):
        complete = bool(rng.integers(0, 2))
        duration = float(np.clip(rng.gamma(6.0, 1.2), 0.5, 20.0))
        source = SOURCES[int(rng.integers(0, len(SOURCES)))]
        audio = synth_clip(rng, complete, duration)
        feats[i] = extract_features(fe, audio, context_seconds).astype(np.float16)

        meta["endpoint"].append(int(complete))
        meta["duration"].append(len(audio) / SR)
        meta["id"].append(f"synthetic-{i:06d}")
        meta["language"].append(LANGUAGES[int(rng.integers(0, len(LANGUAGES)))])
        meta["dataset"].append(source)
        meta["synthetic"].append(True)
        if source in SOURCES_WITHOUT_FILLER_LABELS:
            meta["midfiller"].append(None)
            meta["endfiller"].append(None)
        else:
            meta["midfiller"].append(bool(rng.integers(0, 2)))
            meta["endfiller"].append(bool(not complete and rng.random() < 0.6))

    feats.flush()
    (out_dir / "meta.json").write_text(
        json.dumps({"n": n, "context_seconds": context_seconds, "n_frames": n_frames, "columns": meta})
    )
    print(f"synthetic cache -> {out_dir}  n={n}  frames={n_frames}")
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/cache/synthetic_train")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--context-seconds", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    build(REPO_ROOT / args.out, args.n, args.context_seconds, args.seed)


if __name__ == "__main__":
    main()
