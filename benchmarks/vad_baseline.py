"""
Baseline A0 — the VAD-style heuristic.

Purpose: quantify how far pure acoustics gets you, so that every later gain is
measured against something other than chance.

The prediction from the Stage 1 audit is that this baseline should land close to
chance, and the reason is structural rather than incidental: the Smart Turn
contribution guide asks every sample -- complete *and* incomplete -- to end with
roughly 200 ms of silence, because the model only runs after a VAD has already
fired. Trailing silence is therefore constant by construction and carries almost
no signal. If A0 nonetheless does well, that is a finding about the data (some
acoustic artefact correlates with the label), and it must be chased down before
any model result is trusted.

Features are computed from the cached log-mel rather than raw audio, so A0 sees
exactly the same input as the neural models and the comparison is clean.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def frame_energy(logmel: np.ndarray) -> np.ndarray:
    """Per-frame energy proxy: mean log-mel across bins. Shape (T,)."""
    return logmel.mean(axis=0)


def acoustic_features(logmel: np.ndarray) -> dict[str, float]:
    """
    Hand-built acoustic descriptors. These double as the candidate fusion
    features for experiment A4 -- so if A4 later fails to beat the encoder alone,
    we know exactly which signals the encoder had already captured.
    """
    e = frame_energy(logmel)
    T = len(e)
    lo, hi = float(e.min()), float(e.max())
    norm = (e - lo) / (hi - lo + 1e-8)

    speech = norm > 0.35
    # Trailing silence: frames of low energy at the very end (10 ms per frame).
    trailing = 0
    for v in speech[::-1]:
        if v:
            break
        trailing += 1

    tail = norm[-50:] if T >= 50 else norm
    slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) > 1 else 0.0
    last_q = norm[-T // 4 :] if T >= 4 else norm
    first_q = norm[: T // 4] if T >= 4 else norm

    return {
        "trailing_silence_ms": trailing * 10.0,
        "speech_frac": float(speech.mean()),
        "energy_tail_slope": slope,
        "energy_decay_ratio": float(last_q.mean() / (first_q.mean() + 1e-8)),
        "energy_std": float(norm.std()),
        "final_energy": float(norm[-1]),
        "mean_energy": float(norm.mean()),
        # Crude spectral tilt: high mel bins vs low, averaged over the tail.
        "tail_spectral_tilt": float(
            logmel[logmel.shape[0] // 2 :, -50:].mean() - logmel[: logmel.shape[0] // 2, -50:].mean()
        ),
    }


def fit_logistic(X: np.ndarray, y: np.ndarray, seed: int = 42):
    """
    A0 is a *tuned* heuristic, not a strawman: a logistic regression over the
    hand-built features, with standardisation. Beating an untuned single-threshold
    rule would prove nothing.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)
    )
    clf.fit(X, y)
    return clf


def featurise(cache_dir: Path, limit: int | None = None):
    from training.data import CachedTurnDataset

    ds = CachedTurnDataset(cache_dir)
    n = len(ds) if limit is None else min(limit, len(ds))
    feats, names = [], None
    for i in range(n):
        logmel = np.asarray(ds.features[int(ds.indices[i])], dtype=np.float32)
        d = acoustic_features(logmel)
        if names is None:
            names = sorted(d)
        feats.append([d[k] for k in names])
    y = np.asarray(ds.column("endpoint")[:n], dtype=int)
    return np.asarray(feats, dtype=np.float64), y, names, ds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-cache", required=True)
    ap.add_argument("--eval-cache", default=None, help="defaults to a held-out slice of train-cache")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/a0_vad_baseline.json")
    args = ap.parse_args()

    from evaluation.metrics import sliced_metrics

    Xtr, ytr, names, ds_tr = featurise(REPO_ROOT / args.train_cache, args.limit)
    if args.eval_cache:
        Xev, yev, _, ds_ev = featurise(REPO_ROOT / args.eval_cache, args.limit)
    else:
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(ytr))
        cut = int(0.8 * len(perm))
        Xev, yev, ds_ev = Xtr[perm[cut:]], ytr[perm[cut:]], ds_tr
        Xtr, ytr = Xtr[perm[:cut]], ytr[perm[:cut]]

    clf = fit_logistic(Xtr, ytr, args.seed)
    probs = clf.predict_proba(Xev)[:, 1]

    slices = {}
    if args.eval_cache:
        slices = {"language": ds_ev.column("language"), "dataset": ds_ev.column("dataset")}

    metrics = sliced_metrics(probs, yev, slices, threshold=0.5)
    coefs = clf.named_steps["logisticregression"].coef_.ravel()
    report = {
        "baseline": "A0_vad_heuristic",
        "n_train": int(len(ytr)),
        "n_eval": int(len(yev)),
        "features": names,
        "coefficients": {n: float(c) for n, c in zip(names, coefs)},
        "metrics": metrics,
        "interpretation_note": (
            "Every sample ends with ~200ms of silence by dataset construction, so "
            "trailing-silence duration should carry little signal. A high A0 score would "
            "indicate an acoustic artefact correlated with the label and must be investigated."
        ),
    }
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))

    o = metrics["overall"]
    print(json.dumps({
        "n_eval": report["n_eval"],
        "accuracy": o["accuracy"]["value"],
        "accuracy_ci": [o["accuracy"]["ci_lo"], o["accuracy"]["ci_hi"]],
        "f1": o["f1"],
        "false_interruption_rate": o["false_interruption_rate"]["value"],
        "top_features": dict(sorted(report["coefficients"].items(), key=lambda kv: -abs(kv[1]))[:4]),
    }, indent=2))
    print(f"full report -> {out}")


if __name__ == "__main__":
    main()
