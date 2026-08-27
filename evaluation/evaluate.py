"""
Evaluation harness.

Produces, from one checkpoint and one cached split, everything the technical
report needs:

  * overall + sliced metrics with Wilson confidence intervals
  * the threshold / cost trade-off curve (not a single 0.5 verdict)
  * calibration before and after temperature scaling
  * error analysis grouped by the conditions that actually distinguish the errors
  * an optional two-context cascade simulation (experiment A5c)

Two discipline rules are enforced in code rather than left to the operator:

  1. `--split test` refuses to fit a temperature or pick a threshold. Those are
     tuning decisions and belong on validation. The test run *applies* values
     passed in with `--threshold` / `--temperature`, and records which run they
     came from.
  2. Every reported rate carries n and a CI. Slices below `--min-n` are marked
     `underpowered` so no table can present a 12-sample F1 as a finding.

Usage:
    python -m evaluation.evaluate --checkpoint output/a1_reference/best.pt \\
        --cache data/cache/val --split val --out reports/eval_a1_val.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.calibration import apply_temperature, calibration_report, fit_temperature
from evaluation.metrics import duration_buckets, sliced_metrics
from inference.decision import CostModel, sweep_threshold
from models.turn_model import TurnDetector
from training.data import CachedTurnDataset, Collator

REPO_ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def predict(checkpoint: Path, dataset, batch_size: int = 64, device: str = "auto") -> np.ndarray:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    dev = torch.device(
        device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = TurnDetector(
        head=cfg["head"], context_seconds=cfg["context_seconds"], dropout=0.0
    )
    model.load_state_dict(ckpt["model"])
    model.eval().to(dev)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=Collator())
    probs = []
    for batch in loader:
        out = model(batch["input_features"].to(dev))
        logits = out["endpoint"] if isinstance(out, dict) else out
        probs.append(torch.sigmoid(logits).view(-1).float().cpu().numpy())
    return np.concatenate(probs)


def error_analysis(probs, labels, columns: dict, threshold: float, top_k: int = 25) -> dict:
    """
    Categorise errors by the conditions the Stage 1 audit identified as plausible
    causes, and list the worst individual cases for manual listening.

    These categories are *measured conditions*, not inferred explanations. The
    report must not upgrade "this false interruption happened on a >8 s clip" into
    "this false interruption was caused by front-truncation" without a controlled
    test -- the categories tell you where to look, not why.
    """
    p = np.asarray(probs).ravel()
    y = np.asarray(labels).astype(int).ravel()
    preds = (p > threshold).astype(int)

    fi = np.where((preds == 1) & (y == 0))[0]  # false interruption
    uw = np.where((preds == 0) & (y == 1))[0]  # unnecessary wait

    durations = np.asarray(columns.get("duration", [np.nan] * len(p)), dtype=np.float64)

    def breakdown(idx: np.ndarray) -> dict:
        if len(idx) == 0:
            return {"n": 0}
        out = {"n": int(len(idx))}
        for name in ("language", "dataset", "synthetic", "midfiller", "endfiller"):
            col = columns.get(name)
            if col is None:
                continue
            counts: dict = {}
            for i in idx:
                counts[str(col[i])] = counts.get(str(col[i]), 0) + 1
            base: dict = {}
            for v in col:
                base[str(v)] = base.get(str(v), 0) + 1
            # Lift: how over-represented a condition is among errors vs. the split.
            out[name] = {
                k: {
                    "n_errors": v,
                    "frac_of_errors": round(v / len(idx), 4),
                    "frac_of_split": round(base[k] / len(col), 4),
                    "lift": round((v / len(idx)) / (base[k] / len(col)), 3) if base[k] else None,
                }
                for k, v in sorted(counts.items(), key=lambda kv: -kv[1])
            }
        d = durations[idx]
        d = d[~np.isnan(d)]
        if d.size:
            out["duration"] = {
                "mean": float(d.mean()),
                "median": float(np.median(d)),
                "frac_over_context": float((d > 8.0).mean()),
            }
        return out

    def worst(idx: np.ndarray, descending: bool) -> list:
        if len(idx) == 0:
            return []
        order = idx[np.argsort(-p[idx] if descending else p[idx])][:top_k]
        return [
            {
                "index": int(i),
                "id": columns.get("id", [None] * len(p))[i],
                "prob": float(p[i]),
                "label": int(y[i]),
                "language": columns.get("language", [None] * len(p))[i],
                "dataset": columns.get("dataset", [None] * len(p))[i],
                "duration": float(durations[i]) if not np.isnan(durations[i]) else None,
            }
            for i in order
        ]

    return {
        "threshold": threshold,
        "false_interruptions": {**breakdown(fi), "worst_cases": worst(fi, descending=True)},
        "unnecessary_waits": {**breakdown(uw), "worst_cases": worst(uw, descending=False)},
        "note": (
            "Categories are measured conditions, not causal explanations. 'lift' > 1 means the "
            "condition is over-represented among errors relative to the split."
        ),
    }


def cascade_simulation(
    probs_short: np.ndarray,
    probs_full: np.ndarray,
    labels: np.ndarray,
    escalate_low: float,
    escalate_high: float,
    threshold: float,
    short_ms: float,
    full_ms: float,
) -> dict:
    """
    Simulate the two-context cascade (A5c) from two sets of predictions.

    The falsification criterion is fixed in advance: the cascade must be both
    cheaper in mean latency AND no worse in false-interruption rate than always
    running the full model. If it fails either, it is reported as a negative
    result, not tuned until it passes.
    """
    from evaluation.metrics import binary_metrics

    escalate = (probs_short > escalate_low) & (probs_short < escalate_high)
    combined = np.where(escalate, probs_full, probs_short)

    rate = float(escalate.mean())
    mean_ms = short_ms + rate * full_ms
    per_sample_ms = np.where(escalate, short_ms + full_ms, short_ms)

    full_only = binary_metrics(probs_full, labels, threshold)
    casc = binary_metrics(combined, labels, threshold)
    non_esc = binary_metrics(probs_short[~escalate], labels[~escalate], threshold) if (~escalate).any() else {"n": 0}

    cheaper = mean_ms < full_ms
    no_worse = casc["false_interruption_rate"]["value"] <= full_only["false_interruption_rate"]["value"]

    return {
        "escalation_rate": rate,
        "breakeven_escalation_rate": 1.0 - short_ms / full_ms,
        "latency_ms": {
            "always_full": full_ms,
            "cascade_mean": mean_ms,
            "cascade_p50": float(np.percentile(per_sample_ms, 50)),
            "cascade_p95": float(np.percentile(per_sample_ms, 95)),
            "speedup_vs_full": full_ms / mean_ms if mean_ms else None,
        },
        "metrics_cascade": casc,
        "metrics_always_full": full_only,
        "metrics_non_escalated_subset": non_esc,
        "verdict": {
            "cheaper": cheaper,
            "false_interruptions_no_worse": no_worse,
            "passes": bool(cheaper and no_worse),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--threshold", type=float, default=None, help="required for --split test")
    ap.add_argument("--temperature", type=float, default=None, help="fitted on val; applied on test")
    ap.add_argument("--alpha", type=float, default=1.0, help="cost of a false interruption")
    ap.add_argument("--beta", type=float, default=1.0, help="cost per second of unnecessary waiting")
    ap.add_argument("--wait-penalty-seconds", type=float, default=0.5)
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt_path = REPO_ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    cache_path = REPO_ROOT / args.cache if not Path(args.cache).is_absolute() else Path(args.cache)

    ds = CachedTurnDataset(cache_path)
    labels = np.asarray(ds.column("endpoint"), dtype=int)
    probs_raw = predict(ckpt_path, ds, args.batch_size, args.device)

    report: dict = {
        "checkpoint": str(ckpt_path),
        "cache": str(cache_path),
        "split": args.split,
        "n": int(len(labels)),
    }

    # ---- calibration -----------------------------------------------------
    if args.split == "val":
        T = fit_temperature(probs_raw, labels)
        report["temperature_fitted_here"] = T
    else:
        if args.threshold is None:
            raise SystemExit(
                "--split test requires --threshold (chosen on validation). "
                "Selecting a threshold on the test set is test-set tuning."
            )
        T = args.temperature if args.temperature is not None else 1.0
        report["temperature_applied_from_validation"] = T

    probs = apply_temperature(probs_raw, T)
    report["calibration_before"] = calibration_report(probs_raw, labels)
    report["calibration_after_temperature"] = calibration_report(probs, labels)

    # ---- operating point --------------------------------------------------
    cost = CostModel(alpha=args.alpha, beta=args.beta)
    if args.split == "val":
        sweep = sweep_threshold(probs, labels, cost, args.wait_penalty_seconds)
        threshold = sweep["best_by_cost"]["threshold"]
        report["threshold_sweep"] = sweep
        report["threshold_selected_here"] = threshold
    else:
        threshold = args.threshold
        report["threshold_applied_from_validation"] = threshold

    # ---- metrics ----------------------------------------------------------
    slices = {
        "language": ds.column("language"),
        "dataset": ds.column("dataset"),
        "synthetic": ds.column("synthetic"),
        "midfiller": ds.column("midfiller"),
        "endfiller": ds.column("endfiller"),
        "duration_bucket": duration_buckets(ds.column("duration")),
    }
    indic = {"hin", "mar", "ben"}
    slices["indic"] = ["indic" if l in indic else "other" for l in ds.column("language")]

    report["metrics_at_selected_threshold"] = sliced_metrics(probs, labels, slices, threshold, args.min_n)
    report["metrics_at_reference_0.5"] = sliced_metrics(probs, labels, slices, 0.5, args.min_n)
    report["error_analysis"] = error_analysis(
        probs, labels, {**{k: ds.column(k) for k in ("id", "language", "dataset", "synthetic",
                                                     "midfiller", "endfiller", "duration")}},
        threshold,
    )

    out = Path(args.out) if args.out else REPO_ROOT / "reports" / f"eval_{ckpt_path.parent.name}_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))

    o = report["metrics_at_selected_threshold"]["overall"]
    print(json.dumps({
        "n": report["n"],
        "threshold": threshold,
        "temperature": T,
        "accuracy": o["accuracy"]["value"],
        "f1": o["f1"],
        "false_interruption_rate": o["false_interruption_rate"]["value"],
        "false_interruption_ci": [o["false_interruption_rate"]["ci_lo"], o["false_interruption_rate"]["ci_hi"]],
        "ece_before": report["calibration_before"]["ece"],
        "ece_after": report["calibration_after_temperature"]["ece"],
    }, indent=2))
    print(f"full report -> {out}")


if __name__ == "__main__":
    main()
