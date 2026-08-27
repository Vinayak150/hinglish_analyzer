"""
Artifact writer for a completed experiment run.

Produces a self-describing results directory: every number in it can be traced
back to the config, the code revision, and the raw per-sample probabilities that
generated it. Nothing downstream (threshold sweep, calibration, hysteresis,
error analysis) has to re-run the model.

The most important file in the tree is `validation_predictions.parquet`. It holds
the **continuous** endpoint probability for every validation sample alongside its
label and metadata. Binary predictions are derivable from it; the reverse is not
true, and every remaining experiment in the plan -- cost-optimal thresholds,
temperature scaling, hysteresis simulation, error analysis -- needs the
continuous values.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from evaluation.metrics import binary_metrics, duration_buckets, wilson_interval

INDIC = {"hin", "mar", "ben"}


# --------------------------------------------------------------------------- #
# Environment capture
# --------------------------------------------------------------------------- #

def git_sha(repo_root: Path) -> dict:
    """Code revision. `dirty` matters: a dirty tree means the SHA under-describes the run."""
    def run(*args):
        try:
            return subprocess.check_output(args, cwd=repo_root, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    sha = run("git", "rev-parse", "HEAD")
    status = run("git", "status", "--porcelain")
    return {
        "sha": sha,
        "short_sha": sha[:12] if sha else None,
        "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "uncommitted_files": len(status.splitlines()) if status else 0,
    }


def environment_manifest(repo_root: Path) -> dict:
    import torch

    env = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "git": git_sha(repo_root),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        env["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "count": torch.cuda.device_count(),
            "total_memory_gb": round(props.total_memory / 1024**3, 2),
            "capability": f"{props.major}.{props.minor}",
            "cuda_version": torch.version.cuda,
        }
    else:
        env["gpu"] = None

    for mod in ("transformers", "datasets", "numpy", "onnxruntime", "pandas", "pyarrow"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None

    try:
        import psutil

        env["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 2)
    except Exception:
        try:
            with open("/proc/meminfo") as f:
                kb = int(f.readline().split()[1])
            env["ram_gb"] = round(kb / 1024**2, 2)
        except Exception:
            env["ram_gb"] = None

    try:
        import shutil

        total, used, free = shutil.disk_usage(repo_root)
        env["disk"] = {
            "total_gb": round(total / 1024**3, 2),
            "used_gb": round(used / 1024**3, 2),
            "free_gb": round(free / 1024**3, 2),
        }
    except Exception:
        env["disk"] = None

    import os

    env["cpu_count"] = os.cpu_count()
    return env


# --------------------------------------------------------------------------- #
# Slice tables
# --------------------------------------------------------------------------- #

def _slice_rows(probs, labels, values, threshold, slice_name, min_n=30) -> list[dict]:
    """One row per slice value, with Wilson CIs on the rate-type metrics."""
    from collections import defaultdict

    p = np.asarray(probs).ravel()
    y = np.asarray(labels).astype(int).ravel()

    groups = defaultdict(list)
    for i, v in enumerate(values):
        groups["nan" if v is None else str(v)].append(i)

    rows = []
    for key, idx in sorted(groups.items()):
        idx = np.asarray(idx)
        m = binary_metrics(p[idx], y[idx], threshold)
        if m.get("n", 0) == 0:
            continue
        f1_lo, f1_hi = wilson_interval(m["tp"], max(m["tp"] + m["fp"] + m["fn"], 1))
        rows.append(
            {
                "slice": slice_name,
                "value": key,
                "n": m["n"],
                "n_complete": m["n_complete"],
                "n_incomplete": m["n_incomplete"],
                "accuracy": m["accuracy"]["value"],
                "accuracy_ci_lo": m["accuracy"]["ci_lo"],
                "accuracy_ci_hi": m["accuracy"]["ci_hi"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                # Wilson interval on the Jaccard-style denominator; an approximation
                # for F1, reported so slice comparisons carry visible uncertainty.
                "f1_ci_lo_approx": f1_lo,
                "f1_ci_hi_approx": f1_hi,
                "false_interruption_rate": m["false_interruption_rate"]["value"],
                "false_interruption_ci_lo": m["false_interruption_rate"]["ci_lo"],
                "false_interruption_ci_hi": m["false_interruption_rate"]["ci_hi"],
                "unnecessary_wait_rate": m["unnecessary_wait_rate"]["value"],
                "tp": m["tp"], "tn": m["tn"], "fp": m["fp"], "fn": m["fn"],
                "underpowered": m["n"] < min_n,
            }
        )
    return rows


def filler_condition(midfiller, endfiller) -> list[str]:
    """
    Collapse the two nullable filler flags into one interpretable condition.

    'unannotated' is kept as its own category rather than dropped: it is ~21% of
    the corpus and, per the Stage 1 audit, appears to be determined by source
    corpus -- so its metrics are a check on whether the filler slices are really
    measuring fillers or just measuring which corpus a sample came from.
    """
    out = []
    for m, e in zip(midfiller, endfiller):
        if m is None and e is None:
            out.append("unannotated")
        elif bool(e):
            out.append("endfiller")
        elif bool(m):
            out.append("midfiller_only")
        else:
            out.append("no_filler")
    return out


# --------------------------------------------------------------------------- #
# Main writer
# --------------------------------------------------------------------------- #

def write_run_artifacts(
    out_dir: Path,
    repo_root: Path,
    run_name: str,
    config: dict,
    probs: np.ndarray,
    labels: np.ndarray,
    columns: dict,
    threshold: float,
    training_log: list[dict],
    timings: dict,
    dataset_manifest: dict,
    checkpoint_src: Path | None = None,
    min_n: int = 30,
) -> dict:
    """Write the full artifact tree. Returns the summary dict also saved as metrics.json."""
    import pandas as pd
    import yaml

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoint").mkdir(exist_ok=True)

    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(int).ravel()

    # --- config + environment ---------------------------------------------
    (out_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
    env = environment_manifest(repo_root)
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2))

    # --- raw probabilities (the critical artifact) -------------------------
    durations = columns.get("duration", [None] * len(p))
    fillers = filler_condition(
        columns.get("midfiller", [None] * len(p)), columns.get("endfiller", [None] * len(p))
    )
    langs = columns.get("language", [None] * len(p))
    pred_df = pd.DataFrame(
        {
            "id": columns.get("id", [None] * len(p)),
            "endpoint_probability": p,
            "label": y,
            "prediction_at_threshold": (p > threshold).astype(int),
            "threshold": threshold,
            "language": langs,
            "dataset": columns.get("dataset", [None] * len(p)),
            "synthetic": columns.get("synthetic", [None] * len(p)),
            "midfiller": columns.get("midfiller", [None] * len(p)),
            "endfiller": columns.get("endfiller", [None] * len(p)),
            "filler_condition": fillers,
            "duration_s": durations,
            "duration_bucket": duration_buckets([d if d is not None else -1 for d in durations]),
            "indic": [l in INDIC for l in langs],
        }
    )
    try:
        pred_df.to_parquet(out_dir / "validation_predictions.parquet", index=False)
        pred_format = "parquet"
    except Exception as e:  # pyarrow/fastparquet missing
        pred_df.to_csv(out_dir / "validation_predictions.csv", index=False)
        pred_format = f"csv (parquet unavailable: {type(e).__name__})"

    # --- overall metrics + confusion --------------------------------------
    overall = binary_metrics(p, y, threshold)
    at_half = binary_metrics(p, y, 0.5)
    confusion = {
        "threshold": threshold,
        "matrix": {
            "true_complete_pred_complete": overall["tp"],
            "true_complete_pred_incomplete": overall["fn"],
            "true_incomplete_pred_complete": overall["fp"],
            "true_incomplete_pred_incomplete": overall["tn"],
        },
        "labels": {"positive": "complete (endpoint_bool=True)", "negative": "incomplete"},
        "voice_agent_reading": {
            "false_interruption": overall["fp"],
            "unnecessary_wait": overall["fn"],
        },
        "at_threshold_0.5": {
            "tp": at_half["tp"], "tn": at_half["tn"], "fp": at_half["fp"], "fn": at_half["fn"],
        },
    }
    (out_dir / "confusion_matrix.json").write_text(json.dumps(confusion, indent=2, default=float))

    # --- slice tables ------------------------------------------------------
    slice_specs = {
        "per_language.csv": ("language", langs),
        "per_dataset.csv": ("dataset", columns.get("dataset", [None] * len(p))),
        "per_duration.csv": ("duration_bucket", pred_df["duration_bucket"].tolist()),
        "per_filler.csv": ("filler_condition", fillers),
        "per_synthetic.csv": ("synthetic", columns.get("synthetic", [None] * len(p))),
        "per_indic.csv": ("indic", ["indic" if l in INDIC else "other" for l in langs]),
    }
    slice_tables = {}
    for fname, (name, values) in slice_specs.items():
        rows = _slice_rows(p, y, values, threshold, name, min_n)
        pd.DataFrame(rows).to_csv(out_dir / fname, index=False)
        slice_tables[name] = rows

    # --- training log ------------------------------------------------------
    if training_log:
        pd.DataFrame(training_log).to_csv(out_dir / "training_log.csv", index=False)
    else:
        pd.DataFrame(columns=["step", "event"]).to_csv(out_dir / "training_log.csv", index=False)

    # --- checkpoint --------------------------------------------------------
    ckpt_dest = None
    if checkpoint_src and Path(checkpoint_src).exists():
        import shutil

        ckpt_dest = out_dir / "checkpoint" / Path(checkpoint_src).name
        shutil.copy2(checkpoint_src, ckpt_dest)

    # --- metrics.json ------------------------------------------------------
    summary = {
        "run_name": run_name,
        "threshold_used": threshold,
        "threshold_source": (
            "0.5 (reference default) -- A1 is a reproduction; cost-optimal threshold "
            "selection is a later experiment and must be fitted on validation"
        ),
        "split_evaluated": "validation",
        "official_test_touched": False,
        "n": overall["n"],
        "overall": overall,
        "slices": slice_tables,
        "confusion": confusion,
        "timings": timings,
        "dataset_manifest": dataset_manifest,
        "environment": env,
        "config": config,
        "predictions_format": pred_format,
        "checkpoint": str(ckpt_dest) if ckpt_dest else None,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    _write_readme(out_dir, summary, slice_tables)
    return summary


def _fmt_pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.2f}%"


def _write_readme(out_dir: Path, summary: dict, slice_tables: dict) -> None:
    o = summary["overall"]
    env = summary["environment"]
    cfg = summary["config"]
    dm = summary["dataset_manifest"]
    t = summary["timings"]
    gpu = env.get("gpu")

    def slice_line(name: str, value: str) -> str:
        for row in slice_tables.get(name, []):
            if row["value"] == value:
                flag = "  *(underpowered)*" if row["underpowered"] else ""
                return (
                    f"| {value} | {row['n']:,} | {_fmt_pct(row['accuracy'])} | {row['f1']:.4f} | "
                    f"{_fmt_pct(row['false_interruption_rate'])} |{flag}"
                )
        return f"| {value} | 0 | — | — | — |"

    langs = [r["value"] for r in slice_tables.get("language", [])]
    lang_rows = "\n".join(slice_line("language", v) for v in ("hin", "mar", "ben", "eng") if v in langs)
    synth_rows = "\n".join(
        slice_line("synthetic", v) for v in [r["value"] for r in slice_tables.get("synthetic", [])]
    )

    md = f"""# {summary['run_name']} — run record

Auto-generated by `evaluation/artifacts.py`. Every number here comes from
`metrics.json`, which comes from `validation_predictions.parquet`.

**Evaluated on validation only. The official v3.2-test split was not touched.**
The threshold is the reference default of 0.5 — A1 is a reproduction, so it uses
the reference's operating point. Cost-optimal threshold selection is a later
experiment and is fitted on validation, never on test.

## Dataset manifest

| | |
|---|---|
| source | `{dm.get('dataset')}` |
| split | `{dm.get('split')}` |
| cache | `{dm.get('cache_dir')}` |
| context window | {dm.get('context_seconds')} s |
| language filter | {dm.get('languages') or 'none (all 23)'} |
| rows cached | {dm.get('n_cached', 0):,} |
| train examples | {dm.get('n_train', 0):,} |
| validation examples | {dm.get('n_val', 0):,} |
| audio hours (cached) | {dm.get('audio_hours', 'n/a')} |
| cache size | {dm.get('cache_size_gb', 'n/a')} GB |
| split strategy | {dm.get('split_strategy')} |

## Training setup

| | |
|---|---|
| batch size | {cfg.get('batch_size')} (grad accum {cfg.get('grad_accum')} → effective {int(cfg.get('batch_size', 0)) * int(cfg.get('grad_accum', 1))}) |
| epochs | {cfg.get('num_epochs')} |
| learning rate | {cfg.get('learning_rate')} |
| warmup ratio | {cfg.get('warmup_ratio')} |
| weight decay | {cfg.get('weight_decay')} |
| pos_weight mode | {cfg.get('pos_weight_mode')} |
| seed | {cfg.get('seed')} |
| head | {cfg.get('head')} |
| training time | {t.get('train_seconds', 'n/a')} s |
| GPU | {gpu['name'] if gpu else 'CPU only'} |
| checkpoint | `{summary.get('checkpoint')}` |
| git SHA | `{env['git'].get('short_sha')}`{' **(dirty tree)**' if env['git'].get('dirty') else ''} |

## Validation metrics

| metric | value | 95% CI |
|---|---|---|
| accuracy | {_fmt_pct(o['accuracy']['value'])} | [{_fmt_pct(o['accuracy']['ci_lo'])}, {_fmt_pct(o['accuracy']['ci_hi'])}] |
| F1 | {o['f1']:.4f} | — |
| precision | {o['precision']:.4f} | — |
| recall | {o['recall']:.4f} | — |
| false interruption rate | {_fmt_pct(o['false_interruption_rate']['value'])} | [{_fmt_pct(o['false_interruption_rate']['ci_lo'])}, {_fmt_pct(o['false_interruption_rate']['ci_hi'])}] |
| unnecessary wait rate | {_fmt_pct(o['unnecessary_wait_rate']['value'])} | [{_fmt_pct(o['unnecessary_wait_rate']['ci_lo'])}, {_fmt_pct(o['unnecessary_wait_rate']['ci_hi'])}] |

False interruption rate is conditioned on incomplete turns (FP / n_incomplete),
not on all samples — so it stays comparable across slices of different balance.

Confusion matrix: TP {o['tp']:,} · TN {o['tn']:,} · FP {o['fp']:,} · FN {o['fn']:,}

## Key slices

| slice | n | accuracy | F1 | false interruption |
|---|---:|---|---|---|
{lang_rows}
{synth_rows}

Slices marked *underpowered* have fewer than 30 samples; their rates are not
interpretable on their own. Full per-slice tables with confidence intervals are
in `per_language.csv`, `per_dataset.csv`, `per_duration.csv`, `per_filler.csv`,
`per_synthetic.csv`, `per_indic.csv`.

## Latency

| | |
|---|---|
| inference p50 | {t.get('inference_p50_ms', 'n/a')} ms |
| inference p95 | {t.get('inference_p95_ms', 'n/a')} ms |
| device | {t.get('inference_device', 'n/a')} |
| batch size | 1 |

## Files

- `config.yaml` — exact config
- `environment.json` — GPU, CUDA, library versions, git SHA
- `metrics.json` — everything, machine-readable
- `validation_predictions.parquet` — **continuous** endpoint probability per sample, with metadata
- `training_log.csv` — per-step loss and per-eval metrics
- `confusion_matrix.json`
- `per_*.csv` — sliced metrics with CIs
- `checkpoint/` — model weights
"""
    (out_dir / "README.md").write_text(md)
