"""
Dataset audit — recomputes locally everything Stage 1 could only read from the
Hugging Face viewer API.

Why it matters that this runs locally: the v3.2-*train* statistics quoted in
reports/stage1_findings.md come from a **partial** server-side scan of 35,915 of
270,946 rows (13.3%). Nothing may be claimed from those numbers. This script
removes the caveat, and additionally computes the things the viewer cannot:
exact >8 s truncation counts, per-source label balance, per-language label
balance, and the joint distribution of the auxiliary-label NaN mask against
source corpus (the confound flagged in the audit).

Usage
-----
    python -m scripts.audit_data --dataset pipecat-ai/smart-turn-data-v3.2-train
    python -m scripts.audit_data --dataset /local/path/to/saved_dataset --from-disk

Requires network access to huggingface.co unless --from-disk is given.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTEXT_SECONDS = 8.0


def load(dataset: str, from_disk: bool, split: str):
    from datasets import load_dataset, load_from_disk

    if from_disk:
        ds = load_from_disk(dataset)
        return ds[split] if hasattr(ds, "keys") else ds
    return load_dataset(dataset)[split]


def audit(ds, sample_durations: bool = True) -> dict:
    """
    Single pass over metadata columns. Audio is *not* decoded -- durations come
    from the dataset's own metadata where available, because decoding 41 GB of
    FLAC just to measure length is not a good use of an audit.
    """
    cols = set(ds.column_names)
    n = len(ds)
    report: dict = {"n_rows": n, "columns": sorted(cols)}

    def col(name):
        return ds[name] if name in cols else None

    # --- label balance -----------------------------------------------------
    for name in ("endpoint_bool", "midfiller", "endfiller", "synthetic"):
        values = col(name)
        if values is None:
            continue
        c = Counter("nan" if v is None else str(bool(v)) for v in values)
        report[name] = {k: c.get(k, 0) for k in ("True", "False", "nan")}

    # --- categorical distributions ----------------------------------------
    for name in ("language", "dataset"):
        values = col(name)
        if values is None:
            continue
        report[name] = dict(Counter(values).most_common())

    # --- the confound: is the auxiliary NaN mask a function of source? -----
    langs, sources = col("language"), col("dataset")
    mid = col("midfiller")
    if sources is not None and mid is not None:
        nan_by_source = defaultdict(lambda: [0, 0])  # [nan, total]
        for s, m in zip(sources, mid):
            nan_by_source[s][1] += 1
            if m is None:
                nan_by_source[s][0] += 1
        report["midfiller_nan_by_source"] = {
            s: {"nan": v[0], "total": v[1], "nan_frac": round(v[0] / v[1], 4)}
            for s, v in sorted(nan_by_source.items())
        }
        fracs = [v["nan_frac"] for v in report["midfiller_nan_by_source"].values()]
        report["midfiller_nan_is_source_determined"] = all(f in (0.0, 1.0) for f in fracs)

    # --- per-slice label balance ------------------------------------------
    ep = col("endpoint_bool")
    if ep is not None:
        for key, values in (("language", langs), ("dataset", sources)):
            if values is None:
                continue
            agg = defaultdict(lambda: [0, 0])
            for v, e in zip(values, ep):
                agg[v][1] += 1
                agg[v][0] += int(bool(e))
            report[f"endpoint_balance_by_{key}"] = {
                k: {"complete": c, "total": t, "frac_complete": round(c / t, 4)}
                for k, (c, t) in sorted(agg.items())
            }

    # --- durations ---------------------------------------------------------
    if sample_durations:
        durations = _durations(ds)
        if durations is not None:
            d = np.asarray(durations, dtype=np.float64)
            over = int((d > CONTEXT_SECONDS).sum())
            report["duration"] = {
                "n": int(d.size),
                "min": float(d.min()),
                "max": float(d.max()),
                "mean": float(d.mean()),
                "median": float(np.median(d)),
                "std": float(d.std()),
                "p05": float(np.percentile(d, 5)),
                "p95": float(np.percentile(d, 95)),
                f"n_over_{CONTEXT_SECONDS:g}s": over,
                f"frac_over_{CONTEXT_SECONDS:g}s": round(over / d.size, 4),
                "note": (
                    "samples over the context window are FRONT-truncated by the "
                    "reference pipeline (last 8 s kept)"
                ),
            }
    return report


def _durations(ds):
    """Read durations without decoding audio, if the storage layer allows it."""
    try:
        import soundfile as sf

        out = []
        for row in ds.cast_column("audio", ds.features["audio"].__class__(decode=False)):
            info = sf.info(row["audio"]["path"]) if row["audio"].get("path") else None
            if info is None:
                return None
            out.append(info.frames / info.samplerate)
        return out
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--from-disk", action="store_true")
    ap.add_argument("--no-durations", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ds = load(args.dataset, args.from_disk, args.split)
    report = audit(ds, sample_durations=not args.no_durations)
    report["source"] = args.dataset
    report["split"] = args.split

    name = args.dataset.rstrip("/").split("/")[-1]
    out = Path(args.out) if args.out else REPO_ROOT / "reports" / f"audit_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, dict)}, indent=2))
    print(f"\nfull report -> {out}")
    if report.get("midfiller_nan_is_source_determined"):
        print(
            "\n[!] midfiller/endfiller annotation is fully determined by source corpus.\n"
            "    The multi-task auxiliary heads (A3) can learn source identity instead of\n"
            "    filler presence. Evaluate A3 on a source-held-out split or the result is unsafe."
        )


if __name__ == "__main__":
    main()
