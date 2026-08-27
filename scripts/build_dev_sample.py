"""
Build the deterministic stratified development sample.

Replaces first-N slicing, which on this corpus would return one TTS generator's
shard and mislead every downstream comparison.

Two stages, because duration is not free
----------------------------------------
Six of the seven stratification dimensions (endpoint_bool, language, synthetic,
dataset, midfiller, endfiller) live in small metadata columns and can be read
from the remote parquet with column projection -- a few MB instead of 41 GB.
Duration cannot: it is a property of the decoded audio, and the audio column is
the 41 GB.

So:

  Stage A  stratify on the six free dimensions, selecting `target x oversample`
           rows, and cache features for those.
  Stage B  durations are now known, so refine to exactly `target` rows with
           duration_bucket added to the stratum key.

Stage A is a proportional stratified sample, so its duration histogram is an
unbiased estimate of the corpus's -- that estimate is what the duration rows of
the report compare against, and it is labelled as an estimate rather than
presented as the corpus truth.

Cost of the default 1.25x oversample: ~40,000 cached rows instead of 32,000,
about 4.9 GB at 8 s context. Pass --oversample-factor 1.0 to skip stage B
entirely and treat duration as verify-only.

The official v3.2-test split is never read by this script.

Usage:
    python -m scripts.build_dev_sample --target 32000 --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from training.sampling import (
    METADATA_DIMS,
    PROTECTED_LANGUAGES,
    CheckThresholds,
    compare,
    distribution,
    duration_bucket,
    filler_annotated,
    sanity_checks,
    stratified_sample,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIMS = ["endpoint_bool", "language", "synthetic", "dataset",
               "duration_bucket", "midfiller", "endfiller", "filler_annotated"]


# --------------------------------------------------------------------------- #
# Stage A: metadata
# --------------------------------------------------------------------------- #

def read_metadata(dataset: str, split: str = "train", allow_full_download: bool = False,
                  backend: str = "parquet", workers: int = 8,
                  cache_dir: str | None = "data/metadata_cache",
                  refresh: bool = False,
                  shard_limit: int | None = None) -> tuple[dict[str, list], dict]:
    """
    Read the seven non-audio columns. No audio is ever fetched.

    Delegates to training/metadata_reader.py, which reads shards in parallel with
    Arrow's `pre_buffer` coalescing and prints per-shard progress. The previous
    implementation used a single `pyarrow.dataset(...).to_table()` call, which
    issues one range request per column chunk per row group -- ~10,000 serialized
    HTTPS requests for this corpus, roughly 25 minutes, inside one blocking C++
    call with no progress output. See scripts/diagnose_parquet_reads.py for the
    measurement.
    """
    from training.metadata_reader import METADATA_COLUMNS, read_metadata as _read

    try:
        return _read(dataset, split=split, columns=METADATA_COLUMNS, backend=backend,
                     workers=workers, cache_dir=cache_dir, refresh=refresh,
                     shard_limit=shard_limit)
    except Exception as e:
        if isinstance(e, (SystemExit, RuntimeError)):
            raise
        print(f"[meta] {backend} backend failed ({type(e).__name__}: {e})")
        if not allow_full_download:
            raise SystemExit(
                "Metadata read failed and the full-corpus fallback is disabled.\n"
                "Options, cheapest first:\n"
                "  --metadata-backend rows-api   (dataset viewer server; no parquet access needed)\n"
                "  --metadata-backend duckdb     (needs `pip install duckdb`)\n"
                "  --allow-full-download         (~41 GB download + a similar Arrow copy)\n"
                "Check authentication first: `huggingface-cli login`."
            )
        print("[meta] falling back to datasets.load_dataset -- downloading the full corpus")
        from datasets import load_dataset

        from training.metadata_reader import METADATA_COLUMNS as cols

        ds = load_dataset(dataset)[split]
        keep = [c for c in cols if c in ds.column_names]
        view = ds.select_columns(keep)
        return {c: view[c] for c in keep}, {"backend": "load_dataset-fallback"}


def build_columns(meta: dict[str, list], durations: list | None = None) -> dict[str, list]:
    """Normalise metadata into the columns the report and stratifier consume."""
    n = len(meta["id"])
    cols = {
        "id": meta["id"],
        "language": meta["language"],
        "dataset": meta["dataset"],
        "endpoint_bool": [bool(v) for v in meta["endpoint_bool"]],
        "midfiller": meta["midfiller"],
        "endfiller": meta["endfiller"],
        "synthetic": [bool(v) for v in meta["synthetic"]],
    }
    cols["filler_annotated"] = [
        filler_annotated(m, e) for m, e in zip(cols["midfiller"], cols["endfiller"])
    ]
    cols["duration_bucket"] = (
        [duration_bucket(d) for d in durations] if durations is not None else ["unknown"] * n
    )
    return cols


def stratum_keys(cols: dict[str, list], dims: list[str]) -> list[tuple]:
    return list(zip(*[[str(v) for v in cols[d]] for d in dims]))


def subset(cols: dict[str, list], idx: np.ndarray) -> dict[str, list]:
    return {k: [v[i] for i in idx] for k, v in cols.items()}


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def write_report(
    out_dir: Path,
    cmp_table: dict,
    checks: dict,
    meta_block: dict,
    duration_is_estimate: bool,
) -> None:
    def table(dim: str, note: str = "") -> str:
        rows = cmp_table.get(dim, [])
        if not rows:
            return f"_no data for `{dim}`_\n"
        head = (
            f"| value | full n | full % | dev n | dev % | Δ pp | rel Δ |\n"
            f"|---|---:|---:|---:|---:|---:|---:|\n"
        )
        body = "\n".join(
            f"| `{r['value']}` | {r['full_n']:,} | {100 * r['full_frac']:.2f}% | "
            f"{r['dev_n']:,} | {100 * r['dev_frac']:.2f}% | {r['abs_deviation_pp']:+.2f} | "
            + (f"{r['rel_deviation']:+.1%} |" if r["rel_deviation"] is not None else "— |")
            for r in rows
        )
        return (note + "\n\n" if note else "") + head + body + "\n"

    status = "**PASSED**" if checks["passed"] else "**FAILED**"
    fail_lines = "\n".join(f"- `{f['check']}` — {f['message']}" for f in checks["failures"]) or "_none_"
    warn_lines = "\n".join(f"- `{w['check']}` — {w['message']}" for w in checks["warnings"]) or "_none_"

    floor = meta_block.get("floor_info", {})
    if floor.get("bound"):
        floor_note = (
            "**A protected-language floor bound.** The language distribution is therefore "
            "no longer strictly proportional:\n\n"
            + "\n".join(
                f"- `{k}`: proportional {v['proportional']:,} → raised to {v['raised_to']:,} "
                f"(of {v['available']:,} available)"
                for k, v in floor["bound"].items()
            )
            + f"\n\n{floor.get('rows_moved', 0):,} rows were reclaimed from the largest unprotected strata."
        )
    else:
        floor_note = (
            "No protected-language floor bound — every protected language's proportional "
            "share already exceeded its floor, so the language distribution is untouched."
        )

    dur_note = (
        "> The `full` column here is estimated from the stage-A proportional sample "
        f"({meta_block.get('stage_a_n', 0):,} rows), not from all "
        f"{meta_block.get('population', 0):,} rows. Duration requires decoding audio, and the "
        "audio column is the 41 GB. A proportional stratified sample gives an unbiased "
        "estimate of any marginal, so this is a sound comparison — but it is an estimate."
        if duration_is_estimate
        else "> Duration was not stratified (oversample factor 1.0); these figures are verify-only."
    )

    smoke_banner = (
        "\n> # PIPELINE SMOKE ONLY — NOT FOR BENCHMARKING\n>\n"
        "> This sample exists to verify that the pipeline runs end to end:\n"
        "> HF streaming → AudioDecoder → preprocessing → cache → Whisper → GPU\n"
        "> training → validation → artifact writing.\n>\n"
        "> It makes **no representativeness claim**. Protected-language floors and\n"
        "> stage-B duration refinement are both disabled, and the population is one\n"
        "> parquet shard. No metric computed from it may appear in any results\n"
        "> table, ablation, or comparison.\n"
        if meta_block.get("smoke") else ""
    )

    shard_warning = (
        "\n> **SHARD-LIMITED SAMPLE.** Drawn from the first "
        f"{meta_block.get('shard_limit')} of 83 parquet shards, not the whole corpus. "
        "The shards are written per source, so this population is **not** "
        "corpus-representative and no metric computed on it belongs in any results "
        "table. It exists to exercise the pipeline.\n"
        if meta_block.get("shard_limit") else ""
    )

    md = f"""# Development sample — sampling report
{smoke_banner}{shard_warning}

Generated by `scripts/build_dev_sample.py`. Deterministic: the sample depends only
on the set of row ids and the seed, not on shard order or RNG implementation.

## Sanity checks: {status}

{checks['n_failures']} failure(s), {checks['n_warnings']} warning(s).

**Failures**

{fail_lines}

**Warnings**

{warn_lines}

Thresholds applied:

```json
{json.dumps(checks['thresholds'], indent=2)}
```

## Method

| | |
|---|---|
| source | `{meta_block.get('dataset')}` (split `{meta_block.get('split')}`) |
| population | {meta_block.get('population', 0):,} rows |
| target | {meta_block.get('target', 0):,} rows |
| selected | {meta_block.get('selected', 0):,} rows |
| seed | {meta_block.get('seed')} |
| oversample factor | {meta_block.get('oversample_factor')} |
| stage A (metadata strata) | {meta_block.get('stage_a_n', 0):,} rows, {meta_block.get('stage_a_strata', 0):,} strata |
| stage B (+ duration) | {meta_block.get('stage_b_strata', 'n/a')} strata |
| stage A dimensions | {', '.join(METADATA_DIMS)} |
| stage B dimensions | {', '.join(list(METADATA_DIMS) + ['duration_bucket']) if duration_is_estimate else 'n/a'} |
| protected languages | {', '.join(PROTECTED_LANGUAGES)} |
| official test touched | **no** |
| shard limit | {meta_block.get('shard_limit') or 'none (full corpus)'} |
| mode | {'SMOKE (not for benchmarking)' if meta_block.get('smoke') else 'development'} |
| protected floors | {'disabled (smoke)' if meta_block.get('smoke') else ', '.join(PROTECTED_LANGUAGES)} |
| stage B refinement | {'disabled (smoke)' if meta_block.get('smoke') else ('enabled' if duration_is_estimate else 'not run')} |

Allocation is largest-remainder (Hamilton) proportional across the joint strata,
so the sample reproduces the *joint* distribution rather than each marginal
independently. Within a stratum, rows are ordered by `sha1(seed:id)` and the
first k taken — deterministic and independent of input order.

{floor_note}

## Distributions

### endpoint_bool

{table('endpoint_bool')}
### language

{table('language')}
### synthetic

{table('synthetic')}
### dataset (source corpus)

{table('dataset')}
### duration bucket

{dur_note}

{table('duration_bucket')}
### midfiller

{table('midfiller')}
### endfiller

{table('endfiller')}
### filler annotation availability

Stratified explicitly. Filler labels are missing on the same ~21% of rows in both
splits, and that mask is a property of the source corpus — so losing those rows
would change what the multi-task experiment (A3) is able to test at all.

{table('filler_annotated')}
## Files

- `dev_manifest.csv` — one row per selected sample: original `id`, stratum, stage, cache index
- `full_distribution.json` — corpus distributions
- `dev_distribution.json` — sample distributions
- `sampling_report.md` — this file
"""
    (out_dir / "sampling_report.md").write_text(md)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="pipecat-ai/smart-turn-data-v3.2-train")
    ap.add_argument("--split", default="train")
    ap.add_argument("--target", type=int, default=32000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--oversample-factor", type=float, default=1.25,
                    help="1.0 skips stage B and treats duration as verify-only")
    ap.add_argument("--context-seconds", type=float, default=8.0)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default="results/dev_sampling")
    ap.add_argument("--metadata-json", default=None,
                    help="pre-read metadata JSON; skips the network read (used by tests)")
    ap.add_argument("--skip-cache", action="store_true",
                    help="stage A only: write the manifest, do not build features")
    ap.add_argument("--protected-floor", type=int, default=800)
    ap.add_argument("--streaming", dest="streaming", action="store_true", default=True,
                    help="stream the corpus when building features (default; Colab-safe)")
    ap.add_argument("--no-streaming", dest="streaming", action="store_false",
                    help="download the full corpus instead -- needs ~85 GB of disk")
    ap.add_argument("--allow-full-download", action="store_true",
                    help="permit the metadata fallback to download the whole corpus")
    ap.add_argument("--metadata-backend", choices=["parquet", "duckdb", "rows-api"],
                    default="parquet")
    ap.add_argument("--metadata-workers", type=int, default=8,
                    help="parallel shard readers; raise for more throughput, lower if rate-limited")
    ap.add_argument("--metadata-cache", default="data/metadata_cache",
                    help="metadata is immutable, so it is read once and reused")
    ap.add_argument("--no-metadata-cache", action="store_true")
    ap.add_argument("--refresh-metadata", action="store_true",
                    help="ignore the cache and re-read from the Hub")
    ap.add_argument("--smoke", action="store_true",
                    help="pipeline smoke mode: no protected-language floors, no stage-B "
                         "duration refinement, report stamped NOT FOR BENCHMARKING. The "
                         "sample verifies plumbing only and makes no representativeness claim.")
    ap.add_argument("--shard-limit", type=int, default=None,
                    help="sample within the first N parquet shards only. Used by the smoke "
                         "path: streaming to find scattered ids walks the whole 41 GB corpus, "
                         "so a smoke run reads one shard instead. NOT corpus-representative.")
    ap.add_argument("--benchmark-shards", type=int, nargs="*", default=None,
                    help="time reads over this many shards and exit, e.g. --benchmark-shards 1 5 10")
    ap.add_argument("--allow-failed-checks", action="store_true",
                    help="write reports and exit 0 even if sanity checks fail (inspection only)")
    args = ap.parse_args()

    if args.benchmark_shards is not None:
        from training.metadata_reader import benchmark_shards

        counts = args.benchmark_shards or [1, 5, 10]
        summary = benchmark_shards(args.dataset, counts, workers=args.metadata_workers)
        out = REPO_ROOT / args.out
        out.mkdir(parents=True, exist_ok=True)
        (out / "metadata_benchmark.json").write_text(json.dumps(summary, indent=2))
        print(f"\nbenchmark -> {out / 'metadata_benchmark.json'}")
        return

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = REPO_ROOT / (args.cache_dir or f"data/cache/dev_ctx{args.context_seconds:g}")

    # ---- metadata ---------------------------------------------------------
    if args.metadata_json:
        meta = json.loads(Path(args.metadata_json).read_text())
        meta_timing = {"backend": "local-json", "rows": len(meta["id"])}
        print(f"[meta] loaded {len(meta['id']):,} rows from {args.metadata_json}")
    else:
        meta, meta_timing = read_metadata(
            args.dataset, args.split, args.allow_full_download,
            backend=args.metadata_backend, workers=args.metadata_workers,
            cache_dir=(None if args.no_metadata_cache else args.metadata_cache),
            refresh=args.refresh_metadata, shard_limit=args.shard_limit,
        )

    full_cols = build_columns(meta)
    population = len(full_cols["id"])
    full_dist = distribution(full_cols, REPORT_DIMS)
    (out_dir / "full_distribution.json").write_text(json.dumps(full_dist, indent=2))

    # ---- stage A ----------------------------------------------------------
    # Smoke mode forces oversample 1.0 (no stage B) and drops the floors.
    #
    # Both are necessary. Observed failure at smoke scale: a 2,460-row shard
    # population, a 1,875-row draw, and an 800-row floor on each of three
    # protected languages -- 2,400 rows of protection demanded from a 1,875-row
    # sample. The floors bound, reclaimed from everything else, and produced
    # hin/mar/ben = 800 each with English at 17, plus endpoint/synthetic/filler
    # distortion that stage B then compounded. A smoke sample has no statistical
    # job, so it needs neither mechanism.
    oversample = 1.0 if args.smoke else args.oversample_factor
    stage_a_target = min(population, int(round(args.target * max(oversample, 1.0))))
    floors = None if args.smoke else {lang: args.protected_floor for lang in PROTECTED_LANGUAGES}
    if args.smoke:
        print("[smoke] PIPELINE SMOKE MODE: no protected floors, no stage-B refinement")
    keys_a = stratum_keys(full_cols, list(METADATA_DIMS))

    print(f"[stage A] stratifying {population:,} rows on {list(METADATA_DIMS)} "
          f"-> {stage_a_target:,} rows")
    res_a = stratified_sample(
        full_cols["id"], keys_a, stage_a_target, args.seed, floors,
        language_of_stratum=lambda k: k[1],
    )
    print(f"[stage A] {res_a.diagnostics['strata_used']:,}/{res_a.n_strata:,} strata used, "
          f"{len(res_a.indices):,} rows selected")
    if res_a.floor_info.get("bound"):
        print(f"[stage A] protected floor BOUND for {list(res_a.floor_info['bound'])}")

    cols_a = subset(full_cols, res_a.indices)

    if args.smoke:
        # No headroom was drawn, so there is nothing to refine; the cache is still
        # built, because exercising the cache path is the point of a smoke run.
        pass

    if args.skip_cache:
        # Report-only mode: no features are built, so there is no cache to index
        # into and duration cannot be considered at all.
        final_idx_in_a = np.arange(len(res_a.indices))
        durations = None
        stage_b_strata = None
        duration_is_estimate = False
        cache_built = False
    else:
        cache_built = True
        # ---- build features for the stage-A rows --------------------------
        selected_ids = set(cols_a["id"])
        est_gb = len(selected_ids) * 80 * int(args.context_seconds * 100) * 2 / 1024 ** 3
        print(f"[cache] extracting {len(selected_ids):,} selected rows at "
              f"{args.context_seconds}s (~{est_gb:.1f} GB feature cache)")

        from training.preflight import feature_cache_gb, require_space

        require_space(feature_cache_gb(len(selected_ids), args.context_seconds),
                      path=REPO_ROOT, what=f"feature cache for {len(selected_ids):,} rows")

        if args.shard_limit:
            from training.metadata_reader import shard_names
            from training.data import build_cache_from_shards

            shards = shard_names(args.dataset)[: args.shard_limit]
            print(f"[cache] shard-bounded mode: streaming {len(shards)} shard(s) "
                  f"(full streaming would walk all 41 GB to find scattered ids)")
            build_cache_from_shards(args.dataset, shards, cache_dir, selected_ids,
                                    context_seconds=args.context_seconds)
        elif args.streaming:
            # Streams the corpus without storing it. load_dataset would download
            # 41.4 GB of parquet and then write a comparable Arrow copy -- more
            # disk than a Colab GPU runtime has, for a job whose output is a few GB.
            from training.data import build_cache_streaming

            print("[cache] streaming mode: corpus is never written to disk")
            build_cache_streaming(
                args.dataset, args.split, cache_dir, selected_ids,
                context_seconds=args.context_seconds, expected=len(selected_ids),
            )
        else:
            from datasets import load_dataset

            from training.data import build_cache

            print("[cache] WARNING: non-streaming mode downloads the full corpus "
                  "(~41 GB parquet + a similar Arrow copy). Prefer --streaming on Colab.")
            ds = load_dataset(args.dataset)[args.split]
            ds = ds.filter(lambda r: r["id"] in selected_ids, desc="selecting dev rows")
            print(f"[cache] {len(ds):,} rows matched")
            build_cache(ds, cache_dir, context_seconds=args.context_seconds)

        from training.data import CachedTurnDataset

        cached = CachedTurnDataset(cache_dir)
        cache_ids = cached.column("id")
        durations = cached.column("duration")

        # Re-derive columns in *cache order*: build_cache does not preserve the
        # stage-A ordering, and every index written to the manifest must point at
        # the right cache row.
        by_id = {i: k for k, i in enumerate(cols_a["id"])}
        order = [by_id[i] for i in cache_ids]
        cols_a = {k: [v[j] for j in order] for k, v in cols_a.items()}
        cols_a["duration"] = durations
        cols_a["duration_bucket"] = [duration_bucket(d) for d in durations]

        if oversample <= 1.0:
            # No headroom to refine with: stage A already selected exactly the
            # target, so duration is verify-only rather than controlled.
            final_idx_in_a = np.arange(len(cols_a["id"]))
            stage_b_strata = None
            duration_is_estimate = False
            print("[stage B] skipped (oversample factor 1.0); duration is verify-only")
        else:
            # ---- stage B: refine with duration ----------------------------
            keys_b = stratum_keys(cols_a, list(METADATA_DIMS) + ["duration_bucket"])
            print(f"[stage B] refining {len(cols_a['id']):,} -> {args.target:,} rows with duration_bucket")
            res_b = stratified_sample(
                cols_a["id"], keys_b, args.target, args.seed, floors,
                language_of_stratum=lambda k: k[1],
            )
            final_idx_in_a = res_b.indices
            stage_b_strata = res_b.n_strata
            duration_is_estimate = True
            print(f"[stage B] {res_b.diagnostics['strata_used']:,}/{res_b.n_strata:,} strata used, "
                  f"{len(final_idx_in_a):,} rows selected")

    dev_cols = subset(cols_a, np.asarray(final_idx_in_a))

    # ---- distributions + comparison --------------------------------------
    dev_dist = distribution(dev_cols, REPORT_DIMS)
    (out_dir / "dev_distribution.json").write_text(json.dumps(dev_dist, indent=2))

    # Duration's reference is the stage-A sample, not the corpus (see module docstring).
    reference = dict(full_dist)
    if duration_is_estimate:
        reference["duration_bucket"] = distribution(cols_a, ["duration_bucket"])["duration_bucket"]
    else:
        reference.pop("duration_bucket", None)
        dev_dist_for_cmp = dict(dev_dist)
        dev_dist_for_cmp.pop("duration_bucket", None)

    cmp_table = compare(reference, dev_dist, REPORT_DIMS)
    checks = sanity_checks(cmp_table, CheckThresholds())

    # ---- manifest ---------------------------------------------------------
    import pandas as pd

    manifest = pd.DataFrame(
        {
            "id": dev_cols["id"],
            # Row position in the feature cache. In skip-cache mode there is no
            # cache, so it is -1 rather than a number that looks usable.
            "cache_index": (list(np.asarray(final_idx_in_a)) if cache_built
                            else [-1] * len(dev_cols["id"])),
            "language": dev_cols["language"],
            "dataset": dev_cols["dataset"],
            "endpoint_bool": dev_cols["endpoint_bool"],
            "synthetic": dev_cols["synthetic"],
            "midfiller": dev_cols["midfiller"],
            "endfiller": dev_cols["endfiller"],
            "filler_annotated": dev_cols["filler_annotated"],
            "duration_s": dev_cols.get("duration", [None] * len(dev_cols["id"])),
            "duration_bucket": dev_cols["duration_bucket"],
            "stage": "B" if duration_is_estimate else "A",
            "seed": args.seed,
        }
    )
    manifest.to_csv(out_dir / "dev_manifest.csv", index=False)

    meta_block = {
        "dataset": args.dataset,
        "split": args.split,
        "population": population,
        "target": args.target,
        "selected": len(manifest),
        "seed": args.seed,
        "oversample_factor": oversample,
        "stage_a_n": len(res_a.indices),
        "stage_a_strata": res_a.n_strata,
        "stage_b_strata": stage_b_strata,
        "floor_info": res_a.floor_info,
        "cache_dir": str(cache_dir) if cache_built else None,
        "context_seconds": args.context_seconds,
        "official_test_touched": False,
        "metadata_read": meta_timing,
        "shard_limit": args.shard_limit,
        "smoke": args.smoke,
        "oversample_applied": oversample,
        "protected_floors": floors,
    }
    (out_dir / "sampling_meta.json").write_text(json.dumps(meta_block, indent=2, default=str))
    write_report(out_dir, cmp_table, checks, meta_block, duration_is_estimate)

    # ---- verdict ----------------------------------------------------------
    print(f"\n=== sampling report -> {out_dir} ===")
    print(f"selected {len(manifest):,} of {population:,} rows (seed {args.seed})")
    for dim in ("endpoint_bool", "synthetic", "filler_annotated"):
        rows = cmp_table.get(dim, [])
        worst = max(rows, key=lambda r: abs(r["abs_deviation_pp"]), default=None)
        if worst:
            print(f"  {dim:<18} worst deviation {worst['abs_deviation_pp']:+.2f} pp ({worst['value']})")
    for lang in PROTECTED_LANGUAGES:
        row = next((r for r in cmp_table.get("language", []) if r["value"] == lang), None)
        if row:
            print(f"  {lang:<18} {row['dev_n']:,} rows ({100 * row['dev_frac']:.2f}% vs "
                  f"{100 * row['full_frac']:.2f}% in corpus)")

    if args.smoke:
        print("\n*** PIPELINE SMOKE ONLY — NOT FOR BENCHMARKING ***")
    if checks["passed"]:
        print("\nSANITY CHECKS PASSED")
    else:
        print(f"\nSANITY CHECKS FAILED ({checks['n_failures']}):")
        for f in checks["failures"]:
            print(f"  - [{f['check']}] {f['message']}")
        if not args.allow_failed_checks:
            print("\nRefusing to proceed. A skewed dev sample invalidates every comparison "
                  "built on it. Fix the sampling or raise --target, then re-run.")
            sys.exit(1)


if __name__ == "__main__":
    main()
