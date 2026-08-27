"""
A1 — one command: cache -> split -> train -> validate -> artifacts.

This is the real-data baseline run. It is deliberately a *reproduction*, not an
improvement: the reference architecture, the reference training recipe, the
reference random split, and the reference 0.5 threshold. Its job is to be
trustworthy, not good.

Scales
------
    --scale smoke   1,500 examples   proves the real-data path works end to end
    --scale dev    32,000 examples   the development baseline everything is compared against
    --scale full  270,946 examples   never launched automatically

Run smoke first. Only run dev if smoke produces a complete artifact tree. The
full run is printed as a command at the end and must be launched deliberately.

Idempotence: an existing feature cache is reused, never rebuilt. Delete the cache
directory to force a rebuild.

Discipline enforced here
------------------------
  * Evaluation is on the validation split only. The official v3.2-test split is
    never loaded by this script.
  * The threshold is fixed at the reference default of 0.5 and is NOT tuned.
    Choosing an operating point is a later experiment, fitted on validation.
  * Continuous probabilities are saved for every validation sample.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

SCALES = {
    "smoke": {"target": 1500, "num_epochs": 2, "eval_every": 25, "log_every": 10, "oversample": 1.25},
    "dev": {"target": 32000, "num_epochs": 4, "eval_every": 200, "log_every": 50, "oversample": 1.25},
    "full": {"target": None, "num_epochs": 4, "eval_every": 500, "log_every": 100, "oversample": 1.0},
}


def _derive_population(cache_dir: Path, manifest_ids: list[str]) -> tuple:
    """
    Map manifest ids to cache row indices.

    The manifest's `id` column is the contract, not `cache_index`. A manifest
    produced with --skip-cache has no cache to index into, and the cache builder
    does not preserve manifest ordering anyway. Deriving the mapping here means a
    preview manifest is directly reusable, and it is checked rather than assumed.
    """
    meta = json.loads((cache_dir / "meta.json").read_text())
    cache_ids = meta["columns"]["id"]
    pos = {cid: i for i, cid in enumerate(cache_ids)}

    population, missing = [], []
    for mid in manifest_ids:
        if mid in pos:
            population.append(pos[mid])
        else:
            missing.append(mid)
    return np.asarray(sorted(population), dtype=np.int64), missing, meta


def ensure_dev_sample(dataset: str, split: str, sample_dir: Path, cache_dir: Path,
                      target: int, seed: int, oversample: float, context_seconds: float,
                      shard_limit: int | None = None, smoke: bool = False) -> dict:
    """
    Build (or reuse) the deterministic stratified development sample.

    Never first-N. The corpus ships as 83 parquet shards written per source, so a
    positional slice would return one TTS generator's output and every metric
    computed on it would describe that shard rather than the corpus.

    An existing manifest in `sample_dir` is reused read-only -- including one
    produced with --skip-cache, whose `cache_index` column is -1. Only the ids
    matter; the mapping into the cache is derived after the cache is built.
    """
    import subprocess
    import sys

    import pandas as pd

    manifest = sample_dir / "dev_manifest.csv"
    cache_meta = cache_dir / "meta.json"

    if manifest.exists() and cache_meta.exists():
        print(f"[sample] reusing manifest and cache: {manifest}")
    elif manifest.exists():
        # Manifest exists but no features yet -- the common case for a --skip-cache
        # preview. Build the cache for exactly those ids; do not re-sample.
        ids = pd.read_csv(manifest)["id"].astype(str).tolist()
        print(f"[sample] reusing existing manifest {manifest} ({len(ids):,} ids); "
              f"building features only -- the manifest is not modified")
        _build_cache_for_ids(dataset, split, cache_dir, ids, context_seconds, shard_limit)
    else:
        cmd = [
            sys.executable, "-m", "scripts.build_dev_sample",
            "--dataset", dataset, "--split", split,
            "--target", str(target), "--seed", str(seed),
            "--oversample-factor", str(oversample),
            "--context-seconds", str(context_seconds),
            "--cache-dir", str(cache_dir.relative_to(REPO_ROOT)),
            "--out", str(sample_dir.relative_to(REPO_ROOT)),
        ]
        if shard_limit:
            cmd += ["--shard-limit", str(shard_limit)]
        if smoke:
            cmd += ["--smoke"]
        print("[sample]", " ".join(cmd[2:]))
        import os as _os

        rc = subprocess.run(cmd, cwd=REPO_ROOT, env={**_os.environ, "PYTHONPATH": "."}).returncode
        if rc != 0:
            raise SystemExit(
                f"dev sampling failed (exit {rc}). See {sample_dir}/sampling_report.md -- "
                "a skewed dev sample would invalidate every comparison built on it."
            )

    df = pd.read_csv(manifest)
    population, missing, meta = _derive_population(cache_dir, df["id"].astype(str).tolist())

    if missing:
        raise SystemExit(
            f"{len(missing):,} of {len(df):,} manifest ids are absent from the feature cache "
            f"at {cache_dir} (first few: {missing[:3]}).\n"
            "Refusing to train on a population that cannot be traced back to the manifest. "
            "Delete the cache directory and re-run to rebuild it from this manifest."
        )

    pop_file = cache_dir / "dev_population.npy"
    np.save(pop_file, population)
    print(f"[sample] population = {len(population):,} rows, every manifest id resolved "
          f"to a cache row")

    sampling_meta = {}
    meta_file = sample_dir / "sampling_meta.json"
    if meta_file.exists():
        sampling_meta = json.loads(meta_file.read_text())

    durations = [d for d in meta["columns"].get("duration", []) if d]
    size_bytes = sum(f.stat().st_size for f in cache_dir.iterdir() if f.is_file())
    return {
        "dataset": dataset,
        "split": split,
        "cache_dir": str(cache_dir),
        "sample_dir": str(sample_dir),
        "manifest": str(manifest),
        "population_file": str(pop_file.relative_to(REPO_ROOT)),
        "context_seconds": meta["context_seconds"],
        "n_cached": meta["n"],
        "n_sampled": len(population),
        "sampling": sampling_meta,
        "shard_limit": shard_limit,
        "smoke": smoke,
        "audio_hours": round(sum(durations) / 3600, 3) if durations else None,
        "cache_size_gb": round(size_bytes / 1024 ** 3, 3),
        "languages": None,
    }


def _build_cache_for_ids(dataset: str, split: str, cache_dir: Path, ids: list[str],
                         context_seconds: float, shard_limit: int | None) -> None:
    """Materialise features for exactly `ids`, choosing the cheaper access mode."""
    from training.preflight import feature_cache_gb, require_space

    require_space(feature_cache_gb(len(ids), context_seconds), path=REPO_ROOT,
                  what=f"feature cache for {len(ids):,} rows")

    if shard_limit:
        from training.data import build_cache_from_shards
        from training.metadata_reader import shard_names

        shards = shard_names(dataset)[:shard_limit]
        print(f"[cache] shard-bounded: {len(shards)} shard(s), streaming=True")
        build_cache_from_shards(dataset, shards, cache_dir, set(ids),
                                context_seconds=context_seconds)
    else:
        from training.data import build_cache_streaming

        print(f"[cache] streaming=True, selecting {len(ids):,} ids -- the corpus is "
              f"never written to disk")
        build_cache_streaming(dataset, split, cache_dir, set(ids),
                              context_seconds=context_seconds, expected=len(ids))


def ensure_full_cache(dataset: str, split: str, cache_dir: Path, context_seconds: float,
                      streaming: bool = True) -> dict:
    """
    Full-corpus cache: no sampling, every row. Used only by --scale full.

    Streams by default. `load_dataset` would put 41.4 GB of parquet plus a
    comparable Arrow copy on disk *in addition* to the 33 GB feature cache -- over
    110 GB for a job whose output is the 33 GB. Streaming keeps peak disk at the
    cache alone.
    """
    meta_path = cache_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"[cache] reusing {cache_dir}  n={meta['n']:,}")
    elif streaming:
        from training.data import build_cache_streaming

        print(f"[cache] streaming full corpus into {cache_dir} -- ~33 GB at 8 s context")
        # No id filter: keep everything. The streaming builder needs an explicit
        # row count because a stream has no len().
        from datasets import load_dataset

        ids = [r["id"] for r in load_dataset(dataset, split=split, streaming=True)]
        print(f"[cache] {len(ids):,} ids enumerated; extracting features")
        build_cache_streaming(dataset, split, cache_dir, set(ids),
                              context_seconds=context_seconds, expected=len(ids))
        meta = json.loads(meta_path.read_text())
    else:
        from datasets import load_dataset

        from training.data import build_cache

        print(f"[cache] building full cache at {cache_dir} -- ~33 GB cache plus ~85 GB of "
              "downloaded corpus. Prefer streaming.")
        ds = load_dataset(dataset)[split]
        build_cache(ds, cache_dir, context_seconds)
        meta = json.loads(meta_path.read_text())

    durations = [d for d in meta["columns"].get("duration", []) if d]
    size_bytes = sum(f.stat().st_size for f in cache_dir.iterdir() if f.is_file())
    return {
        "dataset": dataset, "split": split, "cache_dir": str(cache_dir),
        "sample_dir": None, "population_file": "",
        "context_seconds": meta["context_seconds"],
        "n_cached": meta["n"], "n_sampled": meta["n"],
        "sampling": {"strategy": "none (full corpus)"},
        "audio_hours": round(sum(durations) / 3600, 3) if durations else None,
        "cache_size_gb": round(size_bytes / 1024 ** 3, 3),
        "languages": None,
    }


def verify_schema(dataset: str, split: str) -> dict:
    """
    Confirm the schema and that audio actually decodes -- WITHOUT materialising
    the corpus.

    The previous implementation used

        load_dataset(dataset, split=f"{split}[:1]")

    which reads as "give me one row" but is not lazy: `datasets` runs the full
    `download_and_prepare` first and slices afterwards. On this corpus that is 83
    parquet shards (41.4 GB) plus an Arrow copy of comparable size. It died with
    ENOSPC 68% through the Arrow conversion, 15 minutes in.

    Streaming reads the first row group of the first shard and stops. `ds.features`
    comes from the parquet schema and costs nothing beyond that.
    """
    from datasets import load_dataset

    from training.audio_compat import audio_info

    print(f"[schema] streaming={True} -- reading one row, not the corpus")
    ds = load_dataset(dataset, split=split, streaming=True)
    features = ds.features or {}
    row = next(iter(ds))

    required = {"audio", "endpoint_bool", "language", "dataset", "synthetic",
                "midfiller", "endfiller"}
    present = set(row)
    missing = required - present
    report = {
        "streaming": True,
        "columns": sorted(present),
        "required_missing": sorted(missing),
        "features": {k: str(v) for k, v in features.items()},
        "audio": audio_info(row["audio"]),
        "spoken_text_present": "spoken_text" in present,
        "spoken_text_first_value": row.get("spoken_text"),
    }
    if missing:
        raise SystemExit(f"dataset schema mismatch: missing columns {sorted(missing)}")

    a = report["audio"]
    print(f"[schema] ok -- {len(present)} columns, audio via {a['api']} "
          f"@ {a['sampling_rate']} Hz ({a['duration_s']}s first row), "
          f"spoken_text={report['spoken_text_first_value']!r}")
    return report


def measure_latency(model, context_seconds: float, device: torch.device,
                    runs: int = 60, warmup: int = 10) -> dict:
    """Batch-1 forward latency of the trained model, on the training device and on CPU."""
    from models.backbone import N_MELS

    out = {}
    n_frames = int(round(context_seconds * 100))
    for dev_name in {str(device), "cpu"}:
        dev = torch.device(dev_name)
        m = model.to(dev).eval()
        x = torch.randn(1, N_MELS, n_frames, device=dev)
        with torch.no_grad():
            for _ in range(warmup):
                m(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                m(x)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
        a = np.asarray(times) * 1000
        out[dev_name] = {
            "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)),
            "mean_ms": float(a.mean()),
            "runs": runs,
        }
    model.to(device)
    return out


def parse_training_log(log_path: Path) -> list[dict]:
    """Flatten the JSONL run log into rows suitable for training_log.csv."""
    if not log_path.exists():
        return []
    rows = []
    for line in log_path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("event") == "train":
            rows.append({"event": "train", "step": r.get("step"), "epoch": r.get("epoch"),
                         "lr": r.get("lr"), "loss_total": r.get("total", r.get("endpoint")),
                         "loss_endpoint": r.get("endpoint"), "wall_time": r.get("wall_time")})
        elif r.get("event") == "eval":
            m = r.get("metrics", {})
            rows.append({
                "event": "eval", "step": r.get("step"),
                "val_loss": m.get("loss"), "val_f1": m.get("f1"),
                "val_accuracy": (m.get("accuracy") or {}).get("value"),
                "val_precision": m.get("precision"), "val_recall": m.get("recall"),
                "val_false_interruption_rate": (m.get("false_interruption_rate") or {}).get("value"),
                "wall_time": r.get("wall_time"),
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", choices=list(SCALES), default="smoke")
    ap.add_argument("--dataset", default="pipecat-ai/smart-turn-data-v3.2-train")
    ap.add_argument("--split", default="train")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--sample-dir", default=None,
                    help="reuse an existing manifest directory, e.g. results/dev_sampling_50k")
    ap.add_argument("--shard-limit", type=int, default=None,
                    help="restrict sampling to the first N shards (default: 1 for smoke)")
    ap.add_argument("--target", type=int, default=None,
                    help="override the scale preset's sample size (e.g. --target 50000)")
    ap.add_argument("--oversample-factor", type=float, default=None)
    ap.add_argument("--context-seconds", type=float, default=8.0)
    ap.add_argument("--languages", nargs="+", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--learning-rate", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="reference default; A1 does NOT tune this")
    ap.add_argument("--skip-schema-check", action="store_true")
    args = ap.parse_args()

    scale = dict(SCALES[args.scale])
    # Smoke reads one shard rather than streaming the whole corpus to find
    # scattered ids -- see training/data.build_cache_from_shards.
    shard_limit = args.shard_limit if args.shard_limit is not None else (
        1 if args.scale == "smoke" else None)
    if args.target is not None:
        if args.scale == "full":
            raise SystemExit("--target is meaningless with --scale full (it uses the whole corpus)")
        scale["target"] = args.target
    if args.oversample_factor is not None:
        scale["oversample"] = args.oversample_factor
    run_name = args.run_name or f"a1_reference_{args.scale}"
    # Cache and sample dirs are keyed on the target: without this, a --target 50000
    # run would silently reuse a 32,000-row cache built by an earlier invocation.
    tag = args.scale if args.target is None else f"{args.scale}{args.target // 1000}k"
    cache_dir = REPO_ROOT / (args.cache_dir or f"data/cache/a1_{tag}_ctx{args.context_seconds:g}")
    sample_dir = REPO_ROOT / (args.sample_dir or f"results/dev_sampling_{tag}")
    results_dir = REPO_ROOT / args.results_dir / run_name

    from training.preflight import disk_report

    print(f"=== A1 reference reproduction — scale={args.scale} run={run_name} ===")
    d = disk_report(REPO_ROOT)
    print(f"[disk] {d['free_gb']:.1f} GB free of {d['total_gb']:.1f} GB")
    print(f"[mode] streaming=True  shard_limit={shard_limit}  "
          f"cache={cache_dir.relative_to(REPO_ROOT)}  sample={sample_dir.relative_to(REPO_ROOT)}")

    schema = None
    if not args.skip_schema_check and not (cache_dir / "meta.json").exists():
        schema = verify_schema(args.dataset, args.split)

    if args.scale == "full":
        manifest = ensure_full_cache(args.dataset, args.split, cache_dir, args.context_seconds)
    else:
        manifest = ensure_dev_sample(
            args.dataset, args.split, sample_dir, cache_dir,
            scale["target"], args.seed, scale["oversample"], args.context_seconds,
            shard_limit=shard_limit, smoke=(args.scale == "smoke"),
        )
    if schema:
        manifest["schema_check"] = schema

    # ---- config ----------------------------------------------------------
    from training.train import TrainConfig

    # Effective batch 384 matches the reference; on a 16 GB Colab GPU a
    # micro-batch of 64 with 6 accumulation steps fits comfortably at 8 s context.
    batch_size = args.batch_size or 64
    grad_accum = args.grad_accum or 6
    cfg = TrainConfig(
        run_name=run_name,
        head="reference",
        context_seconds=args.context_seconds,
        train_cache=str(cache_dir.relative_to(REPO_ROOT)),
        population_file=manifest["population_file"],
        split_strategy="random",     # A1 reproduces the reference split exactly
        val_fraction=0.1,
        learning_rate=args.learning_rate or 5e-5,
        num_epochs=scale["num_epochs"],
        batch_size=batch_size,
        grad_accum=grad_accum,
        warmup_ratio=0.2,
        weight_decay=0.01,
        pos_weight_mode="per_batch",  # reference behaviour
        seed=args.seed,
        eval_every=scale["eval_every"],
        log_every=scale["log_every"],
        num_workers=args.num_workers,
        select_metric="f1",
        output_dir="output",
    )

    # ---- train -----------------------------------------------------------
    # Called in-process with the config object rather than shelled out through
    # argv: the CLI only exposes a subset of TrainConfig fields, so a subprocess
    # would silently drop whatever it does not have a flag for.
    from training.train import run_training

    t0 = time.time()
    result = run_training(cfg)
    train_seconds = round(time.time() - t0, 1)

    out_dir = Path(result["output_dir"])
    ckpt = out_dir / "best.pt"
    train_manifest = json.loads((out_dir / "manifest.json").read_text())
    manifest["n_train"] = train_manifest["n_train"]
    manifest["n_val"] = train_manifest["n_val"]
    manifest["split_strategy"] = train_manifest["split"].get("strategy")

    # ---- validation predictions ------------------------------------------
    from evaluation.evaluate import predict
    from training.data import CachedTurnDataset
    from training.train import build_splits

    _, val_ds, _ = build_splits(cache_dir, cfg)
    labels = np.asarray(val_ds.column("endpoint"), dtype=int)
    t1 = time.time()
    probs = predict(ckpt, val_ds, batch_size=max(batch_size, 64))
    predict_seconds = round(time.time() - t1, 1)
    print(f"[eval] {len(probs):,} validation predictions in {predict_seconds}s")

    # ---- latency ----------------------------------------------------------
    from models.turn_model import TurnDetector

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = TurnDetector(head="reference", context_seconds=args.context_seconds, dropout=0.0)
    model.load_state_dict(ck["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lat = measure_latency(model.to(device).eval(), args.context_seconds, device)
    primary = lat.get("cpu", next(iter(lat.values())))

    timings = {
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "inference_p50_ms": round(primary["p50_ms"], 3),
        "inference_p95_ms": round(primary["p95_ms"], 3),
        "inference_device": "cpu",
        "latency_by_device": lat,
    }

    # ---- artifacts --------------------------------------------------------
    from evaluation.artifacts import write_run_artifacts

    columns = {k: val_ds.column(k) for k in
               ("id", "language", "dataset", "synthetic", "midfiller", "endfiller", "duration")}
    summary = write_run_artifacts(
        out_dir=results_dir,
        repo_root=REPO_ROOT,
        run_name=run_name,
        config=asdict(cfg),
        probs=probs,
        labels=labels,
        columns=columns,
        threshold=args.threshold,
        training_log=parse_training_log(out_dir / "log.jsonl"),
        timings=timings,
        dataset_manifest=manifest,
        checkpoint_src=ckpt,
    )

    o = summary["overall"]
    print("\n=== A1 validation ===")
    print(json.dumps({
        "n": summary["n"],
        "accuracy": o["accuracy"]["value"],
        "accuracy_ci": [o["accuracy"]["ci_lo"], o["accuracy"]["ci_hi"]],
        "f1": o["f1"], "precision": o["precision"], "recall": o["recall"],
        "false_interruption_rate": o["false_interruption_rate"]["value"],
        "unnecessary_wait_rate": o["unnecessary_wait_rate"]["value"],
        "train_seconds": train_seconds,
    }, indent=2))
    print(f"\nartifacts -> {results_dir}")
    for f in sorted(results_dir.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(results_dir)}  ({f.stat().st_size / 1024:.1f} KB)")

    if args.scale != "full":
        print(
            "\nFull-data command (launch deliberately, not automatically):\n"
            f"  python -m scripts.run_a1 --scale full --run-name a1_reference_full"
        )


if __name__ == "__main__":
    main()
