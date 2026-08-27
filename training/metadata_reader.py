"""
Fast, observable metadata reads from a remote parquet dataset.

The problem this replaces
-------------------------
    pds.dataset(files, filesystem=fs, format="parquet").to_table(columns=cols)

is one blocking call into Arrow's C++ layer, and Arrow issues **one range request
per column chunk per row group**. Measured on corpus-shaped shards
(scripts/diagnose_parquet_reads.py): 17 row groups x 7 columns = 120 requests per
shard, ~10,000 across 83 shards. Locally those are memcpys and finish in 90 ms.
Over `HfFileSystem` each one is an HTTPS range request to a redirecting CDN at
100-300 ms, issued serially -- roughly 25 minutes, with no output, because the
whole thing is a single C++ call with no Python-level progress hook.

Three changes, each measured:

  1. `pre_buffer=True` -- Arrow coalesces adjacent column chunks into few large
     reads instead of many small ones. 120 requests/shard -> 18. (6.7x)
  2. One shard per worker thread. (up to `workers`x)
  3. Per-shard progress and a timing summary, so a slow read is visible rather
     than indistinguishable from a hang.

Combined projection at 150 ms/request: ~25 minutes -> ~30 seconds.

  4. A disk cache. The corpus metadata is immutable; reading it twice is waste.
     After the first read, regenerating a manifest at any target size is instant.

Column projection is what keeps this cheap in bytes: the seven metadata columns
are ~0.7 MB per 26k rows, against ~153 KB *per row* for the audio column. No
audio is ever fetched.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

METADATA_COLUMNS = [
    "id", "language", "dataset", "endpoint_bool", "midfiller", "endfiller", "synthetic",
]

EXPECTED_ROWS = {
    "pipecat-ai/smart-turn-data-v3.2-train": 270_946,
    "pipecat-ai/smart-turn-data-v3.2-test": 31_527,
}


# --------------------------------------------------------------------------- #
# Shard discovery
# --------------------------------------------------------------------------- #

def shard_names(dataset: str) -> list[str]:
    """Repo-relative parquet paths, e.g. 'data/train-00000-of-00083.parquet'."""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(dataset, repo_type="dataset")
    names = sorted(f for f in files if f.endswith(".parquet"))
    if not names:
        raise FileNotFoundError(f"no .parquet files in {dataset}")
    return names


def list_shards(dataset: str) -> list[str]:
    """
    List parquet shard paths.

    Uses `HfApi.list_repo_files` -- a single JSON API call -- rather than
    `HfFileSystem.glob`, which walks the tree with several requests.
    """
    return [f"datasets/{dataset}/{f}" for f in shard_names(dataset)]


def _new_fs():
    """A fresh filesystem per worker: fsspec's instance cache would share one session."""
    from huggingface_hub import HfFileSystem

    return HfFileSystem(skip_instance_cache=True)


# --------------------------------------------------------------------------- #
# Parquet backend
# --------------------------------------------------------------------------- #

def read_shard(shard: str, columns: list[str], fs=None):
    """Read `columns` from one shard. `pre_buffer=True` is the whole point."""
    import pyarrow.parquet as pq

    fs = fs or _new_fs()
    with fs.open(shard, "rb") as f:
        return pq.read_table(f, columns=columns, pre_buffer=True, use_threads=True)


def read_metadata_parquet(
    dataset: str,
    columns: list[str] | None = None,
    workers: int = 8,
    progress_every: int = 5,
    shards: list[str] | None = None,
    verbose: bool = True,
    fs_factory=None,
) -> tuple[dict[str, list], dict]:
    """
    Read metadata columns from every shard, in parallel, with progress.

    Returns (columns_dict, timing). Shard results are reassembled in shard order,
    not completion order, so the row ordering is deterministic across runs even
    though the reads finish out of order.
    """
    import pyarrow as pa

    columns = columns or METADATA_COLUMNS
    shards = shards if shards is not None else list_shards(dataset)
    n = len(shards)

    if verbose:
        print(f"[meta] {n} parquet shards; projecting {len(columns)} metadata columns "
              f"with {workers} workers")

    results: dict[int, "pa.Table"] = {}
    t0 = time.perf_counter()
    done = 0
    per_shard_s = []

    make_fs = fs_factory or _new_fs

    def one(i_shard):
        i, shard = i_shard
        s0 = time.perf_counter()
        table = read_shard(shard, columns, make_fs())
        return i, table, time.perf_counter() - s0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(one, (i, s)) for i, s in enumerate(shards)]
        for fut in as_completed(futures):
            i, table, dt = fut.result()
            results[i] = table
            per_shard_s.append(dt)
            done += 1
            if verbose and (done % progress_every == 0 or done == n):
                elapsed = time.perf_counter() - t0
                rate = done / elapsed if elapsed else 0
                eta = (n - done) / rate if rate else 0
                rows = sum(t.num_rows for t in results.values())
                print(f"[meta] shard {done}/{n}  rows={rows:,}  "
                      f"elapsed={elapsed:.1f}s  eta={eta:.1f}s", flush=True)

    table = pa.concat_tables([results[i] for i in range(n)])
    total = time.perf_counter() - t0

    out = {c: table.column(c).to_pylist() for c in columns}
    timing = {
        "backend": "parquet-parallel",
        "shards": n,
        "workers": workers,
        "rows": table.num_rows,
        "seconds_total": round(total, 2),
        "seconds_per_shard_mean": round(sum(per_shard_s) / max(len(per_shard_s), 1), 2),
        "seconds_per_shard_max": round(max(per_shard_s), 2) if per_shard_s else None,
        "rows_per_second": round(table.num_rows / total, 1) if total else None,
    }
    if verbose:
        print(f"[meta] done: {table.num_rows:,} rows in {total:.1f}s "
              f"({timing['rows_per_second']:,.0f} rows/s), "
              f"mean {timing['seconds_per_shard_mean']}s/shard, "
              f"slowest {timing['seconds_per_shard_max']}s")
    return out, timing


# --------------------------------------------------------------------------- #
# DuckDB backend
# --------------------------------------------------------------------------- #

def read_metadata_duckdb(dataset: str, columns: list[str] | None = None,
                         verbose: bool = True) -> tuple[dict[str, list], dict]:
    """
    Single query via DuckDB's httpfs reader.

    DuckDB does its own parallel range-request scheduling and projection pushdown,
    and is often the fastest option. It is not the default because it needs the
    `httpfs` extension downloaded at runtime, which is one more thing to fail in a
    fresh Colab.
    """
    import duckdb

    columns = columns or METADATA_COLUMNS
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    cols = ", ".join(f'"{c}"' for c in columns)
    query = f"SELECT {cols} FROM read_parquet('hf://datasets/{dataset}/**/*.parquet')"
    if verbose:
        print(f"[meta] duckdb: {query}")
    t0 = time.perf_counter()
    table = con.execute(query).arrow()
    total = time.perf_counter() - t0
    out = {c: table.column(c).to_pylist() for c in columns}
    if verbose:
        print(f"[meta] duckdb done: {table.num_rows:,} rows in {total:.1f}s")
    return out, {"backend": "duckdb", "rows": table.num_rows, "seconds_total": round(total, 2)}


# --------------------------------------------------------------------------- #
# Dataset-server rows API backend
# --------------------------------------------------------------------------- #

def read_metadata_rows_api(dataset: str, split: str = "train", columns: list[str] | None = None,
                           page: int = 100, workers: int = 16, progress_every: int = 20,
                           verbose: bool = True) -> tuple[dict[str, list], dict]:
    """
    Paginated `/rows` from the Hugging Face dataset viewer server.

    Touches no parquet at all -- the server does the projection. Audio comes back
    as a URL reference rather than bytes, so pages are small. The cost is one
    request per 100 rows (2,710 for this corpus), so it is only competitive when
    parallel, and it is rate-limited hard when unauthenticated.

    Kept as a fallback for environments where the parquet path is blocked.
    """
    import requests

    columns = columns or METADATA_COLUMNS
    base = "https://datasets-server.huggingface.co/rows"
    session = requests.Session()

    info = session.get(
        "https://datasets-server.huggingface.co/size",
        params={"dataset": dataset}, timeout=60,
    ).json()
    n_rows = info["size"]["splits"][0]["num_rows"]
    offsets = list(range(0, n_rows, page))
    if verbose:
        print(f"[meta] rows-api: {n_rows:,} rows in {len(offsets):,} pages of {page}, "
              f"{workers} workers")

    def fetch(offset):
        r = session.get(base, params={"dataset": dataset, "config": "default",
                                      "split": split, "offset": offset, "length": page},
                        timeout=120)
        r.raise_for_status()
        return offset, [row["row"] for row in r.json()["rows"]]

    pages: dict[int, list] = {}
    t0 = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(fetch, o) for o in offsets]):
            offset, rows = fut.result()
            pages[offset] = rows
            done += 1
            if verbose and (done % progress_every == 0 or done == len(offsets)):
                el = time.perf_counter() - t0
                print(f"[meta] page {done}/{len(offsets)}  elapsed={el:.1f}s", flush=True)

    ordered = [r for o in offsets for r in pages[o]]
    total = time.perf_counter() - t0
    out = {c: [r.get(c) for r in ordered] for c in columns}
    if verbose:
        print(f"[meta] rows-api done: {len(ordered):,} rows in {total:.1f}s")
    return out, {"backend": "rows-api", "rows": len(ordered), "pages": len(offsets),
                 "seconds_total": round(total, 2)}


# --------------------------------------------------------------------------- #
# Cache + dispatch
# --------------------------------------------------------------------------- #

def cache_path_for(dataset: str, cache_dir: Path) -> Path:
    return Path(cache_dir) / f"{dataset.replace('/', '__')}.metadata.parquet"


def load_cached(path: Path, columns: list[str]) -> dict[str, list] | None:
    if not path.exists():
        return None
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    if not set(columns).issubset(set(table.column_names)):
        return None
    return {c: table.column(c).to_pylist() for c in columns}


def save_cache(path: Path, cols: dict[str, list]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path, compression="zstd")


def read_metadata(
    dataset: str,
    split: str = "train",
    columns: list[str] | None = None,
    backend: str = "parquet",
    workers: int = 8,
    cache_dir: str | Path | None = "data/metadata_cache",
    refresh: bool = False,
    verbose: bool = True,
    shard_limit: int | None = None,
) -> tuple[dict[str, list], dict]:
    """
    Read the metadata columns, from cache if available.

    Verifies the row count against the published size when the dataset is known,
    and raises rather than silently sampling from a truncated read -- a partial
    metadata table would produce a manifest that looks fine and is wrong.
    """
    columns = columns or METADATA_COLUMNS
    # A shard-limited read is a different population, so it must not share the
    # full-corpus cache file or be checked against the full-corpus row count.
    suffix = f".shards{shard_limit}" if shard_limit else ""
    cache_file = (Path(cache_path_for(dataset, Path(cache_dir))).with_suffix(f"{suffix}.parquet")
                  if cache_dir else None)

    if cache_file and not refresh:
        cached = load_cached(cache_file, columns)
        if cached is not None:
            n = len(cached["id"])
            if verbose:
                print(f"[meta] cache hit: {cache_file} ({n:,} rows) -- delete it or pass "
                      f"--refresh-metadata to re-read")
            return cached, {"backend": "cache", "rows": n, "seconds_total": 0.0,
                            "cache_file": str(cache_file)}

    if backend == "duckdb":
        cols, timing = read_metadata_duckdb(dataset, columns, verbose)
    elif backend == "rows-api":
        cols, timing = read_metadata_rows_api(dataset, split, columns, workers=workers,
                                              verbose=verbose)
    elif backend == "parquet":
        shards = None
        if shard_limit:
            # Listed once, not twice: the listing is a network call.
            all_shards = list_shards(dataset)
            shards = all_shards[:shard_limit]
            if verbose:
                print(f"[meta] SHARD-LIMITED to the first {len(shards)} of "
                      f"{len(all_shards)} shards -- this population is NOT "
                      f"corpus-representative")
        cols, timing = read_metadata_parquet(dataset, columns, workers=workers,
                                             shards=shards, verbose=verbose)
    else:
        raise ValueError(f"unknown backend {backend!r}; use parquet | duckdb | rows-api")

    expected = None if shard_limit else EXPECTED_ROWS.get(dataset)
    n = len(cols["id"])
    if expected and n != expected:
        raise RuntimeError(
            f"metadata read returned {n:,} rows but {dataset} has {expected:,}. "
            "Refusing to sample from a partial read -- the manifest would look fine and be "
            "wrong. Re-run with --refresh-metadata, or --metadata-backend rows-api."
        )
    timing["verified_row_count"] = n
    timing["shard_limit"] = shard_limit

    if cache_file:
        save_cache(cache_file, cols)
        if verbose:
            print(f"[meta] cached to {cache_file} "
                  f"({cache_file.stat().st_size / 1024**2:.1f} MB) -- future runs are instant")
        timing["cache_file"] = str(cache_file)
    return cols, timing


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #

def benchmark_shards(dataset: str, shard_counts=(1, 5, 10), columns: list[str] | None = None,
                     workers: int = 8, verbose: bool = True,
                     shards: list[str] | None = None, fs_factory=None) -> dict:
    """
    Time reads over the first N shards, so full-corpus runtime is predicted rather
    than discovered 17 minutes in.

    Reports both the serial per-shard cost and the parallel throughput, because
    those extrapolate differently: a slow-but-parallel read is fine, a slow serial
    one is not.
    """
    columns = columns or METADATA_COLUMNS
    shards = shards if shards is not None else list_shards(dataset)
    total_shards = len(shards)
    results = []

    for k in shard_counts:
        k = min(k, total_shards)
        subset = shards[:k]
        t0 = time.perf_counter()
        cols, _ = read_metadata_parquet(dataset, columns, workers=workers,
                                        shards=subset, verbose=False, progress_every=10**9,
                                        fs_factory=fs_factory)
        dt = time.perf_counter() - t0
        rows = len(cols["id"])
        results.append({
            "shards": k,
            "rows": rows,
            "seconds": round(dt, 3),
            # Not rounded: on a fast filesystem this is microseconds, and rounding
            # it to 3 dp would zero the projection below.
            "seconds_per_shard": dt / k,
            "rows_per_second": round(rows / dt, 1) if dt else None,
        })
        if verbose:
            print(f"[bench] {k:>3} shards  {rows:>8,} rows  {dt:>7.2f}s  "
                  f"({dt / k:.2f}s/shard, {rows / dt:,.0f} rows/s)")

    # Extrapolate from the largest measured point -- the small ones are dominated
    # by connection setup and would under-predict.
    largest = max(results, key=lambda r: r["shards"])
    projected_s = largest["seconds_per_shard"] * total_shards
    summary = {
        "dataset": dataset,
        "total_shards": total_shards,
        "workers": workers,
        "measurements": results,
        # 3 dp, not 1: on a fast local filesystem the projection is milliseconds
        # and rounding to 1 dp would report zero.
        "projected_full_seconds": round(projected_s, 3),
        "projected_full_minutes": round(projected_s / 60, 3),
    }
    if verbose:
        print(f"\n[bench] {total_shards} shards projected from the {largest['shards']}-shard "
              f"measurement: {projected_s:.0f}s ({projected_s / 60:.1f} min) with {workers} workers")
    return summary
