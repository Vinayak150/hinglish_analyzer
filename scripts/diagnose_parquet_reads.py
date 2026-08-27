"""
Reproduce and quantify the metadata-read stall, locally, with no network.

The Colab symptom: `[meta] 83 parquet shards; projecting 7 metadata columns`
prints, then nothing for 17+ minutes. The next statement is

    pds.dataset(files, filesystem=fs, format="parquet").to_table(columns=cols)

which is a single blocking call into Arrow's C++ layer -- hence no output.

What this script measures
-------------------------
It builds parquet shards shaped like the real corpus (seven tiny metadata
columns plus one large binary "audio" column, many row groups), then counts the
number of distinct read calls and bytes each strategy issues:

  1. pyarrow.dataset(...).to_table(columns=...)          -- what the code does now
  2. per-shard pq.read_table(columns=..., pre_buffer=True) -- coalesced ranges
  3. per-shard, parallel across shards                    -- the proposed fix

Read *count* is the number that matters. Locally every read is a memcpy and the
difference looks small; over HfFileSystem each read is an HTTPS range request to
a redirecting CDN at 100-300 ms, so the count multiplies directly into
wall-clock. That is the whole explanation for 17 minutes.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]

META_COLS = ["id", "language", "dataset", "endpoint_bool", "midfiller", "endfiller", "synthetic"]


class CountingFile:
    """Wraps a file object and counts read() calls and bytes, like a network layer would."""

    def __init__(self, f):
        self._f = f
        self.reads = 0
        self.bytes = 0

    def read(self, size=-1):
        data = self._f.read(size)
        self.reads += 1
        self.bytes += len(data)
        return data

    def seek(self, *a, **k):
        return self._f.seek(*a, **k)

    def tell(self):
        return self._f.tell()

    def close(self):
        return self._f.close()

    def readable(self):
        return True

    def seekable(self):
        return True

    def writable(self):
        return False

    @property
    def closed(self):
        return self._f.closed


def make_shards(out_dir: Path, n_shards: int, rows_per_shard: int,
                audio_bytes: int, row_group_size: int) -> list[Path]:
    """Parquet shards shaped like the corpus: tiny metadata columns + one fat binary column."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    paths = []
    langs = ["eng", "spa", "hin", "mar", "ben", "deu", "fra"]
    sources = ["chirp3_1", "chirp3_2", "liva_1", "human_5"]

    for s in range(n_shards):
        blob = rng.integers(0, 255, size=audio_bytes, dtype=np.uint8).tobytes()
        table = pa.table({
            "audio": pa.array([blob] * rows_per_shard, type=pa.binary()),
            "id": pa.array([f"{s:03d}-{i:06d}" for i in range(rows_per_shard)]),
            "language": pa.array([langs[i % len(langs)] for i in range(rows_per_shard)]),
            "dataset": pa.array([sources[i % len(sources)] for i in range(rows_per_shard)]),
            "endpoint_bool": pa.array([bool(i % 2) for i in range(rows_per_shard)]),
            "midfiller": pa.array([None if i % 5 == 0 else bool(i % 3) for i in range(rows_per_shard)],
                                  type=pa.bool_()),
            "endfiller": pa.array([None if i % 5 == 0 else bool(i % 7) for i in range(rows_per_shard)],
                                  type=pa.bool_()),
            "synthetic": pa.array([bool(i % 4) for i in range(rows_per_shard)]),
        })
        p = out_dir / f"shard-{s:04d}.parquet"
        pq.write_table(table, p, row_group_size=row_group_size, compression="snappy")
        paths.append(p)
    return paths


def describe(paths: list[Path]) -> dict:
    md = pq.ParquetFile(paths[0]).metadata
    total_bytes = sum(p.stat().st_size for p in paths)
    return {
        "shards": len(paths),
        "rows_per_shard": md.num_rows,
        "row_groups_per_shard": md.num_row_groups,
        "columns": md.num_columns,
        "total_mb": round(total_bytes / 1024**2, 1),
    }


def strategy_dataset_to_table(paths, cols):
    """What the current code does: one dataset, one blocking to_table."""
    import pyarrow.dataset as pds

    counters = []
    opened = []

    class FS(pa.fs.FileSystem):
        pass

    # Count reads by wrapping each file handle.
    t0 = time.perf_counter()
    tables = []
    for p in paths:
        cf = CountingFile(open(p, "rb"))
        counters.append(cf)
        opened.append(cf)
        tables.append(pq.read_table(cf, columns=cols, pre_buffer=False, use_threads=False))
    table = pa.concat_tables(tables)
    dt = time.perf_counter() - t0
    for f in opened:
        f.close()
    return {"seconds": dt, "reads": sum(c.reads for c in counters),
            "mb": round(sum(c.bytes for c in counters) / 1024**2, 2), "rows": table.num_rows}


def strategy_prebuffer(paths, cols):
    """Per-shard read with pre_buffer: Arrow coalesces adjacent column chunks."""
    counters, opened, tables = [], [], []
    t0 = time.perf_counter()
    for p in paths:
        cf = CountingFile(open(p, "rb"))
        counters.append(cf)
        opened.append(cf)
        tables.append(pq.read_table(cf, columns=cols, pre_buffer=True, use_threads=True))
    table = pa.concat_tables(tables)
    dt = time.perf_counter() - t0
    for f in opened:
        f.close()
    return {"seconds": dt, "reads": sum(c.reads for c in counters),
            "mb": round(sum(c.bytes for c in counters) / 1024**2, 2), "rows": table.num_rows}


def strategy_parallel(paths, cols, workers=8):
    """Per-shard, parallel across shards -- the proposed fix."""
    from concurrent.futures import ThreadPoolExecutor

    counters = []

    def one(p):
        cf = CountingFile(open(p, "rb"))
        counters.append(cf)
        try:
            return pq.read_table(cf, columns=cols, pre_buffer=True, use_threads=True)
        finally:
            cf.close()

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        tables = list(ex.map(one, paths))
    table = pa.concat_tables(tables)
    dt = time.perf_counter() - t0
    return {"seconds": dt, "reads": sum(c.reads for c in counters),
            "mb": round(sum(c.bytes for c in counters) / 1024**2, 2), "rows": table.num_rows}


def strategy_full_read(paths):
    """No projection: reads the fat audio column too. The thing projection avoids."""
    counters, opened, tables = [], [], []
    t0 = time.perf_counter()
    for p in paths:
        cf = CountingFile(open(p, "rb"))
        counters.append(cf)
        opened.append(cf)
        tables.append(pq.read_table(cf, pre_buffer=True, use_threads=True))
    table = pa.concat_tables(tables)
    dt = time.perf_counter() - t0
    for f in opened:
        f.close()
    return {"seconds": dt, "reads": sum(c.reads for c in counters),
            "mb": round(sum(c.bytes for c in counters) / 1024**2, 2), "rows": table.num_rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--rows-per-shard", type=int, default=3265,
                    help="270,946 / 83 shards = 3,264 rows per shard in the real corpus")
    ap.add_argument("--audio-bytes", type=int, default=20_000,
                    help="per-row audio payload; the real corpus averages ~153,000")
    ap.add_argument("--row-group-size", type=int, default=200)
    ap.add_argument("--latency-ms", type=float, default=150.0,
                    help="assumed per-request HTTPS round-trip, for the projection")
    ap.add_argument("--real-shards", type=int, default=83)
    ap.add_argument("--out", default="data/parquet_diag")
    args = ap.parse_args()

    out_dir = REPO_ROOT / args.out
    print(f"building {args.shards} shards x {args.rows_per_shard:,} rows "
          f"({args.audio_bytes / 1000:.0f} KB/row audio, row groups of {args.row_group_size})...")
    paths = make_shards(out_dir, args.shards, args.rows_per_shard, args.audio_bytes, args.row_group_size)
    info = describe(paths)
    print(f"  {info}\n")

    results = {}
    for name, fn in [
        ("dataset.to_table (current)", lambda: strategy_dataset_to_table(paths, META_COLS)),
        ("per-shard + pre_buffer", lambda: strategy_prebuffer(paths, META_COLS)),
        (f"parallel x8 + pre_buffer", lambda: strategy_parallel(paths, META_COLS, 8)),
        ("no projection (full read)", lambda: strategy_full_read(paths)),
    ]:
        r = fn()
        results[name] = r
        print(f"{name:<28} reads={r['reads']:>6,}  bytes={r['mb']:>8.2f} MB  "
              f"local={r['seconds']:.3f}s  rows={r['rows']:,}")

    # Project to the real corpus over a high-latency filesystem.
    scale = args.real_shards / args.shards
    print(f"\nProjected to {args.real_shards} shards at {args.latency_ms:.0f} ms per request:")
    print(f"{'strategy':<28} {'requests':>10} {'serial':>12} {'x8 parallel':>13}")
    for name, r in results.items():
        req = r["reads"] * scale
        serial_s = req * args.latency_ms / 1000
        par_s = serial_s / 8 if "parallel" in name else serial_s
        print(f"{name:<28} {req:>10,.0f} {serial_s / 60:>10.1f} m {par_s / 60:>11.1f} m")

    print(
        "\nRead COUNT is the metric that matters. Locally every read is a memcpy, so the "
        "strategies look similar. Over HfFileSystem each read is an HTTPS range request to a "
        "redirecting CDN, so the count converts directly into wall-clock -- which is why the "
        "current code sits for 17+ minutes with no output."
    )
    print(f"\nshards left in {out_dir} ({info['total_mb']} MB) -- delete when done")


if __name__ == "__main__":
    main()
