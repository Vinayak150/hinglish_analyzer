"""
Disk-space preflight and cache-footprint estimation.

Written after a Colab run died with `OSError: [Errno 28] No space left on device`
68% of the way through an Arrow conversion -- after 15 minutes of downloading. The
failure was entirely predictable before the first byte moved: the operation needed
~85 GB and the disk had 65 GB. Nothing checked.

Every operation that writes a lot now states its estimate up front and refuses
rather than discovering the problem in the middle.
"""

from __future__ import annotations

import shutil
from pathlib import Path

N_MELS = 80
BYTES_PER_FRAME = 2  # float16


def free_gb(path: str | Path = ".") -> float:
    return shutil.disk_usage(Path(path)).free / 1024 ** 3


def disk_report(path: str | Path = ".") -> dict:
    total, used, free = shutil.disk_usage(Path(path))
    return {
        "path": str(path),
        "total_gb": round(total / 1024 ** 3, 2),
        "used_gb": round(used / 1024 ** 3, 2),
        "free_gb": round(free / 1024 ** 3, 2),
    }


def feature_cache_gb(n_rows: int, context_seconds: float) -> float:
    """float16 log-mel: 80 mels x (100 frames/s x seconds) x 2 bytes per row."""
    n_frames = int(round(context_seconds * 100))
    return n_rows * N_MELS * n_frames * BYTES_PER_FRAME / 1024 ** 3


def full_download_gb(parquet_gb: float = 41.4) -> float:
    """
    What `load_dataset` costs on this corpus.

    It downloads the parquet (41.4 GB) and then writes an Arrow copy. Because the
    audio bytes are embedded rather than referenced, the Arrow copy is roughly the
    same size again -- so budget about 2x, before any feature cache.
    """
    return parquet_gb * 2


def require_space(needed_gb: float, path: str | Path = ".", headroom_gb: float = 5.0,
                  what: str = "operation") -> dict:
    """
    Refuse to start if the space is not there.

    `headroom_gb` covers the checkpoint, logs, and the OS -- a run that fills the
    disk to the last byte fails at `torch.save` instead, which is worse because it
    happens after the training.
    """
    report = disk_report(path)
    required = needed_gb + headroom_gb
    report.update({"needed_gb": round(needed_gb, 2), "headroom_gb": headroom_gb,
                   "required_gb": round(required, 2)})

    if report["free_gb"] < required:
        raise SystemExit(
            f"\nDISK PREFLIGHT FAILED for {what}\n"
            f"  free      {report['free_gb']:.1f} GB\n"
            f"  needed    {needed_gb:.1f} GB (+ {headroom_gb:.0f} GB headroom "
            f"= {required:.1f} GB)\n"
            f"  short by  {required - report['free_gb']:.1f} GB\n\n"
            f"Free space before retrying. The usual culprits:\n"
            f"  rm -rf ~/.cache/huggingface/datasets   # Arrow copies\n"
            f"  rm -rf ~/.cache/huggingface/hub        # downloaded parquet\n"
            f"  du -sh data/cache/*                    # old feature caches\n"
        )

    print(f"[disk] {what}: need ~{needed_gb:.1f} GB (+{headroom_gb:.0f} headroom), "
          f"{report['free_gb']:.1f} GB free -- ok")
    return report
