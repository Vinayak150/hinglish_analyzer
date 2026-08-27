"""
Data pipeline: audio -> log-mel -> batches, with an on-disk feature cache.

The single most important engineering decision in this project
------------------------------------------------------------
The reference extracts log-mel features on the fly, every epoch, for every
sample. On a 271k-sample corpus that is ~4 ms of CPU work per sample per epoch
(measured: reports/latency_context.md) plus FLAC decode -- and it is repeated
identically four times over four epochs. Caching the features once turns the
data path from a bottleneck into a memmap read, which is what makes running a
real ablation ladder affordable rather than a single heroic training run.

Cache format: one float16 memmap of shape (N, 80, n_frames) plus a JSON sidecar
holding labels and every metadata column needed for slicing. float16 halves the
footprint and is lossless enough for log-mel (values are O(1) after Whisper's
normalisation); the cast back to float32 happens in the collator.

Cache size at 8 s context: 80 x 800 x 2 bytes = 128 KB/sample -> ~33 GB for the
full train split. That is a real cost and is why --max-samples and
--languages exist: a language-filtered cache for hin/mar/ben is ~3 GB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from training.audio_compat import decode_audio

SAMPLE_RATE = 16_000
N_MELS = 80

META_COLUMNS = ("id", "language", "dataset", "midfiller", "endfiller", "synthetic")


def truncate_or_pad(audio: np.ndarray, context_seconds: float) -> np.ndarray:
    """
    Keep the LAST `context_seconds`, zero-padding at the FRONT if shorter.

    Identical to the reference's audio_utils.truncate_audio_to_last_n_seconds.
    Front-padding matters: it puts the end of the turn -- where the endpoint cue
    lives -- at a consistent position in the tensor.
    """
    max_samples = int(context_seconds * SAMPLE_RATE)
    if len(audio) > max_samples:
        return audio[-max_samples:]
    if len(audio) < max_samples:
        return np.pad(audio, (max_samples - len(audio), 0), mode="constant")
    return audio


def make_feature_extractor(context_seconds: float):
    from transformers import WhisperFeatureExtractor

    return WhisperFeatureExtractor(chunk_length=int(context_seconds))


def extract_features(fe, audio: np.ndarray, context_seconds: float) -> np.ndarray:
    n_samples = int(context_seconds * SAMPLE_RATE)
    out = fe(
        truncate_or_pad(audio, context_seconds),
        sampling_rate=SAMPLE_RATE,
        return_tensors="np",
        padding="max_length",
        max_length=n_samples,
        truncation=True,
        do_normalize=True,
    )
    return out.input_features.squeeze(0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Cache building
# --------------------------------------------------------------------------- #

def build_cache(
    hf_dataset,
    cache_dir: str | Path,
    context_seconds: float = 8.0,
    max_samples: int | None = None,
    languages: list[str] | None = None,
    log_every: int = 2000,
) -> Path:
    """Materialise log-mel features + metadata for `hf_dataset` into `cache_dir`."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ds = hf_dataset
    if languages:
        keep = set(languages)
        ds = ds.filter(lambda r: r["language"] in keep)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    n = len(ds)
    n_frames = int(round(context_seconds * 100))
    fe = make_feature_extractor(context_seconds)

    feats_path = cache_dir / "features.f16.npy"
    feats = np.lib.format.open_memmap(
        feats_path, mode="w+", dtype=np.float16, shape=(n, N_MELS, n_frames)
    )

    meta: dict[str, list] = {"endpoint": [], "duration": []}
    for c in META_COLUMNS:
        meta[c] = []

    for i, row in enumerate(ds):
        audio, sr = decode_audio(row["audio"])
        feats[i] = extract_features(fe, audio, context_seconds).astype(np.float16)
        meta["endpoint"].append(int(bool(row["endpoint_bool"])))
        meta["duration"].append(len(audio) / (sr or SAMPLE_RATE))
        for c in META_COLUMNS:
            v = row.get(c)
            meta[c].append(None if v is None else (bool(v) if isinstance(v, bool) else v))
        if log_every and (i + 1) % log_every == 0:
            print(f"  cached {i + 1:,}/{n:,}", flush=True)

    feats.flush()
    (cache_dir / "meta.json").write_text(
        json.dumps(
            {"n": n, "context_seconds": context_seconds, "n_frames": n_frames, "columns": meta},
            indent=None,
        )
    )
    print(f"cache written: {feats_path} ({feats_path.stat().st_size / 1024**3:.2f} GB), n={n:,}")
    return cache_dir


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

class CachedTurnDataset(Dataset):
    """Reads the memmap cache. Cheap enough that dataloader workers are optional."""

    def __init__(self, cache_dir: str | Path, indices: np.ndarray | None = None):
        cache_dir = Path(cache_dir)
        meta = json.loads((cache_dir / "meta.json").read_text())
        self.context_seconds = meta["context_seconds"]
        self.n_frames = meta["n_frames"]
        self.columns = meta["columns"]
        self.features = np.load(cache_dir / "features.f16.npy", mmap_mode="r")
        self.indices = np.arange(meta["n"]) if indices is None else np.asarray(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def column(self, name: str) -> list:
        """Metadata for the rows in this (possibly subset) view -- used for slicing."""
        col = self.columns[name]
        return [col[i] for i in self.indices]

    def __getitem__(self, i: int) -> dict:
        j = int(self.indices[i])
        item = {
            "input_features": torch.from_numpy(np.asarray(self.features[j], dtype=np.float32)),
            "endpoint": torch.tensor(self.columns["endpoint"][j], dtype=torch.float32),
        }
        for aux in ("midfiller", "endfiller"):
            v = self.columns[aux][j]
            # NaN-aware: -1 encodes "not annotated" and is masked out in the loss.
            item[aux] = torch.tensor(-1.0 if v is None else float(bool(v)), dtype=torch.float32)
        return item


@dataclass
class Collator:
    def __call__(self, batch: list[dict]) -> dict:
        return {
            "input_features": torch.stack([b["input_features"] for b in batch]),
            "endpoint": torch.stack([b["endpoint"] for b in batch]),
            "midfiller": torch.stack([b["midfiller"] for b in batch]),
            "endfiller": torch.stack([b["endfiller"] for b in batch]),
        }


# --------------------------------------------------------------------------- #
# Streaming cache
# --------------------------------------------------------------------------- #

def stream_dataset(dataset: str, split: str, data_files: list[str] | None = None):
    """
    Open a streaming view, optionally restricted to specific shard files.

    `streaming=True` is load-bearing, not an optimisation. The non-streaming form

        load_dataset(dataset, data_files={"train": [one_shard]}, split="train")

    runs `download_and_prepare`, which verifies the produced split against the
    sizes recorded in the dataset card -- 270,946 examples / 41.39 GB. Handing it
    one shard yields 3,265 examples / 497 MB and it raises
    `NonMatchingSplitsSizesError`. That is correct behaviour for a builder whose
    job is to reproduce a published split; it is simply the wrong tool for reading
    a subset.

    Streaming prepares nothing, so there is no produced split to verify. The
    check is not suppressed -- it never applies. `verification_mode="no_checks"`
    would silence the symptom while still materialising the Arrow copy this whole
    design exists to avoid.
    """
    from datasets import load_dataset

    kwargs: dict = {"split": split, "streaming": True}
    if data_files is not None:
        kwargs["data_files"] = {split: list(data_files)}
    return load_dataset(dataset, **kwargs)


def build_cache_streaming(
    dataset: str,
    split: str,
    cache_dir: str | Path,
    keep_ids: set[str],
    context_seconds: float = 8.0,
    log_every: int = 1000,
    expected: int | None = None,
    data_files: list[str] | None = None,
) -> Path:
    """
    Build the feature cache by streaming the corpus, keeping only `keep_ids`.

    Why streaming rather than load_dataset
    --------------------------------------
    `load_dataset` downloads all 83 parquet shards (41.4 GB) and then writes an
    Arrow copy. Because the audio bytes are embedded in the parquet, that copy is
    roughly the same size again -- call it 80+ GB of disk for a job whose actual
    output is a few GB of log-mel. A Colab GPU runtime does not have that much
    disk, and the failure arrives late, after the download has completed.

    Streaming transfers the same bytes over the network but never stores the
    corpus: each row is decoded, turned into features if its id was selected, and
    discarded. Peak disk is the feature cache alone.

    The trade is wall-clock -- the full stream must be walked even though only a
    fraction of rows are kept -- and it is the right trade when the alternative is
    running out of disk.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    n = len(keep_ids) if expected is None else expected
    n_frames = int(round(context_seconds * 100))
    fe = make_feature_extractor(context_seconds)

    feats_path = cache_dir / "features.f16.npy"
    feats = np.lib.format.open_memmap(
        feats_path, mode="w+", dtype=np.float16, shape=(n, N_MELS, n_frames)
    )

    meta: dict[str, list] = {"endpoint": [], "duration": []}
    for c in META_COLUMNS:
        meta[c] = []

    stream = stream_dataset(dataset, split, data_files)
    scope = ("full corpus" if data_files is None
             else f"{len(data_files)} shard(s): {', '.join(data_files[:3])}"
                  + (" ..." if len(data_files) > 3 else ""))
    print(f"[cache] streaming {scope}; keeping {n:,} selected ids")
    kept = 0
    seen = 0
    for row in stream:
        seen += 1
        if row["id"] not in keep_ids:
            if log_every and seen % (log_every * 20) == 0:
                print(f"  streamed {seen:,} rows, kept {kept:,}/{n:,}", flush=True)
            continue
        if kept >= n:
            break

        audio, sr = decode_audio(row["audio"])
        feats[kept] = extract_features(fe, audio, context_seconds).astype(np.float16)
        meta["endpoint"].append(int(bool(row["endpoint_bool"])))
        meta["duration"].append(len(audio) / (sr or SAMPLE_RATE))
        for c in META_COLUMNS:
            v = row.get(c)
            meta[c].append(None if v is None else (bool(v) if isinstance(v, bool) else v))
        kept += 1
        if log_every and kept % log_every == 0:
            print(f"  cached {kept:,}/{n:,} (streamed {seen:,})", flush=True)

    if kept < n:
        # Selected ids that never appeared. Truncate rather than leave zero rows,
        # which would train the model on silence labelled with whatever came last.
        print(f"[warn] only {kept:,} of {n:,} selected ids were found while streaming; truncating")
        feats.flush()
        del feats
        full = np.load(feats_path, mmap_mode="r")
        trimmed = np.array(full[:kept])
        del full
        np.save(feats_path, trimmed)
    else:
        feats.flush()

    (cache_dir / "meta.json").write_text(
        json.dumps({"n": kept, "context_seconds": context_seconds,
                    "n_frames": n_frames, "columns": meta})
    )
    print(f"cache written: {feats_path} "
          f"({Path(feats_path).stat().st_size / 1024 ** 3:.2f} GB), n={kept:,}, streamed={seen:,}")
    return cache_dir


def build_cache_from_shards(
    dataset: str,
    shard_files: list[str],
    cache_dir: str | Path,
    keep_ids: set[str] | None = None,
    context_seconds: float = 8.0,
    log_every: int = 500,
) -> Path:
    """
    Build a cache from a bounded list of parquet shards, by streaming them.

    Exists for the smoke path. Full streaming is the right tool when the selected
    rows are spread across the corpus, but it has a property worth being explicit
    about: finding 1,875 scattered ids still walks all 41 GB, because a stream
    cannot seek. A "smoke test in minutes" that spends twenty of them reading past
    rows it will discard is not a smoke test.

    So the smoke path samples *within the first shard* and streams only that
    shard: one ~500 MB file, a few thousand rows. The resulting sample is
    shard-local and therefore NOT corpus-representative -- the sampling report
    says so, and no metric from it belongs in any results table.

    Streaming rather than a plain `load_dataset` is required, not merely
    preferred: see `stream_dataset` for why one shard fails split-size
    verification under the non-streaming builder.
    """
    if keep_ids is None:
        raise ValueError(
            "build_cache_from_shards requires keep_ids. Streaming has no length, so "
            "the cache size cannot be inferred; pass the sampled ids explicitly."
        )
    return build_cache_streaming(
        dataset, "train", cache_dir, keep_ids,
        context_seconds=context_seconds, log_every=log_every,
        expected=len(keep_ids), data_files=list(shard_files),
    )
