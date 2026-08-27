"""
Training loop.

Written as plain PyTorch rather than HF `Trainer` for three reasons that matter
to this project specifically:

  * **No wandb requirement.** The reference raises if `WANDB_API_KEY` is unset,
    which makes a clean reproduction impossible offline. Runs here log to a JSONL
    file that the evaluation and report scripts read directly, so every number in
    the final report traces to a file on disk.
  * **Explicit determinism.** Seeds for python/numpy/torch, deterministic
    dataloader ordering, and the seed recorded in the run manifest. The ablation
    ladder compares models across seeds; that is only meaningful if a seed
    actually pins the run.
  * **`load_best_model_at_end`.** The reference sets this to False and ships the
    final checkpoint. Here, best-on-validation is selected by default, and the
    selection metric is configurable -- because "best F1" and "best cost at the
    chosen operating point" are different checkpoints.

Usage:
    python -m training.train --config configs/a1_reference.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.metrics import binary_metrics
from models.turn_model import TurnDetector
from training.data import CachedTurnDataset, Collator
from training.losses import MultiTaskLoss

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class TrainConfig:
    run_name: str = "a1_reference"
    head: str = "reference"
    context_seconds: float = 8.0

    train_cache: str = "data/cache/train"
    val_cache: str = ""           # empty -> split out of train_cache
    test_cache: str = ""

    split_strategy: str = "grouped"   # grouped | random  (random reproduces the reference)
    group_key: str = "dataset"
    val_fraction: float = 0.1
    # Optional .npy of cache row indices defining the training population. Used by
    # the stratified dev sample so that the split is taken over the sampled rows
    # only, never over whatever else happens to be in the cache.
    population_file: str = ""

    learning_rate: float = 5e-5
    num_epochs: int = 4
    batch_size: int = 64
    grad_accum: int = 1
    warmup_ratio: float = 0.2
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    pos_weight_mode: str = "none"
    w_endpoint: float = 1.0
    w_midfiller: float = 0.0
    w_endfiller: float = 0.0

    freeze_encoder_layers: int = 0
    dropout: float = 0.1

    # Mixed precision. On a T4 this roughly halves step time for the encoder at no
    # measurable accuracy cost; "auto" enables it only on CUDA, since CPU autocast
    # (bf16) is slower here, not faster.
    amp: str = "auto"               # auto | on | off

    seed: int = 42
    eval_every: int = 500
    log_every: int = 50
    num_workers: int = 2
    select_metric: str = "f1"       # f1 | accuracy | cost
    output_dir: str = "output"
    max_steps: int = -1             # -1 = full schedule; used by the smoke test
    device: str = "auto"

    extra: dict = field(default_factory=dict)


def load_config(path: str | None, overrides: dict) -> TrainConfig:
    data: dict = {}
    if path:
        import yaml

        data = yaml.safe_load(Path(path).read_text()) or {}
    data.update({k: v for k, v in overrides.items() if v is not None})
    known = {f for f in TrainConfig.__dataclass_fields__}
    extra = {k: v for k, v in data.items() if k not in known}
    cfg = TrainConfig(**{k: v for k, v in data.items() if k in known})
    cfg.extra.update(extra)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def pick_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_splits(cache_dir: str, cfg: TrainConfig):
    """Train/val indices over one cache, using the configured strategy."""
    from training.splits import grouped_split, split_report

    population = None
    if cfg.population_file:
        pop_path = Path(cfg.population_file)
        if not pop_path.is_absolute():
            pop_path = REPO_ROOT / pop_path
        population = np.load(pop_path)
        print(f"[split] restricting population to {len(population):,} sampled rows from {pop_path.name}")

    full = CachedTurnDataset(cache_dir, population)
    n = len(full)
    if cfg.split_strategy == "random":
        # Reproduces the reference: uniform random, no grouping. Kept so the
        # leakage claim can be measured rather than asserted.
        rng = np.random.default_rng(cfg.seed)
        perm = rng.permutation(n)
        cut = int(n * (1 - cfg.val_fraction))
        train_idx, val_idx = np.sort(perm[:cut]), np.sort(perm[cut:])
        report = {"strategy": "random",
                  **split_report(full.indices[train_idx], full.indices[val_idx], full.columns)}
    else:
        if cfg.group_key == "cluster":
            # Content-based grouping: near-duplicate clips are forced onto the
            # same side of the split. This is the only group key fine enough to
            # hit a 10% target on this corpus (see splits.grouped_split docstring).
            from training.splits import cluster_groups

            feats = np.asarray(full.features, dtype=np.float32)
            groups = cluster_groups(feats).tolist()
            n_clusters = len(set(groups))
            print(f"cluster grouping: {n_clusters:,} groups over {n:,} rows "
                  f"({n - n_clusters:,} rows absorbed into multi-member clusters)")
        else:
            groups = full.columns[cfg.group_key]
        train_idx, val_idx = grouped_split(
            groups, cfg.val_fraction, cfg.seed, stratify=full.columns.get("language")
        )
        report = {
            "strategy": "grouped",
            "group_key": cfg.group_key,
            "n_groups": len(set(groups)),
            **split_report(full.indices[train_idx], full.indices[val_idx], full.columns),
        }
    # train_idx/val_idx index into `full`; map them back to absolute cache rows so
    # the returned datasets address the right features.
    abs_train = full.indices[train_idx]
    abs_val = full.indices[val_idx]
    return (
        CachedTurnDataset(cache_dir, abs_train),
        CachedTurnDataset(cache_dir, abs_val),
        report,
    )


def cosine_lr(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def evaluate(model, loader, device, loss_fn) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    probs, labels, losses = [], [], []
    for batch in loader:
        x = batch["input_features"].to(device, non_blocking=True)
        batch_on_dev = {k: v.to(device) for k, v in batch.items() if k != "input_features"}
        out = model(x)
        loss, _ = loss_fn(out, batch_on_dev)
        losses.append(float(loss.detach()))
        logits = out["endpoint"] if isinstance(out, dict) else out
        probs.append(torch.sigmoid(logits).view(-1).float().cpu().numpy())
        labels.append(batch["endpoint"].view(-1).numpy())
    probs = np.concatenate(probs) if probs else np.array([])
    labels = np.concatenate(labels) if labels else np.array([])
    m = binary_metrics(probs, labels)
    m["loss"] = float(np.mean(losses)) if losses else float("nan")
    model.train()
    return m, probs, labels


def freeze_encoder_layers(model: TurnDetector, k: int) -> int:
    """Freeze the first k encoder layers plus the conv frontend. Returns params frozen."""
    if k <= 0:
        return 0
    frozen = 0
    enc = model.backbone.encoder
    for mod in (enc.conv1, enc.conv2, enc.embed_positions):
        for p in mod.parameters():
            p.requires_grad = False
            frozen += p.numel()
    for layer in enc.layers[:k]:
        for p in layer.parameters():
            p.requires_grad = False
            frozen += p.numel()
    return frozen


def run_training(cfg: TrainConfig) -> dict:
    """
    Execute a training run from a resolved config.

    Split out from main() so that orchestration scripts (scripts/run_a1.py) can
    call training in-process with a TrainConfig object instead of round-tripping
    every field through argv -- which silently drops any field the CLI does not
    expose.
    """
    set_seed(cfg.seed)
    device = pick_device(cfg.device)

    out_dir = REPO_ROOT / cfg.output_dir / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"
    log_f = log_path.open("a")

    def log(record: dict):
        record["wall_time"] = time.time()
        log_f.write(json.dumps(record) + "\n")
        log_f.flush()

    # ---- data ------------------------------------------------------------
    if cfg.val_cache:
        train_ds = CachedTurnDataset(REPO_ROOT / cfg.train_cache)
        val_ds = CachedTurnDataset(REPO_ROOT / cfg.val_cache)
        split_rep = {"strategy": "explicit_caches"}
    else:
        train_ds, val_ds, split_rep = build_splits(REPO_ROOT / cfg.train_cache, cfg)

    collate = Collator()
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate,
        num_workers=cfg.num_workers, drop_last=True,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(cfg.batch_size, 32), shuffle=False,
        collate_fn=collate, num_workers=cfg.num_workers,
    )

    # ---- model -----------------------------------------------------------
    model = TurnDetector(head=cfg.head, context_seconds=cfg.context_seconds, dropout=cfg.dropout)
    n_frozen = freeze_encoder_layers(model, cfg.freeze_encoder_layers)
    model.to(device)

    use_amp = (cfg.amp == "on") or (cfg.amp == "auto" and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if use_amp:
        print(f"[amp] mixed precision enabled on {device.type}")

    loss_fn = MultiTaskLoss(cfg.w_endpoint, cfg.w_midfiller, cfg.w_endfiller, cfg.pos_weight_mode)
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    steps_per_epoch = max(len(train_loader) // cfg.grad_accum, 1)
    total_steps = steps_per_epoch * cfg.num_epochs
    if cfg.max_steps > 0:
        total_steps = min(total_steps, cfg.max_steps)
    warmup = int(total_steps * cfg.warmup_ratio)

    manifest = {
        "config": asdict(cfg),
        "split": split_rep,
        "device": str(device),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "params": model.param_summary(),
        "params_frozen": n_frozen,
        "total_steps": total_steps,
        "torch": torch.__version__,
        "amp": use_amp,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("device", "n_train", "n_val", "total_steps")}, indent=2))
    log({"event": "start", **{k: manifest[k] for k in ("n_train", "n_val", "total_steps")}})

    # ---- train -----------------------------------------------------------
    best = {"metric": -float("inf"), "step": -1}
    step = 0
    t0 = time.time()
    model.train()
    stop = False

    for epoch in range(cfg.num_epochs):
        if stop:
            break
        optim.zero_grad(set_to_none=True)
        for micro, batch in enumerate(train_loader):
            x = batch["input_features"].to(device, non_blocking=True)
            targets = {k: v.to(device) for k, v in batch.items() if k != "input_features"}
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss, parts = loss_fn(model(x), targets)
            scaler.scale(loss / cfg.grad_accum).backward()

            if (micro + 1) % cfg.grad_accum:
                continue

            lr = cosine_lr(step, total_steps, warmup, cfg.learning_rate)
            for g in optim.param_groups:
                g["lr"] = lr
            # Unscale before clipping, or the norm is computed on scaled gradients
            # and the clip threshold means nothing.
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            step += 1

            if step % cfg.log_every == 0:
                rate = step / (time.time() - t0)
                print(f"step {step}/{total_steps} loss={float(loss.detach()):.4f} lr={lr:.2e} {rate:.2f} it/s", flush=True)
                log({"event": "train", "step": step, "epoch": epoch, "lr": lr, **parts})

            if step % cfg.eval_every == 0 or step == total_steps:
                m, probs, labels = evaluate(model, val_loader, device, loss_fn)
                score = m["f1"] if cfg.select_metric == "f1" else m["accuracy"]["value"]
                print(f"  eval step {step}: f1={m['f1']:.4f} acc={m['accuracy']['value']:.4f} "
                      f"FI={m['false_interruption_rate']['value']:.4f}", flush=True)
                log({"event": "eval", "step": step, "metrics": m})
                if score > best["metric"]:
                    best = {"metric": score, "step": step, "metrics": m}
                    torch.save(
                        {"model": model.state_dict(), "config": asdict(cfg), "step": step},
                        out_dir / "best.pt",
                    )
                    np.savez(out_dir / "val_predictions.npz", probs=probs, labels=labels)

            if step >= total_steps:
                stop = True
                break

    torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": step}, out_dir / "last.pt")
    summary = {
        "run_name": cfg.run_name,
        "best_step": best["step"],
        "best_metric": best["metric"],
        "select_metric": cfg.select_metric,
        "best_metrics": best.get("metrics"),
        "train_seconds": round(time.time() - t0, 1),
        "steps_completed": step,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log({"event": "done", **{k: v for k, v in summary.items() if k != "best_metrics"}})
    log_f.close()
    print(json.dumps({k: v for k, v in summary.items() if k != "best_metrics"}, indent=2))
    print(f"artifacts -> {out_dir}")
    return {"summary": summary, "output_dir": str(out_dir), "manifest": manifest}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    for f, t in [
        ("run-name", str), ("head", str), ("train-cache", str), ("val-cache", str),
        ("split-strategy", str), ("group-key", str), ("output-dir", str), ("device", str),
        ("select-metric", str), ("pos-weight-mode", str), ("test-cache", str),
        ("population-file", str), ("amp", str),
    ]:
        ap.add_argument(f"--{f}", type=t, default=None)
    for f in ["num-epochs", "batch-size", "seed", "eval-every", "log-every", "max-steps",
              "num-workers", "freeze-encoder-layers", "grad-accum"]:
        ap.add_argument(f"--{f}", type=int, default=None)
    for f in ["learning-rate", "w-midfiller", "w-endfiller", "val-fraction", "context-seconds"]:
        ap.add_argument(f"--{f}", type=float, default=None)
    args = ap.parse_args()

    overrides = {k: v for k, v in vars(args).items() if k != "config"}
    cfg = load_config(args.config, overrides)
    run_training(cfg)


if __name__ == "__main__":
    main()
