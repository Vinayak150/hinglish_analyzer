"""
Loading a trained checkpoint and running one prediction, on whatever device is
available.

Device policy
-------------
`torch.cuda.is_available()` decides, with no code edit and no environment
variable required. Checkpoints are always read with `map_location="cpu"` and the
model is moved afterwards, so a GPU-trained checkpoint loads on a CPU-only box.
CPU inference is slower -- `benchmarks/latency.py` and `scripts/measure_latency.py`
report by how much -- but it is not degraded: the same weights and the same
features produce the same probability on both devices.

Latency measurement
-------------------
CUDA kernel launches are asynchronous, so timing them without a synchronise
measures the launch, not the work. `predict` synchronises before stopping the
clock when running on CUDA, and reports the model-forward time separately from
feature extraction, because those two scale differently with context length.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from inference.features import context_to_frames, logmel_features
from models.turn_model import TurnDetector

__all__ = ["LoadedModel", "Prediction", "pick_device", "load_turn_detector"]


def pick_device(preference: str = "auto") -> torch.device:
    """Resolve a device string. "auto" picks CUDA when present, else CPU."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class Prediction:
    """One model evaluation at one context length."""

    probability: float
    context_seconds: float
    feature_ms: float
    inference_ms: float

    @property
    def total_ms(self) -> float:
        return self.feature_ms + self.inference_ms


@dataclass
class LoadedModel:
    """A checkpoint, its training config, and the device it lives on."""

    model: TurnDetector
    device: torch.device
    context_seconds: float
    head: str
    checkpoint_path: Path
    train_config: dict[str, Any]
    step: int | None = None

    @property
    def n_mel_frames(self) -> int:
        """Exact mel-frame count this checkpoint's encoder accepts."""
        return self.model.backbone.n_frames

    def describe(self) -> str:
        return (
            f"{self.checkpoint_path.name} | head={self.head} | "
            f"context={self.context_seconds:g}s | "
            f"input=(1, 80, {self.n_mel_frames}) | device={self.device.type}"
        )

    @torch.inference_mode()
    def predict(self, waveform: np.ndarray) -> Prediction:
        """
        Endpoint probability for a mono 16 kHz waveform.

        The waveform is cropped to this checkpoint's own `context_seconds`; a
        shorter clip is front-padded, exactly as during training. There is no
        way to ask this object for a different context -- see
        `inference/cascade.py` for why that restriction is deliberate.
        """
        import time

        t0 = time.perf_counter()
        feats = logmel_features(waveform, self.context_seconds)
        x = torch.from_numpy(feats).unsqueeze(0).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        logit = self.model.endpoint_logit(x)
        probability = float(torch.sigmoid(logit).reshape(-1)[0].item())
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        return Prediction(
            probability=probability,
            context_seconds=self.context_seconds,
            feature_ms=(t1 - t0) * 1000.0,
            inference_ms=(t2 - t1) * 1000.0,
        )


def load_turn_detector(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
) -> LoadedModel:
    """
    Load a `training.train` checkpoint.

    The architecture is rebuilt from the config stored *inside* the checkpoint,
    never from a caller-supplied guess: head and context_seconds determine the
    encoder's positional-embedding size, and getting either wrong produces
    either a load error or -- worse -- a silently wrong model.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            f"Trained checkpoints are not committed to this repository (see README, "
            f"'Getting a checkpoint'). Train one with `python -m training.train "
            f"--config configs/a1_reference.yaml`, or place an existing best.pt at "
            f"this path."
        )

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Could not read checkpoint {path}: {type(exc).__name__}: {exc}") from exc

    if not isinstance(ckpt, dict) or "model" not in ckpt or "config" not in ckpt:
        keys = sorted(ckpt) if isinstance(ckpt, dict) else type(ckpt).__name__
        raise ValueError(
            f"{path} is not a HinglishTurn training checkpoint. Expected a dict with "
            f"'model' and 'config' keys as written by training/train.py; found: {keys}"
        )

    cfg = ckpt["config"]
    head = cfg["head"]
    context_seconds = float(cfg["context_seconds"])

    model = TurnDetector(head=head, context_seconds=context_seconds, dropout=0.0)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint {path} does not match the model definition.\n"
            f"  missing keys   : {list(missing)[:5]}{' ...' if len(missing) > 5 else ''}\n"
            f"  unexpected keys: {list(unexpected)[:5]}{' ...' if len(unexpected) > 5 else ''}\n"
            f"The checkpoint was probably written by a different revision of models/."
        )

    resolved = pick_device(device) if isinstance(device, str) else device
    model.eval().to(resolved)

    expected_frames = context_to_frames(context_seconds)
    if model.backbone.n_frames != expected_frames:
        raise RuntimeError(
            f"Encoder expects {model.backbone.n_frames} mel frames but the feature path "
            f"produces {expected_frames} for a {context_seconds:g}s context."
        )

    return LoadedModel(
        model=model,
        device=resolved,
        context_seconds=context_seconds,
        head=head,
        checkpoint_path=path,
        train_config=dict(cfg),
        step=ckpt.get("step"),
    )
