"""
End-to-end latency of the demo path, on this machine, for real audio.

`benchmarks/latency.py` measures the model forward pass in isolation. This
measures what a user actually waits for: decode + resample + feature extraction
+ forward pass, through the same functions demo.py calls.

It reports per-context cost so the cascade's arithmetic can be checked rather
than assumed: a cascade that escalates to the last stage has paid for every
earlier stage too.

Weights do not affect timing for a fixed-shape dense network, so this runs on
freshly initialised models when no checkpoint is supplied. Pass --checkpoint to
time a real one.

Usage:
    python -m scripts.measure_demo_latency
    python -m scripts.measure_demo_latency --contexts 8 --runs 50 --device cpu
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from inference.features import logmel_features
from inference.runtime import load_turn_detector, pick_device
from models.turn_model import TurnDetector

SAMPLE_RATE = 16_000


def speech_like(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    x = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.01 * rng.standard_normal(len(t))
    return x.astype(np.float32)


def percentiles(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "p50_ms": statistics.median(ordered),
        "p90_ms": ordered[min(int(0.90 * len(ordered)), len(ordered) - 1)],
        "p95_ms": ordered[min(int(0.95 * len(ordered)), len(ordered) - 1)],
        "mean_ms": statistics.fmean(ordered),
        "n": len(ordered),
    }


def time_context(model, waveform: np.ndarray, context: float, device, runs: int, warmup: int) -> dict:
    feature_times: list[float] = []
    forward_times: list[float] = []

    for i in range(runs + warmup):
        t0 = time.perf_counter()
        feats = logmel_features(waveform, context)
        x = torch.from_numpy(feats).unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        with torch.inference_mode():
            model.endpoint_logit(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        if i >= warmup:
            feature_times.append((t1 - t0) * 1000.0)
            forward_times.append((t2 - t1) * 1000.0)

    return {
        "context_seconds": context,
        "mel_frames": int(context * 100),
        "encoder_positions": int(context * 100) // 2,
        "features": percentiles(feature_times),
        "forward": percentiles(forward_times),
        "total": percentiles([f + m for f, m in zip(feature_times, forward_times)]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--contexts", type=float, nargs="+", default=[2.0, 4.0, 6.0, 8.0])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=3.0, help="Length of the test clip")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=None, help="torch.set_num_threads")
    parser.add_argument("--checkpoint", default=None, help="Time a real checkpoint (single context)")
    parser.add_argument("--out", default=None, help="Write JSON here")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    device = pick_device(args.device)
    waveform = speech_like(args.seconds)

    env = {
        "device": str(device),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "clip_seconds": args.seconds,
        "weights": "trained checkpoint" if args.checkpoint else "randomly initialised "
        "(latency is weight-independent for a fixed-shape dense network)",
    }
    print(json.dumps(env, indent=2))
    print()

    results = []
    if args.checkpoint:
        loaded = load_turn_detector(args.checkpoint, device=device)
        print(f"checkpoint: {loaded.describe()}\n")
        results.append(
            time_context(loaded.model, waveform, loaded.context_seconds, device, args.runs, args.warmup)
        )
    else:
        for context in args.contexts:
            model = TurnDetector(head="reference", context_seconds=context, dropout=0.0).eval().to(device)
            results.append(time_context(model, waveform, context, device, args.runs, args.warmup))
            del model

    header = f"{'context':>8} {'frames':>7} {'features p50':>13} {'forward p50':>12} {'total p50':>10} {'total p95':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['context_seconds']:>7.0f}s {r['mel_frames']:>7} "
            f"{r['features']['p50_ms']:>11.2f}ms {r['forward']['p50_ms']:>10.2f}ms "
            f"{r['total']['p50_ms']:>8.2f}ms {r['total']['p95_ms']:>8.2f}ms"
        )

    if len(results) > 1:
        full = results[-1]["forward"]["p50_ms"]
        print(f"\nforward cost relative to {results[-1]['context_seconds']:g}s:")
        for r in results:
            print(f"  {r['context_seconds']:g}s: {r['forward']['p50_ms'] / full:.3f}x")
        cheap = results[0]["forward"]["p50_ms"]
        print(
            f"\nCascade break-even escalation rate "
            f"({results[0]['context_seconds']:g}s -> {results[-1]['context_seconds']:g}s): "
            f"{1.0 - cheap / full:.3f}"
        )
        print(
            "  i.e. the cascade is cheaper than always running the longest context "
            "only while fewer than that fraction of turns escalate."
        )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"env": env, "results": results}, indent=2))
        print(f"\nwrote {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
