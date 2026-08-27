"""
CPU latency benchmark: context length, head choice, and precision.

Why this can run before any data exists
---------------------------------------
Inference latency of a fixed-shape dense network is weight-independent. Random
weights give the same timings as trained weights, so this measurement is honest
today and does not need to be re-run once real checkpoints exist -- only
re-confirmed. Accuracy numbers, of course, cannot be produced this way and are
not produced here.

What it is for
--------------
The Stage 1 audit flagged W8: the reference always feeds a fixed (80, 800)
tensor, so inference cost is content-independent and "early exit" saves nothing.
The proposed adaptive path (A5c) instead runs a short-context pass first and
escalates to the full 8 s pass only when uncertain. That is only worth building
if the short pass is actually much cheaper. This script measures whether it is,
and therefore either supports or kills A5c before a line of it is written.

Reported percentiles include p95, which the reference benchmark does not measure
(it reports p50/p90/mean).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def cpu_name() -> str:
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def percentiles(times_s: list[float]) -> dict[str, float]:
    a = np.asarray(times_s) * 1000.0
    return {
        "p50_ms": float(np.percentile(a, 50)),
        "p90_ms": float(np.percentile(a, 90)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std()),
        "n": int(a.size),
    }


def time_callable(fn, runs: int, warmup: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return percentiles(times)


def bench_torch(head: str, context_seconds: float, runs: int, warmup: int) -> dict:
    from models.turn_model import TurnDetector

    torch.set_num_threads(1)
    model = TurnDetector(head=head, context_seconds=context_seconds).eval()
    x = torch.randn(*model.backbone.expected_input_shape(1))
    with torch.no_grad():
        stats = time_callable(lambda: model(x), runs, warmup)
    stats.update(model.param_summary())
    stats["backend"] = "torch-fp32"
    return stats


def export_onnx(head: str, context_seconds: float, out_dir: Path) -> Path:
    import torch.onnx

    from models.turn_model import ExportWrapper, TurnDetector

    out_dir.mkdir(parents=True, exist_ok=True)
    model = TurnDetector(head=head, context_seconds=context_seconds).eval()
    wrapper = ExportWrapper(model).eval()
    path = out_dir / f"{head}_ctx{context_seconds:g}s_fp32.onnx"
    example = torch.randn(*model.backbone.expected_input_shape(2))
    torch.onnx.export(
        wrapper,
        (example,),
        str(path),
        input_names=["input_features"],
        output_names=["probability"],
        opset_version=18,
        dynamic_axes={"input_features": {0: "batch"}, "probability": {0: "batch"}},
        do_constant_folding=True,
        dynamo=False,
    )
    return path


def quantize_dynamic_int8(fp32_path: Path) -> Path:
    """
    Dynamic int8 quantization.

    The reference uses *static* QDQ quantization with 1024 calibration samples,
    which needs real audio and therefore cannot run here. Dynamic quantization
    needs no calibration data, so it is what this pre-data benchmark can measure.
    The size and latency it reports are indicative of the int8 path; the final
    numbers must come from the static recipe once data access exists. Labelled
    accordingly in the output.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = fp32_path.with_name(fp32_path.stem + "_pre.onnx")
    quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
    out = fp32_path.with_name(fp32_path.stem.replace("_fp32", "") + "_int8_dynamic.onnx")
    quantize_dynamic(str(pre), str(out), weight_type=QuantType.QInt8)
    pre.unlink(missing_ok=True)
    return out


def bench_onnx(path: Path, n_frames: int, runs: int, warmup: int) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    so.intra_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.randn(1, 80, n_frames).astype(np.float32)
    stats = time_callable(lambda: sess.run(None, {name: x}), runs, warmup)
    stats["backend"] = "onnxruntime"
    stats["model_path"] = path.name
    stats["size_mb"] = round(path.stat().st_size / 1024**2, 3)
    return stats


def bench_feature_extraction(context_seconds: float, runs: int, warmup: int) -> dict:
    """Log-mel extraction cost -- part of end-to-end latency, and not weight-dependent."""
    from transformers import WhisperFeatureExtractor

    fe = WhisperFeatureExtractor(chunk_length=int(context_seconds))
    n_samples = int(context_seconds * 16000)
    audio = np.random.randn(n_samples).astype(np.float32) * 0.1

    def run():
        fe(
            audio,
            sampling_rate=16000,
            return_tensors="np",
            padding="max_length",
            max_length=n_samples,
            truncation=True,
            do_normalize=True,
        )

    stats = time_callable(run, runs, warmup)
    stats["backend"] = "whisper-feature-extractor"
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contexts", type=float, nargs="+", default=[8.0, 4.0, 2.0, 1.0])
    ap.add_argument("--heads", nargs="+", default=["reference"])
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--onnx", action="store_true", help="also export and benchmark ONNX fp32/int8")
    ap.add_argument("--out", type=str, default="reports/latency_context.json")
    args = ap.parse_args()

    env = {
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_threads": 1,
        "python": platform.python_version(),
        "note": "random weights; latency is weight-independent for fixed-shape dense nets",
    }
    print(json.dumps(env, indent=2))

    results = []
    for head in args.heads:
        for ctx in args.contexts:
            r = bench_torch(head, ctx, args.runs, args.warmup)
            results.append(r)
            print(
                f"[torch ] {head:<14} ctx={ctx:>4.1f}s pos={r['encoder_positions']:>3} "
                f"p50={r['p50_ms']:7.2f} p95={r['p95_ms']:7.2f} mean={r['mean_ms']:7.2f} ms"
            )

    for ctx in args.contexts:
        r = bench_feature_extraction(ctx, args.runs, args.warmup)
        r.update({"head": "-", "context_seconds": ctx})
        results.append(r)
        print(
            f"[featex] {'log-mel':<14} ctx={ctx:>4.1f}s "
            f"p50={r['p50_ms']:7.2f} p95={r['p95_ms']:7.2f} mean={r['mean_ms']:7.2f} ms"
        )

    if args.onnx:
        out_dir = REPO_ROOT / "weights" / "bench"
        for head in args.heads:
            for ctx in args.contexts:
                fp32 = export_onnx(head, ctx, out_dir)
                n_frames = int(round(ctx * 100))
                r = bench_onnx(fp32, n_frames, args.runs, args.warmup)
                r.update({"head": head, "context_seconds": ctx, "precision": "fp32"})
                results.append(r)
                print(
                    f"[onnx32] {head:<14} ctx={ctx:>4.1f}s size={r['size_mb']:6.2f}MB "
                    f"p50={r['p50_ms']:7.2f} p95={r['p95_ms']:7.2f} ms"
                )
                try:
                    int8 = quantize_dynamic_int8(fp32)
                    r8 = bench_onnx(int8, n_frames, args.runs, args.warmup)
                    r8.update(
                        {
                            "head": head,
                            "context_seconds": ctx,
                            "precision": "int8-dynamic",
                            "caveat": "dynamic quantization; reference uses static QDQ w/ calibration data",
                        }
                    )
                    results.append(r8)
                    print(
                        f"[onnx8 ] {head:<14} ctx={ctx:>4.1f}s size={r8['size_mb']:6.2f}MB "
                        f"p50={r8['p50_ms']:7.2f} p95={r8['p95_ms']:7.2f} ms"
                    )
                except Exception as e:  # pragma: no cover
                    print(f"[onnx8 ] {head} ctx={ctx}s FAILED: {type(e).__name__}: {e}")

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"env": env, "results": results}, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
