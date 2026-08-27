"""
ONNX export + int8 quantization.

Mirrors the reference recipe so that the size/latency/accuracy comparison is
apples-to-apples, and adds the check the reference omits: **accuracy and
calibration are re-measured after quantization.** Quantization is where a
carefully fitted temperature and a carefully chosen threshold quietly stop being
valid, and shipping the int8 model with the fp32 operating point is a real way to
lose the false-interruption gains the whole project is about.

Static quantization (the reference recipe) needs calibration data:
    QDQ format, QUInt8 activations / QInt8 weights, per-channel,
    Entropy calibration, {Conv, MatMul, Gemm}, 1024 stratified samples.

Dynamic quantization needs none and is offered as a fallback for environments
without a feature cache. The two are not interchangeable and the output records
which was used.

Usage:
    python -m scripts.export_onnx --checkpoint output/a1_reference/best.pt \\
        --calibration-cache data/cache/train --mode static
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.turn_model import ExportWrapper, TurnDetector

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_model(checkpoint: Path) -> tuple[TurnDetector, dict]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = TurnDetector(head=cfg["head"], context_seconds=cfg["context_seconds"], dropout=0.0)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg


def export_fp32(model: TurnDetector, out_path: Path, opset: int = 18) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = ExportWrapper(model).eval()
    example = torch.randn(*model.backbone.expected_input_shape(2))

    with torch.no_grad():
        assert wrapper(example).shape == (2, 1)
        assert wrapper(example[:1]).shape == (1, 1)

    torch.onnx.export(
        wrapper,
        (example,),
        str(out_path),
        input_names=["input_features"],
        output_names=["probability"],
        opset_version=opset,
        dynamic_axes={"input_features": {0: "batch"}, "probability": {0: "batch"}},
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx

    onnx.checker.check_model(onnx.load(str(out_path)))
    return out_path


class CacheCalibrationReader:
    """Feeds stratified cached log-mel batches to onnxruntime's static quantizer."""

    def __init__(self, cache_dir: Path, n_samples: int, seed: int = 42):
        from training.data import CachedTurnDataset

        ds = CachedTurnDataset(cache_dir)
        labels = np.asarray(ds.column("endpoint"), dtype=int)
        rng = np.random.default_rng(seed)

        # Stratified: half complete, half incomplete. An unbalanced calibration
        # set biases the activation ranges toward one class's dynamic range.
        pos = rng.permutation(np.where(labels == 1)[0])[: n_samples // 2]
        neg = rng.permutation(np.where(labels == 0)[0])[: n_samples - len(pos)]
        self.picked = np.concatenate([pos, neg])
        rng.shuffle(self.picked)
        self.ds = ds
        self._it = iter(self.picked)
        self.n_pos, self.n_neg = len(pos), len(neg)

    def get_next(self):
        try:
            i = next(self._it)
        except StopIteration:
            return None
        x = np.asarray(self.ds.features[int(self.ds.indices[i])], dtype=np.float32)
        return {"input_features": x[None, ...]}

    def rewind(self):
        self._it = iter(self.picked)


def quantize(fp32_path: Path, mode: str, calibration_cache: Path | None, n_calib: int) -> Path:
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = fp32_path.with_name(fp32_path.stem + "_pre.onnx")
    quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
    out = fp32_path.with_name(fp32_path.stem.replace("_fp32", "") + f"_int8_{mode}.onnx")

    if mode == "static":
        if calibration_cache is None:
            raise SystemExit("--mode static requires --calibration-cache")
        reader = CacheCalibrationReader(calibration_cache, n_calib)
        print(f"calibration: {len(reader.picked)} samples ({reader.n_pos} complete / {reader.n_neg} incomplete)")
        quantize_static(
            model_input=str(pre),
            model_output=str(out),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.Entropy,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        )
    else:
        quantize_dynamic(str(pre), str(out), weight_type=QuantType.QInt8)

    pre.unlink(missing_ok=True)
    return out


def onnx_probs(onnx_path: Path, cache_dir: Path, batch_size: int = 32) -> np.ndarray:
    import onnxruntime as ort

    from training.data import CachedTurnDataset

    so = ort.SessionOptions()
    so.inter_op_num_threads = 1
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    ds = CachedTurnDataset(cache_dir)
    out = []
    for start in range(0, len(ds), batch_size):
        idx = ds.indices[start : start + batch_size]
        x = np.asarray(ds.features[idx], dtype=np.float32)
        out.append(sess.run(None, {name: x})[0].ravel())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mode", choices=["static", "dynamic", "none"], default="static")
    ap.add_argument("--calibration-cache", default=None)
    ap.add_argument("--n-calib", type=int, default=1024)
    ap.add_argument("--verify-cache", default=None, help="cache to re-measure accuracy/ECE on after quantization")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out-dir", default="weights")
    args = ap.parse_args()

    ckpt = REPO_ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    model, cfg = load_model(ckpt)
    run_name = ckpt.parent.name
    out_dir = REPO_ROOT / args.out_dir / run_name

    fp32 = export_fp32(model, out_dir / f"{run_name}_fp32.onnx")
    result = {
        "run": run_name,
        "config": cfg,
        "params": model.param_summary(),
        "fp32": {"path": str(fp32), "size_mb": round(fp32.stat().st_size / 1024**2, 3)},
    }
    print(f"fp32 -> {fp32}  {result['fp32']['size_mb']} MB")

    if args.mode != "none":
        calib = (REPO_ROOT / args.calibration_cache) if args.calibration_cache else None
        int8 = quantize(fp32, args.mode, calib, args.n_calib)
        result["int8"] = {
            "path": str(int8),
            "mode": args.mode,
            "size_mb": round(int8.stat().st_size / 1024**2, 3),
            "compression_vs_fp32": round(fp32.stat().st_size / int8.stat().st_size, 2),
        }
        print(f"int8 ({args.mode}) -> {int8}  {result['int8']['size_mb']} MB")

    # ---- the check the reference does not do -----------------------------
    if args.verify_cache:
        from evaluation.calibration import calibration_report
        from evaluation.metrics import binary_metrics
        from training.data import CachedTurnDataset

        vc = REPO_ROOT / args.verify_cache
        labels = np.asarray(CachedTurnDataset(vc).column("endpoint"), dtype=int)
        p32 = onnx_probs(fp32, vc)
        block = {"fp32": {"metrics": binary_metrics(p32, labels, args.threshold),
                          "calibration": calibration_report(p32, labels)}}
        if args.mode != "none":
            p8 = onnx_probs(Path(result["int8"]["path"]), vc)
            block["int8"] = {"metrics": binary_metrics(p8, labels, args.threshold),
                             "calibration": calibration_report(p8, labels)}
            block["delta"] = {
                "accuracy": block["int8"]["metrics"]["accuracy"]["value"] - block["fp32"]["metrics"]["accuracy"]["value"],
                "f1": block["int8"]["metrics"]["f1"] - block["fp32"]["metrics"]["f1"],
                "false_interruption_rate": (
                    block["int8"]["metrics"]["false_interruption_rate"]["value"]
                    - block["fp32"]["metrics"]["false_interruption_rate"]["value"]
                ),
                "ece": block["int8"]["calibration"]["ece"] - block["fp32"]["calibration"]["ece"],
                "max_abs_prob_shift": float(np.abs(p8 - p32).max()),
                "mean_abs_prob_shift": float(np.abs(p8 - p32).mean()),
            }
            print(json.dumps(block["delta"], indent=2))
            print(
                "\nIf ECE or the false-interruption rate moved materially, the fp32 "
                "temperature and threshold are no longer valid for the int8 model and "
                "must be re-fitted on validation against the int8 outputs."
            )
        result["verification"] = block

    out_json = out_dir / "export_report.json"
    out_json.write_text(json.dumps(result, indent=2, default=float))
    print(f"report -> {out_json}")


if __name__ == "__main__":
    main()
