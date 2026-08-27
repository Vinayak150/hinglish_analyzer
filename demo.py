"""
HinglishTurn interactive demo.

Runs the trained turn detector on microphone or uploaded audio and reports the
END/CONTINUE decision with its diagnostics.

    python demo.py                                   # auto-discovers a checkpoint
    python demo.py --checkpoint output/<run>/best.pt # explicit
    python demo.py --checkpoint a.pt --checkpoint b.pt   # cascade, one per context
    python demo.py --device cpu --no-share

What this demo does and does not claim
--------------------------------------
It runs one checkpoint at that checkpoint's own trained context length. If you
pass checkpoints for two or more different contexts it runs the validated
cascade across them; otherwise it says "single context" and runs one pass. It
never front-pads a short clip to fake a shorter context -- see
`inference/cascade.py` for why that is not the same experiment.

Features come from `inference/features.py`, which calls the training code
directly, so what the model sees here is what it saw during training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr

from inference.audio_io import AudioProblem, AudioStatus, load_audio
from inference.cascade import (
    BEST_F1_BAND,
    DECISION_THRESHOLD,
    PRIMARY_BAND,
    Cascade,
    run_single,
)
from inference.runtime import load_turn_detector, pick_device

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_GLOBS = ("output/*/best.pt", "output/*/last.pt", "weights/*/best.pt")


# --------------------------------------------------------------------------- #
# Checkpoint discovery
# --------------------------------------------------------------------------- #

def discover_checkpoints() -> list[Path]:
    """Find trained checkpoints under the repository, newest first."""
    found: list[Path] = []
    for pattern in DEFAULT_CHECKPOINT_GLOBS:
        found.extend(REPO_ROOT.glob(pattern))
    unique = sorted(set(found), key=lambda p: p.stat().st_mtime, reverse=True)
    return unique


def build_engine(checkpoints: list[Path], device: str):
    """
    Load checkpoints and return (engine, description).

    `engine` is a Cascade when checkpoints cover two or more distinct contexts,
    otherwise the single LoadedModel.
    """
    models = [load_turn_detector(path, device=device) for path in checkpoints]

    by_context: dict[float, object] = {}
    for model in models:
        if model.context_seconds in by_context:
            print(
                f"[warn] two checkpoints for {model.context_seconds:g}s context; "
                f"keeping {by_context[model.context_seconds].checkpoint_path.name}, "
                f"ignoring {model.checkpoint_path.name}",
                file=sys.stderr,
            )
            continue
        by_context[model.context_seconds] = model

    for model in by_context.values():
        print("  loaded:", model.describe())

    if len(by_context) >= 2:
        cascade = Cascade(models=by_context, band=PRIMARY_BAND)
        desc = (
            f"Adaptive cascade over {', '.join(f'{c:g}s' for c in cascade.contexts)} "
            f"(band ±{cascade.band:g}, escalate while "
            f"{cascade.low:.2f} < p < {cascade.high:.2f})"
        )
        return cascade, desc

    only = next(iter(by_context.values()))
    desc = (
        f"Single context: {only.context_seconds:g}s "
        f"({only.n_mel_frames} mel frames, head={only.head})"
    )
    return only, desc


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #

def format_stages(result) -> str:
    lines = []
    for i, stage in enumerate(result.stages, 1):
        lines.append(
            f"  stage {i}: context={stage.context_seconds:g}s  "
            f"p={stage.probability:.4f}  "
            f"features={stage.feature_ms:.1f} ms  inference={stage.inference_ms:.1f} ms"
        )
    return "\n".join(lines)


def analyze(engine, audio_path):
    """Gradio callback. Returns (status, decision, probability, context, latency, diagnostics)."""
    try:
        audio = load_audio(audio_path)
    except AudioProblem as problem:
        return (
            f"{problem.status.value} — audio was not usable",
            problem.status.value,
            None,
            None,
            None,
            problem.message,
        )
    except Exception as exc:  # decode paths are third-party; surface, never swallow
        return (
            "UNEXPECTED_ERROR — see diagnostics",
            "ERROR",
            None,
            None,
            None,
            f"Unexpected error while reading audio: {type(exc).__name__}: {exc}",
        )

    try:
        if isinstance(engine, Cascade):
            result = engine.run(audio.waveform)
        else:
            result = run_single(engine, audio.waveform)
    except Exception as exc:
        return (
            "INFERENCE_ERROR — the audio was fine, the model call failed",
            "ERROR",
            None,
            None,
            None,
            f"Audio decoded correctly ({audio.summary()}), but inference failed:\n"
            f"{type(exc).__name__}: {exc}",
        )

    mode = "single context" if result.single_context else (
        "escalated" if result.escalated else "cheap stage only"
    )
    diagnostics = "\n".join(
        [
            f"Audio: {audio.summary()}",
            f"Mode: {mode} | model evaluations: {result.n_model_evaluations}",
            "Stages:",
            format_stages(result),
            f"Totals: features={result.total_feature_ms:.1f} ms  "
            f"inference={result.total_inference_ms:.1f} ms",
            f"Decision rule: p > {DECISION_THRESHOLD} -> END, else CONTINUE",
        ]
    )

    return (
        f"OK — {result.decision.value} at {result.context_used:g}s context",
        result.decision.value,
        round(result.probability, 4),
        result.context_used,
        round(result.total_inference_ms, 2),
        diagnostics,
    )


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

def build_ui(engine, engine_description: str, device_name: str) -> gr.Blocks:
    is_cascade = isinstance(engine, Cascade)

    with gr.Blocks(title="HinglishTurn") as demo:
        gr.Markdown(
            f"""
# HinglishTurn — conversational turn detection

Decides whether a speaker has **finished** their turn (`END`) or is likely to
**continue** (`CONTINUE`), from audio alone.

**Running:** {engine_description}
**Device:** `{device_name}`
"""
        )

        status = gr.Textbox(
            label="Status",
            value="READY — record or upload audio, then click Analyze.",
            interactive=False,
        )

        with gr.Row():
            with gr.Column():
                audio_in = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="Microphone or upload",
                )
                analyze_button = gr.Button("Analyze turn", variant="primary")
                gr.ClearButton(components=[audio_in], value="Clear")

                gr.Markdown(
                    """
**If the microphone does not work**

Open the public `gradio.live` URL in its own browser tab rather than inside a
notebook iframe — embedded frames commonly block microphone permission. The
diagnostics panel distinguishes *no audio arrived* from *audio arrived but was
silent*, so it will tell you which problem you have.
"""
                )

            with gr.Column():
                decision_out = gr.Textbox(label="Decision", interactive=False)
                probability_out = gr.Number(label="Endpoint probability", interactive=False)
                context_out = gr.Number(label="Context used (s)", interactive=False)
                latency_out = gr.Number(label="Model inference (ms)", interactive=False)

        diagnostics_out = gr.Textbox(label="Diagnostics", lines=12, interactive=False)

        analyze_button.click(
            fn=lambda path: analyze(engine, path),
            inputs=audio_in,
            outputs=[
                status,
                decision_out,
                probability_out,
                context_out,
                latency_out,
                diagnostics_out,
            ],
        )

        if is_cascade:
            policy_note = f"""
### Cascade policy

Contexts {', '.join(f'{c:g}s' for c in engine.contexts)} are evaluated
cheapest-first. A stage is accepted when its probability leaves the uncertain
band `{engine.low:.2f} < p < {engine.high:.2f}`; otherwise the next context
runs. The longest context always accepts.

The band ±{PRIMARY_BAND:g} is the operating point frozen on validation
(±{BEST_F1_BAND:g} was the best-F1 band). Escalation is not free: an escalated
turn pays for every stage it ran through, which is why the diagnostics report
the evaluation count.
"""
        else:
            policy_note = f"""
### Single-context mode

Only one checkpoint is loaded, so every turn costs one full pass at
{engine.context_seconds:g}s. The 2s→4s→6s→8s cascade needs a separately trained
checkpoint per context — an 8s encoder cannot accept a 2s input, because its
positional embedding is sized for exactly {engine.n_mel_frames} mel frames.
Pass several `--checkpoint` flags to enable it.
"""

        gr.Markdown(
            policy_note
            + """
### Reading the numbers

`Endpoint probability` is the model's raw sigmoid output. It is not
temperature-calibrated here; the fitted temperature lives in
`reports/final_validation_freeze.json` and applies to the validation split it
was fitted on. Latency is measured on this machine, for this audio — it is not
a published benchmark figure.
"""
        )

    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="Path to a best.pt. Repeat for a multi-context cascade. "
        "Omitted: auto-discover under output/ and weights/.",
    )
    parser.add_argument("--device", default="auto", help="auto (default), cpu, or cuda")
    parser.add_argument("--band", type=float, default=PRIMARY_BAND, help="Cascade escalation half-width")
    parser.add_argument("--share", dest="share", action="store_true", default=True,
                        help="Create a public gradio.live link (default)")
    parser.add_argument("--no-share", dest="share", action="store_false",
                        help="Serve locally only")
    parser.add_argument("--port", type=int, default=None, help="Server port")
    args = parser.parse_args()

    if args.checkpoint:
        checkpoints = [Path(c) for c in args.checkpoint]
    else:
        checkpoints = discover_checkpoints()
        if not checkpoints:
            print(
                "No checkpoint found.\n\n"
                "Trained weights are not committed to this repository (they are ~30 MB "
                "each and are build artifacts, not source). Either:\n"
                "  - train one:  python -m training.train --config configs/a1_reference.yaml\n"
                "  - or place an existing best.pt under output/<run-name>/best.pt\n"
                "  - or point at it: python demo.py --checkpoint /path/to/best.pt\n\n"
                "See the README section 'Getting a checkpoint'.",
                file=sys.stderr,
            )
            return 1
        print(f"Auto-discovered {len(checkpoints)} checkpoint(s):")

    device = pick_device(args.device)
    print(f"Device: {device}")

    try:
        engine, description = build_engine(checkpoints, str(device))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\nFailed to load checkpoints: {exc}", file=sys.stderr)
        return 1

    if isinstance(engine, Cascade) and args.band != PRIMARY_BAND:
        engine.band = args.band
        description = (
            f"Adaptive cascade over {', '.join(f'{c:g}s' for c in engine.contexts)} "
            f"(band ±{engine.band:g})"
        )

    print(description)

    ui = build_ui(engine, description, str(device))
    ui.queue()
    ui.launch(share=args.share, server_port=args.port, show_error=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
