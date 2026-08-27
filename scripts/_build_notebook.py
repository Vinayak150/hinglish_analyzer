"""Generates notebooks/A1_reference_real.ipynb. Run: python scripts/_build_notebook.py"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip().split("\n")}


def code(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.strip("\n").split("\n"),
    }


cells = [
    md("""
# A1 — Reference Smart Turn reproduction on real v3.2 data

**Goal: a trustworthy baseline, not a good one.** This notebook reproduces the
reference architecture, training recipe, random split and 0.5 threshold, and
produces every artifact the later experiments need.

Rules enforced by the code, not by discipline:

- The official `v3.2-test` split is **never loaded**. Validation is a held-out slice of the train repo.
- The threshold stays at the reference default of 0.5. Choosing an operating point is a later experiment, fitted on validation.
- **Continuous** endpoint probabilities are saved for every validation sample — not just binary predictions.

Order of operations: **smoke (~1.5k) → dev (~32k) → stop and inspect**. The full
270,946-example run is printed as a command at the end and is never launched
automatically.

Runtime → Change runtime type → **GPU** before running anything.
"""),
    md("## 0. Get the repository into Colab"),
    code("""
# Option A -- upload hinglishturn.tar.gz through the Files panel, then:
!test -f hinglishturn.tar.gz && tar -xzf hinglishturn.tar.gz

# Option B -- clone, if you have pushed the repo somewhere:
# !git clone https://github.com/<you>/hinglishturn.git

%cd hinglishturn
!ls
"""),
    code("""
!bash scripts/colab_setup.sh
"""),
    md("""
## 1. Verify GPU / CUDA

If `cuda_available` is False, stop: the dev run is not practical on a Colab CPU.
"""),
    code("""
import subprocess, torch, os, shutil, platform

print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout or "nvidia-smi unavailable")

print("torch           ", torch.__version__)
print("cuda_available  ", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu             ", torch.cuda.get_device_name(0))
    print("gpu memory      ", f"{p.total_memory / 1024**3:.1f} GB")
    print("capability      ", f"{p.major}.{p.minor}")
    print("cuda version    ", torch.version.cuda)
else:
    print("\\n!! No GPU. Runtime > Change runtime type > GPU, then re-run.")

total, used, free = shutil.disk_usage(".")
print("disk free       ", f"{free / 1024**3:.1f} GB")
print("cpu count       ", os.cpu_count())
try:
    import psutil
    print("ram             ", f"{psutil.virtual_memory().total / 1024**3:.1f} GB")
except ImportError:
    pass
"""),
    md("""
## 2. Verify Hugging Face access

The corpus is public, so no token is normally needed. If your Colab is behind an
org proxy or the dataset is gated, run `huggingface_hub.login()` first.
"""),
    code("""
from huggingface_hub import HfApi

api = HfApi()
for repo in ["pipecat-ai/smart-turn-data-v3.2-train", "pipecat-ai/smart-turn-data-v3.2-test"]:
    info = api.dataset_info(repo)
    print(f"{repo}")
    print(f"   last modified : {info.lastModified}")
    print(f"   files         : {len(info.siblings)}")
print("\\nHugging Face reachable.")
"""),
    md("""
## 3–4. Load the real dataset and verify its schema

This checks the schema against the real object rather than trusting the Stage 1
audit, which read it from the Hub viewer API (a *partial* scan on the train
split). It fails loudly on any mismatch instead of training on something
unexpected.
"""),
    code("""
import sys
sys.path.insert(0, ".")
import json
from scripts.run_a1 import verify_schema

schema = verify_schema("pipecat-ai/smart-turn-data-v3.2-train", "train")
print(json.dumps(schema, indent=2)[:2000])
"""),
    code("""
from datasets import load_dataset

# Streaming: inspects the schema without downloading 41 GB.
ds = load_dataset("pipecat-ai/smart-turn-data-v3.2-train", split="train", streaming=True)
row = next(iter(ds))
print(f"rows     : {len(ds):,}")
print(f"columns  : {ds.column_names}")
print(f"features : {ds.features}")

row = ds[0]
print("\\nfirst row (non-audio):")
print({k: v for k, v in row.items() if k != "audio"})
# `datasets` returns either a torchcodec AudioDecoder or a legacy dict depending
# on version; training/audio_compat.py normalises both.
from training.audio_compat import audio_info
print("audio:", audio_info(row["audio"]))
"""),
    md("""
### Label balance and language mix

Recomputed here from the real object. The Stage 1 audit's train-split figures
came from a 13.3% partial scan; these do not carry that caveat.
"""),
    code("""
from collections import Counter

ep = Counter(ds["endpoint_bool"])
print("endpoint_bool :", dict(ep), f"-> {ep[True] / len(ds):.3%} complete")
print("synthetic     :", dict(Counter(ds["synthetic"])))
print("midfiller NaN :", sum(1 for v in ds["midfiller"] if v is None))
print("endfiller NaN :", sum(1 for v in ds["endfiller"] if v is None))

langs = Counter(ds["language"])
print("\\nlanguages:", len(langs))
for k, v in langs.most_common():
    mark = "  <-- Indic" if k in {"hin", "mar", "ben"} else ""
    print(f"   {k:<5} {v:>7,}  {v / len(ds):6.2%}{mark}")

print("\\nsources:")
for k, v in Counter(ds["dataset"]).most_common():
    print(f"   {k:<24} {v:>7,}  {v / len(ds):6.2%}")
"""),
    md("""
## 5. Development sample — stratified, never first-N

Before any training: build the deterministic stratified sample and read its
report. Taking the first N rows of this corpus would return one TTS generator's
shard (83 parquet files, written per source), and every metric computed on it
would describe that shard rather than the corpus.

The sampler preserves `endpoint_bool`, `language` (with Indic protection),
`synthetic`, `dataset`, duration bucket, and filler-label availability, and
**exits non-zero if its sanity checks fail** — so a skewed sample aborts the run
rather than silently training.

`run_a1_real.sh` calls this automatically, but running it standalone first lets
you read the report before committing GPU time.
"""),
    code("""
!PYTHONPATH=. python -m scripts.build_dev_sample \\
    --dataset pipecat-ai/smart-turn-data-v3.2-train \\
    --target 50000 --seed 42 --skip-cache \\
    --out results/dev_sampling_preview
"""),
    code("""
from pathlib import Path
print(Path("results/dev_sampling_preview/sampling_report.md").read_text())
"""),
    code("""
import json, pandas as pd

full = json.load(open("results/dev_sampling_preview/full_distribution.json"))
dev = json.load(open("results/dev_sampling_preview/dev_distribution.json"))

rows = []
for lang, f in full["language"].items():
    if lang == "_total":
        continue
    d = dev["language"].get(lang, {"n": 0, "frac": 0.0})
    rows.append({"language": lang, "corpus_n": f["n"], "corpus_%": 100 * f["frac"],
                 "dev_n": d["n"], "dev_%": 100 * d["frac"],
                 "delta_pp": 100 * (d["frac"] - f["frac"]),
                 "protected": lang in ("hin", "mar", "ben")})
print(pd.DataFrame(rows).sort_values("corpus_%", ascending=False).to_string(index=False))
"""),
    md("""
## 6–11. Smoke run (~1,500 examples)

One command covers: stratified sample → feature cache → split → train → validate
→ continuous probabilities → latency → the full artifact tree with config, git SHA
and environment.

Existing samples and caches are reused, never rebuilt.

At smoke scale the Indic slices will be small — Hindi's correct proportional share
of 1,500 rows is ~68. The sampler *warns* about that (low power) rather than
failing, because it is a property of the target size, not a sampling bug.
"""),
    code("""
!bash scripts/run_a1_real.sh smoke
"""),
    md("### Inspect the smoke artifacts before going further"),
    code("""
from pathlib import Path
import pandas as pd, json

RESULTS = Path("results/a1_reference_smoke")
for f in sorted(RESULTS.rglob("*")):
    if f.is_file():
        print(f"{f.relative_to(RESULTS)!s:<40} {f.stat().st_size / 1024:>9.1f} KB")

print("\\n" + "=" * 70)
print(RESULTS.joinpath("README.md").read_text())
"""),
    code("""
# The critical artifact: continuous probabilities, not just binary predictions.
preds = pd.read_parquet(RESULTS / "validation_predictions.parquet")
print(preds.dtypes)
print(preds.head())
print("\\nprobability range:", preds.endpoint_probability.min(), "->", preds.endpoint_probability.max())
print("distinct values  :", preds.endpoint_probability.nunique(), "(must be >> 2)")
"""),
    md("""
### Smoke checklist

Do not proceed to `dev` unless all of these hold:

- [ ] every artifact in the tree exists and is non-empty
- [ ] `validation_predictions.parquet` holds continuous probabilities (many distinct values, not just 0/1)
- [ ] `environment.json` records a real GPU and a non-null git SHA
- [ ] `metrics.json` reports `official_test_touched: false`
- [ ] per-slice CSVs contain the expected languages and sources
- [ ] training loss actually moved (check `training_log.csv`)
- [ ] `results/dev_sampling_smoke/sampling_report.md` shows **SANITY CHECKS PASSED**

Accuracy at smoke scale is **not** meaningful — 1,500 examples over 2 epochs is a
plumbing check, not a baseline.
"""),
    code("""
log = pd.read_csv(RESULTS / "training_log.csv")
print(log[log.event == "train"][["step", "lr", "loss_endpoint"]].to_string(index=False))
print()
print(log[log.event == "eval"][["step", "val_loss", "val_f1", "val_accuracy",
                                "val_false_interruption_rate"]].to_string(index=False))
"""),
    md("""
## Development run (~32,000 examples)

The real baseline. Expect roughly 1–3 GPU-hours including cache construction.

Colab disconnects: the feature cache and `output/` survive a reconnect as long as
the VM does. Mounting Drive and symlinking `data/cache` there is worthwhile if
you expect to be disconnected.
"""),
    code("""
# Optional: persist caches and results to Drive so a disconnect is not fatal.
# from google.colab import drive
# drive.mount('/content/drive')
# !mkdir -p /content/drive/MyDrive/hinglishturn/{cache,results}
# !ln -sfn /content/drive/MyDrive/hinglishturn/cache   data/cache
# !ln -sfn /content/drive/MyDrive/hinglishturn/results results
"""),
    code("""
!bash scripts/run_a1_real.sh dev 50000
"""),
    md("### Dev results"),
    code("""
DEV = Path("results/a1_reference_dev50k")
print(DEV.joinpath("README.md").read_text())
"""),
    md("### The dev sample's own report — read this before trusting any slice metric"),
    code("""
print(Path("results/dev_sampling_dev50k/sampling_report.md").read_text())
"""),
    code("""
m = json.loads(DEV.joinpath("metrics.json").read_text())
o = m["overall"]
print(f"n                        {m['n']:,}")
print(f"accuracy                 {o['accuracy']['value']:.4f}  "
      f"[{o['accuracy']['ci_lo']:.4f}, {o['accuracy']['ci_hi']:.4f}]")
print(f"f1                       {o['f1']:.4f}")
print(f"precision                {o['precision']:.4f}")
print(f"recall                   {o['recall']:.4f}")
print(f"false interruption rate  {o['false_interruption_rate']['value']:.4f}  "
      f"[{o['false_interruption_rate']['ci_lo']:.4f}, {o['false_interruption_rate']['ci_hi']:.4f}]")
print(f"unnecessary wait rate    {o['unnecessary_wait_rate']['value']:.4f}")
print(f"official_test_touched    {m['official_test_touched']}")
"""),
    code("""
cols = ["value", "n", "accuracy", "f1", "false_interruption_rate", "underpowered"]
for name in ["per_language", "per_synthetic", "per_duration", "per_filler", "per_dataset"]:
    df = pd.read_csv(DEV / f"{name}.csv")
    print(f"\\n=== {name} ===")
    print(df[cols].to_string(index=False))
"""),
    md("""
### Indic slices

These are **Indic-language** slices (hin / mar / ben), not Hinglish slices — the
corpus carries no code-switching label and no transcripts. Sample counts here are
small, so read the confidence intervals, not the point estimates.
"""),
    code("""
lang = pd.read_csv(DEV / "per_language.csv")
indic = lang[lang.value.isin(["hin", "mar", "ben"])]
eng = lang[lang.value == "eng"]
print(pd.concat([indic, eng])[
    ["value", "n", "accuracy", "accuracy_ci_lo", "accuracy_ci_hi", "f1",
     "false_interruption_rate", "underpowered"]
].to_string(index=False))
"""),
    md("""
## Package the results for analysis
"""),
    code("""
!tar -czf a1_results.tar.gz results/
from google.colab import files
files.download("a1_results.tar.gz")
"""),
    md("""
## Full run — do NOT launch automatically

Only after the dev artifacts have been inspected and A1 has been judged
trustworthy as a baseline:

```bash
bash scripts/run_a1_real.sh full
```

270,946 examples, ~33 GB feature cache, 12+ GPU-hours. It prompts for
confirmation.

**Stop here.** A2 (temporal), A3 (multi-task), A4 (fusion), HinglishTurnBench and
the demo all wait until A1 has been inspected.
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

out = REPO_ROOT / "notebooks" / "A1_reference_real.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out}  ({len(cells)} cells)")
