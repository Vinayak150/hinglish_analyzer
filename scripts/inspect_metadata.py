"""
Inspect the corpus metadata: strata census and the language x source crosstab.

Motivated by a real observation. On corpus-shaped synthetic metadata the sampler
found **552** strata over
`endpoint_bool x language x synthetic x dataset x filler_annotated`
(= 2 x 23 x 12, because the synthetic generator draws language and source
independently). On the real corpus it found **66**.

66 = 2 x 33. Since `endpoint_bool` is ~50/50 across the corpus it contributes its
factor of 2, and `synthetic` and `filler_annotated` are per-source properties, so
33 is the number of distinct **(language, source)** pairs that actually occur --
out of 23 x 12 = 276 possible.

If that holds, language and source corpus are close to collinear in this dataset,
and the consequences are not cosmetic:

  * A per-language metric is partly a per-source metric. "Hindi is harder" and
    "the corpus that happens to contain Hindi is harder" become difficult to
    separate, and the second is a statement about a TTS engine.
  * The multi-task confound flagged in the Stage 1 audit gets worse: filler
    annotation is determined by source, and source is nearly determined by
    language, so a filler head can score well by learning language identity.
  * Grouping the split by `dataset` would also group it by language, which would
    leave some languages entirely absent from validation.

This script turns that inference into a measurement. Run it against the metadata
cache -- no network, no audio.

Usage:
    python -m scripts.inspect_metadata
    python -m scripts.inspect_metadata --metadata-json data/synthetic_metadata.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_columns(args) -> dict[str, list]:
    if args.metadata_json:
        return json.loads(Path(args.metadata_json).read_text())

    from training.metadata_reader import METADATA_COLUMNS, cache_path_for, load_cached

    cache = cache_path_for(args.dataset, REPO_ROOT / args.metadata_cache)
    cols = load_cached(cache, METADATA_COLUMNS)
    if cols is None:
        raise SystemExit(
            f"no metadata cache at {cache}.\n"
            "Run the sampler once to populate it:\n"
            f"  python -m scripts.build_dev_sample --target 50000 --seed 42 --skip-cache "
            f"--out results/dev_sampling_50k"
        )
    print(f"[meta] loaded {len(cols['id']):,} rows from cache {cache.name}")
    return cols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="pipecat-ai/smart-turn-data-v3.2-train")
    ap.add_argument("--metadata-cache", default="data/metadata_cache")
    ap.add_argument("--metadata-json", default=None)
    ap.add_argument("--out", default="reports/metadata_structure.json")
    args = ap.parse_args()

    from training.sampling import METADATA_DIMS, filler_annotated

    raw = load_columns(args)
    n = len(raw["id"])
    cols = {
        "endpoint_bool": [bool(v) for v in raw["endpoint_bool"]],
        "language": raw["language"],
        "synthetic": [bool(v) for v in raw["synthetic"]],
        "dataset": raw["dataset"],
        "filler_annotated": [filler_annotated(m, e)
                             for m, e in zip(raw["midfiller"], raw["endfiller"])],
    }

    # --- strata census -----------------------------------------------------
    strata = Counter(zip(*[[str(v) for v in cols[d]] for d in METADATA_DIMS]))
    lang_source = Counter(zip(cols["language"], cols["dataset"]))
    n_langs = len(set(cols["language"]))
    n_sources = len(set(cols["dataset"]))

    print(f"\nrows                       {n:,}")
    print(f"languages                  {n_langs}")
    print(f"sources                    {n_sources}")
    print(f"possible (lang, source)    {n_langs * n_sources}")
    print(f"observed (lang, source)    {len(lang_source)}"
          f"   [{100 * len(lang_source) / (n_langs * n_sources):.1f}% of possible]")
    print(f"observed strata            {len(strata)}")

    # --- is each per-source property really constant per source? -----------
    per_source: dict[str, dict] = defaultdict(lambda: {"synthetic": set(), "filler": set(),
                                                       "languages": set(), "n": 0})
    for lang, src, syn, fil in zip(cols["language"], cols["dataset"],
                                   cols["synthetic"], cols["filler_annotated"]):
        b = per_source[src]
        b["n"] += 1
        b["synthetic"].add(syn)
        b["filler"].add(fil)
        b["languages"].add(lang)

    synthetic_is_per_source = all(len(v["synthetic"]) == 1 for v in per_source.values())
    filler_is_per_source = all(len(v["filler"]) == 1 for v in per_source.values())
    print(f"\nsynthetic constant per source        {synthetic_is_per_source}")
    print(f"filler annotation constant per source {filler_is_per_source}")

    print(f"\n{'source':<26} {'rows':>9} {'langs':>6}  synthetic  filler")
    for src, v in sorted(per_source.items(), key=lambda kv: -kv[1]["n"]):
        print(f"{src:<26} {v['n']:>9,} {len(v['languages']):>6}  "
              f"{str(sorted(v['synthetic'])[0]):<9}  {sorted(v['filler'])[0]}")

    # --- how concentrated is each language in one source? ------------------
    per_lang = defaultdict(Counter)
    for lang, src in zip(cols["language"], cols["dataset"]):
        per_lang[lang][src] += 1

    print(f"\n{'language':<10} {'rows':>9} {'sources':>8} {'top source':<24} {'share':>7}")
    rows_out = []
    for lang, c in sorted(per_lang.items(), key=lambda kv: -sum(kv[1].values())):
        total = sum(c.values())
        top, top_n = c.most_common(1)[0]
        share = top_n / total
        mark = "  <-- Indic" if lang in {"hin", "mar", "ben"} else ""
        print(f"{lang:<10} {total:>9,} {len(c):>8} {top:<24} {share:>6.1%}{mark}")
        rows_out.append({"language": lang, "rows": total, "n_sources": len(c),
                         "top_source": top, "top_source_share": share})

    mean_conc = sum(r["top_source_share"] for r in rows_out) / len(rows_out)
    print(f"\nmean single-source concentration per language: {mean_conc:.1%}")
    if mean_conc > 0.8:
        print(
            "\n[!] Language and source corpus are close to collinear.\n"
            "    Per-language metrics are partly per-source metrics: a per-language gap may be a\n"
            "    statement about a TTS engine rather than about the language. Report language and\n"
            "    source slices side by side, and do NOT group the split by `dataset` -- it would\n"
            "    also group by language and leave some languages absent from validation."
        )

    report = {
        "rows": n,
        "n_languages": n_langs,
        "n_sources": n_sources,
        "observed_language_source_pairs": len(lang_source),
        "possible_language_source_pairs": n_langs * n_sources,
        "observed_strata": len(strata),
        "synthetic_constant_per_source": synthetic_is_per_source,
        "filler_annotation_constant_per_source": filler_is_per_source,
        "mean_single_source_concentration": mean_conc,
        "per_language": rows_out,
        "per_source": {
            src: {"rows": v["n"], "n_languages": len(v["languages"]),
                  "languages": sorted(v["languages"]),
                  "synthetic": sorted(v["synthetic"]), "filler": sorted(v["filler"])}
            for src, v in sorted(per_source.items(), key=lambda kv: -kv[1]["n"])
        },
        "language_source_pairs": {f"{l}|{s}": c for (l, s), c in
                                  sorted(lang_source.items(), key=lambda kv: -kv[1])},
    }
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nreport -> {out}")


if __name__ == "__main__":
    main()
