"""
Generate corpus-shaped fake metadata for testing the dev sampler offline.

Reproduces the real v3.2-train marginals reported by the Hub statistics API
(scaled to the true 270,946 rows) so the sampler can be exercised at real scale
and with real skew -- chirp3_1 at ~54%, Hindi at ~4.5%, Marathi at ~2.5%, and the
~20% block of rows with no filler annotation -- without touching the network.

Correlations between dimensions are deliberately included: filler annotation is
made a strict function of source corpus, matching the Stage 1 finding that the
NaN mask is a per-source property. A sampler that looks fine on independent
dimensions can still fail on the joint distribution, which is what this catches.

Metadata only -- no audio, no durations. Duration is a stage-B dimension.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import numpy as np

# Scaled from the Hub statistics API partial scan of v3.2-train (35,915 rows).
LANGUAGE_SHARES = {
    "eng": 8668, "spa": 2223, "rus": 1702, "por": 1665, "nld": 1650, "hin": 1633,
    "deu": 1575, "fra": 1565, "pol": 1131, "kor": 1111, "ind": 1101, "tur": 1097,
    "nor": 1085, "vie": 1074, "zho": 1057, "fin": 1055, "ben": 1045, "ara": 947,
    "ukr": 939, "jpn": 939, "ita": 920, "mar": 885, "dan": 848,
}
SOURCE_SHARES = {
    "chirp3_1": 19535, "chirp3_2": 8979, "liva_1": 4114, "midcentury_1": 1085,
    "mundo_1": 493, "human_5": 469, "rime_2": 467, "orpheus_endfiller_1": 214,
    "orpheus_grammar_1": 192, "orpheus_midfiller_1": 180, "chirp3_3_short": 91,
    "human_convcollector_1": 96,
}
# Sources whose rows carry no filler annotation (~20% of the corpus).
UNANNOTATED_SOURCES = {"chirp3_2", "midcentury_1", "human_convcollector_1"}
HUMAN_SOURCES = {"human_5", "human_convcollector_1", "liva_1", "mundo_1"}


def _draw(rng, shares: dict, n: int) -> list[str]:
    keys = list(shares)
    p = np.array([shares[k] for k in keys], dtype=np.float64)
    return [keys[i] for i in rng.choice(len(keys), size=n, p=p / p.sum())]


def build(n: int, seed: int) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    languages = _draw(rng, LANGUAGE_SHARES, n)
    sources = _draw(rng, SOURCE_SHARES, n)
    endpoint = rng.random(n) < 0.4986          # matches the reported 49.86% complete
    # UUID-shaped ids, 36 chars like the real corpus, built from 128 random bits.
    hi = rng.integers(0, 2**64, size=n, dtype=np.uint64)
    lo = rng.integers(0, 2**64, size=n, dtype=np.uint64)
    ids = [str(uuid.UUID(int=(int(a) << 64) | int(b))) for a, b in zip(hi, lo)]

    midfiller, endfiller, synthetic = [], [], []
    for src, ep in zip(sources, endpoint):
        if src in UNANNOTATED_SOURCES:
            midfiller.append(None)
            endfiller.append(None)
        else:
            midfiller.append(bool(rng.random() < 0.52))
            # endfiller is far more likely on incomplete turns, as in the real data
            endfiller.append(bool(rng.random() < (0.55 if not ep else 0.10)))
        synthetic.append(src not in HUMAN_SOURCES)

    return {
        "id": ids,
        "language": languages,
        "dataset": sources,
        "endpoint_bool": [bool(v) for v in endpoint],
        "midfiller": midfiller,
        "endfiller": endfiller,
        "synthetic": synthetic,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=270946)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/synthetic_metadata.json")
    args = ap.parse_args()

    meta = build(args.n, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta))
    print(f"wrote {out}  n={args.n:,}  ({out.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
