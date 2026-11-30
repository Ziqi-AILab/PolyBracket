#!/usr/bin/env python
"""Canonicalised-input copy of the relation test set (E1 baseline).

Every string (anchor, positive, negative, decoy) is replaced by the upstream
canonical PSMILES of the same structure. The original files are untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path("data/relations/test")
DERIVED = Path("data/derived/pi1m_periodic_identity.parquet")
OUT = Path("data/relations/test_canonical")
CANONICAL_COLUMNS = ["sample_id", "canonical_psmiles"]


def base_id(value: object) -> str:
    return str(value).split("::")[0]


def main() -> int:
    canonical = pd.read_parquet(DERIVED, columns=CANONICAL_COLUMNS)
    canonical["sample_id"] = canonical["sample_id"].astype(str)
    mapping = dict(zip(canonical["sample_id"], canonical["canonical_psmiles"].astype(str)))

    triplets = pd.read_parquet(ROOT / "pi1m_triplets.parquet")
    decoys = pd.read_parquet(ROOT / "retrieval_decoy_bank.parquet")
    OUT.mkdir(parents=True, exist_ok=True)

    stats = {"rows": int(len(triplets)), "decoy_rows": int(len(decoys))}
    missing = {"anchor": 0, "positive": 0, "negative": 0, "decoy": 0}

    def remap(ids, texts, key):
        out = []
        for sid, text in zip(ids, texts):
            value = mapping.get(base_id(sid))
            if value is None:
                missing[key] += 1
                out.append(str(text))
            else:
                out.append(value)
        return pd.Series(out, index=texts.index)

    triplets["anchor_psmiles"] = remap(
        triplets["anchor_sample_id"], triplets["anchor_psmiles"], "anchor"
    )
    triplets["positive_psmiles"] = remap(
        triplets["positive_sample_id"], triplets["positive_psmiles"], "positive"
    )
    triplets["negative_psmiles"] = remap(
        triplets["negative_sample_id"], triplets["negative_psmiles"], "negative"
    )
    decoys["decoy_psmiles"] = remap(
        decoys["sample_id"], decoys["decoy_psmiles"], "decoy"
    )

    same_anchor_positive = int(
        (triplets["anchor_psmiles"].astype(str) == triplets["positive_psmiles"].astype(str)).sum()
    )
    same_anchor_negative = int(
        (triplets["anchor_psmiles"].astype(str) == triplets["negative_psmiles"].astype(str)).sum()
    )
    by_family = (
        triplets.groupby("positive_relation")["anchor_psmiles"]
        .apply(lambda _: None)
        .index.tolist()
    )
    family_collapse = {}
    for family, frame in triplets.groupby("positive_relation"):
        family_collapse[str(family)] = int(
            (frame["anchor_psmiles"].astype(str) == frame["positive_psmiles"].astype(str)).sum()
        )

    triplets.to_parquet(OUT / "pi1m_triplets.parquet", index=False)
    decoys.to_parquet(OUT / "retrieval_decoy_bank.parquet", index=False)
    for name in ("supplemental_topology_controls.parquet", "semantic_applicability_controls.parquet"):
        source = ROOT / name
        if source.is_file():
            pd.read_parquet(source).to_parquet(OUT / name, index=False)

    summary = {
        "rows": stats["rows"],
        "decoy_rows": stats["decoy_rows"],
        "missing_mapping": missing,
        "anchor_equals_positive_after_canonicalisation": same_anchor_positive,
        "anchor_equals_negative_after_canonicalisation": same_anchor_negative,
        "families": family_collapse,
        "note": (
            "Canonicalising both the anchor and its boundary-shifted rewrite maps them to the "
            "same string, so the boundary-shift triplet is satisfied by construction. Topology "
            "negatives remain distinct strings and are therefore unaffected."
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
