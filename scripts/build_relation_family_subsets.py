#!/usr/bin/env python
"""Build positive-family subsets of the verified relation training set.

Reads data/relations/train/pi1m_triplets.parquet and writes one filtered
copy per positive_relation family. The original file is never modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

FAMILIES = {
    "alternative_periodic_cut": "cutonly",
    "randomized_traversal": "traversalonly",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/relations/train/pi1m_triplets.parquet")
    parser.add_argument("--out-root", default="data/relations")
    args = parser.parse_args()

    source = Path(args.source)
    frame = pd.read_parquet(source)
    if "positive_relation" not in frame.columns:
        raise SystemExit("positive_relation column missing")

    summary = {"source": str(source), "rows_total": int(len(frame)), "families": {}}
    for family, tag in FAMILIES.items():
        subset = frame.loc[frame["positive_relation"].astype(str) == family].copy()
        if subset.empty:
            raise SystemExit(f"no rows for family {family}")
        target_dir = Path(args.out_root) / f"train_{tag}"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / "pi1m_triplets.parquet"
        subset.reset_index(drop=True).to_parquet(target, index=False)
        summary["families"][family] = {
            "tag": tag,
            "rows": int(len(subset)),
            "path": str(target),
        }
        print(f"{family}: {len(subset)} rows -> {target}")

    (Path(args.out_root) / "train_family_subsets_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["families"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
