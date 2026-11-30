#!/usr/bin/env python3
"""Run one-batch embedding and relation-fidelity forwards on one A800.

The script invokes the same entrypoints used for formal evaluation.  It only
checks the GPU path and output schemas; its metrics are not PECP evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from polyfid.paths import load_paths


def _cuda_device(expected: str) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("the formal-evaluation smoke requires a CUDA device")
    name = torch.cuda.get_device_name(0)
    if expected.lower() not in name.lower():
        raise RuntimeError(f"expected an {expected} node, but CUDA reports {name}")
    properties = torch.cuda.get_device_properties(0)
    return {
        "name": name,
        "capability": list(torch.cuda.get_device_capability(0)),
        "total_memory_bytes": int(properties.total_memory),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--relations", type=Path)
    parser.add_argument("--decoy-bank", type=Path)
    parser.add_argument("--method", default="gpu_smoke")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = load_paths()
    project_root = paths.project_root
    base_checkpoint = paths.shared_model_root / "chemberta_100m_mlm"
    relations = args.relations or (
        project_root / "data/relations/train/smoke_20000/pi1m_triplets.parquet"
    )
    decoy_bank = args.decoy_bank or relations.with_name("retrieval_decoy_bank.parquet")
    relation_frame = pd.read_parquet(relations)
    if relation_frame.empty:
        raise ValueError("the evaluation smoke relation table is empty")
    if len(relation_frame) > args.batch_size:
        raise ValueError(
            "the smoke relation table must fit in one batch per anchor/positive/negative view"
        )
    job_label = os.environ.get("SLURM_JOB_ID", "manual")
    output = args.output or (
        project_root / "runs/smoke/a800" / f"{args.method}_seed-{args.seed}_{job_label}"
    )
    output.mkdir(parents=True, exist_ok=True)
    embedding_path = output / "anchor_embeddings.npz"
    fidelity_path = output / "fidelity"

    device = _cuda_device("A800")
    started = time.time()
    cache_command = [
        sys.executable,
        str(project_root / "scripts/cache_embeddings.py"),
        "--dataset",
        str(relations),
        "--checkpoint",
        str(args.checkpoint),
        "--method",
        args.method,
        "--seed",
        str(args.seed),
        "--text-column",
        "anchor_psmiles",
        "--sample-id-column",
        "triplet_id",
        "--input-view",
        "anchor",
        "--batch-size",
        str(args.batch_size),
        "--max-rows",
        str(len(relation_frame)),
        "--device",
        "cuda",
        "--output",
        str(embedding_path),
    ]
    subprocess.run(cache_command, cwd=project_root, check=True)

    fidelity_command = [
        sys.executable,
        str(project_root / "scripts/evaluate_fidelity.py"),
        "--relations",
        str(relations),
        "--decoy-bank",
        str(decoy_bank),
        "--checkpoint",
        str(args.checkpoint),
        "--base-checkpoint",
        str(base_checkpoint),
        "--method",
        args.method,
        "--seed",
        str(args.seed),
        "--batch-size",
        str(args.batch_size),
        "--max-length",
        "256",
        "--device",
        "cuda",
        "--output",
        str(fidelity_path),
    ]
    subprocess.run(fidelity_command, cwd=project_root, check=True)

    with np.load(embedding_path, allow_pickle=False) as values:
        embedding_shape = [int(value) for value in values["embeddings"].shape]
    triplet_metrics = pd.read_parquet(fidelity_path / "triplet_metrics.parquet")
    metrics = json.loads((fidelity_path / "metrics.json").read_text(encoding="utf-8"))
    if embedding_shape[0] != len(relation_frame):
        raise RuntimeError("embedding output row count does not match the smoke input")
    if len(triplet_metrics) != len(relation_frame):
        raise RuntimeError("fidelity output row count does not match the smoke input")

    report = {
        "engineering_smoke_only": True,
        "paper_evidence": False,
        "device": device,
        "checkpoint": str(args.checkpoint),
        "relations": str(relations),
        "relation_rows": int(len(relation_frame)),
        "batch_size": int(args.batch_size),
        "max_length": 256,
        "embedding_shape": embedding_shape,
        "fidelity_metrics": metrics,
        "embedding_output": str(embedding_path),
        "fidelity_output": str(fidelity_path),
        "wall_seconds": time.time() - started,
    }
    report_path = output / "smoke_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
