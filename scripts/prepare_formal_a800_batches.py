#!/usr/bin/env python3
"""Write stable formal A800 submission batches and summarize their progress."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
GENERATED = PROJECT / "slurm/generated"
DEFAULT_OUTPUT = GENERATED / "formal_a800_batches"
MATRICES = {
    "adaptation": GENERATED
    / "postpretraining/adaptation/adaptation_manifest.tsv",
    "chemprop": GENERATED
    / "controlled_baselines/chemprop/chemprop_dpnn_manifest.tsv",
    "transpolymer": GENERATED
    / "external_reference/transpolymer/transpolymer_external_reference_manifest.tsv",
    "periogt": GENERATED
    / "external_reference/graph_models/periogt_external_reference_manifest.tsv",
    "grin": GENERATED
    / "external_reference/graph_models/grin_external_reference_manifest.tsv",
}
FORMAL_LOG_DIRS = (
    PROJECT / "logs/slurm/controlled_chemprop",
    PROJECT / "logs/slurm/external_transpolymer",
    PROJECT / "logs/slurm/external_periogt",
    PROJECT / "logs/slurm/external_grin",
)


def _slug(value: str) -> str:
    return "".join(char.lower() if char.isalnum() else "_" for char in value).strip("_")


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _batch_name(matrix: str, row: dict[str, str]) -> str:
    if matrix == "adaptation":
        return f"{row['method']}_{row['arm']}"
    if matrix == "chemprop":
        return _slug(row["task"])
    return matrix


def _record_complete(path: str) -> bool:
    record = Path(path)
    if not record.is_file():
        return False
    return json.loads(record.read_text(encoding="utf-8")).get("status") == "complete"


def _complete(matrix: str, row: dict[str, str]) -> bool:
    if not Path(row["output"]).is_file():
        return False
    if matrix in {"adaptation", "chemprop"}:
        return _record_complete(row["run_record"]) and (
            matrix != "adaptation" or Path(row["model_output"]).is_file()
        )
    return (Path(row["work_dir"]) / "run/run.json").is_file()


def _accepted(path: Path) -> int:
    accepted = path.with_name(path.name + ".accepted.tsv")
    if not accepted.is_file():
        return 0
    with accepted.open(encoding="utf-8") as handle:
        return len({line.split("\t", 1)[0] for line in handle if line.strip()})


def write_batches(output_root: Path) -> list[dict[str, object]]:
    # Slurm opens stdout/stderr before the job body can create directories.
    for directory in FORMAL_LOG_DIRS:
        directory.mkdir(parents=True, exist_ok=True)

    inventory: list[dict[str, object]] = []
    for matrix, manifest in MATRICES.items():
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in _read(manifest):
            groups[_batch_name(matrix, row)].append(row)
        matrix_dir = output_root / matrix
        matrix_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in sorted(groups.items()):
            job_list = matrix_dir / f"{name}.txt"
            job_list.write_text(
                "\n".join(row["script"] for row in rows) + "\n", encoding="utf-8"
            )
            inventory.append(
                {
                    "matrix": matrix,
                    "batch": name,
                    "jobs": len(rows),
                    "job_list": str(job_list),
                    "source_manifest": str(manifest),
                }
            )
    inventory_path = output_root / "batch_inventory.tsv"
    with inventory_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(inventory[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(inventory)
    return inventory


def report(output_root: Path) -> None:
    rows_by_batch: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for matrix, manifest in MATRICES.items():
        for row in _read(manifest):
            rows_by_batch[(matrix, _batch_name(matrix, row))].append(row)

    print("matrix\tbatch\tcomplete\taccepted\ttotal\tjob_list")
    for (matrix, batch), rows in sorted(rows_by_batch.items()):
        job_list = output_root / matrix / f"{batch}.txt"
        print(
            matrix,
            batch,
            sum(_complete(matrix, row) for row in rows),
            _accepted(job_list),
            len(rows),
            job_list,
            sep="\t",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write", "status"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    if args.command == "write":
        inventory = write_batches(output_root)
        print(
            f"batches={len(inventory)} jobs={sum(int(row['jobs']) for row in inventory)}; "
            "no jobs were submitted"
        )
    report(output_root)


if __name__ == "__main__":
    main()
