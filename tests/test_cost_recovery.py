from __future__ import annotations

import csv
import json
import runpy
import shlex
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

from polyfid.baselines.restoration import (
    verify_prediction_roundtrip,
    write_retained_description,
)
from polyfid.paths import ProjectPaths


PROJECT = Path(__file__).resolve().parents[1]
GENERATOR = PROJECT / "scripts/generate_cost_recovery_matrix.py"


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _fixture(tmp_path: Path):
    config = yaml.safe_load((PROJECT / "configs/downstream/cost_recovery.yaml").read_text())
    paths = ProjectPaths(tmp_path / "project", tmp_path / "data", tmp_path / "models", tmp_path / "weights")
    paths.project_root.mkdir()
    for method, relative in config["original_manifests"].items():
        rows = []
        for task in config["tasks"]:
            arguments = [
                "${PYTHON_BIN}", "-m", "polyfid.cli", "downstream", "baseline",
                "--work-dir", f"/original/{method}/{task}",
                "--checkpoint-dir", f"/original/checkpoints/{method}/{task}",
                "--checkpoint-retention", "metadata", "--output", f"/original/{method}/{task}.parquet",
                "--epochs", "50", "--batch-size", "32", "--learning-rate", "0.0001",
            ]
            if method == "chemprop":
                arguments.extend(["--run-record", f"/original/{task}.json"])
            if method == "periogt":
                arguments.extend(["--cache-dir", f"/original/cache/{task}"])
            if method == "transpolymer":
                arguments.extend(["--max-length", "512"])
            rows.append({
                "task": task, "method": method, "protocol": "group_ood", "fold": "0", "seed": "11",
                "dataset": f"/public/{task}.parquet", "split_manifest": f"/split/{task}.parquet",
                "job_id": f"original_{method}_{task}", "output": f"/original/{method}/{task}.parquet",
                "command": shlex.join(arguments),
            })
        _write_manifest(paths.project_root / relative, rows)
    prep = [{
        "task": task, "dataset": f"/public/{task}.parquet", "split_manifest": f"/split/{task}.parquet",
        "command": shlex.join(["python", "-m", "polyfid.cli", "downstream", "external-prepare", "--cache-dir", f"/original/cache/{task}", "--preprocess-workers", "8"]),
    } for task in config["tasks"]]
    _write_manifest(paths.project_root / config["original_periogt_prepare_manifest"], prep)
    return paths, config


def test_recovery_only_redirects_paths_and_retention(tmp_path: Path):
    namespace = runpy.run_path(str(GENERATOR))
    paths, config = _fixture(tmp_path)
    jobs, preparation = namespace["build_jobs"](paths, config)
    assert len(jobs) == 28 and len(preparation) == 7
    assert Counter(row["method"] for row in jobs) == {key: 7 for key in config["methods"]}
    assert {row["task"] for row in jobs[:4]} == {"EGC"}
    changed = {"--work-dir", "--checkpoint-dir", "--checkpoint-retention", "--output", "--run-record", "--cache-dir"}
    for row in jobs:
        before = shlex.split(row["original_command"])
        after = shlex.split(row["command"])
        assert len(before) == len(after)
        for index in range(1, len(before)):
            if before[index - 1] not in changed:
                assert before[index] == after[index]
        assert after[after.index("--checkpoint-retention") + 1] == "trainable"
        assert row["original_output"] != row["output"]
        assert Path(row["selected_model_path"]).is_relative_to(paths.checkpoint_root / "cost_recovery")
        assert row["dtype"] == ("float64" if row["method"] == "transpolymer" else "float32")
    assert all(row["gpus"] == 0 and "sbatch" not in row["command"] for row in preparation)


def test_generated_jobs_are_single_a800_and_cpu_preparation_is_not_slurm(tmp_path: Path):
    namespace = runpy.run_path(str(GENERATOR))
    paths, config = _fixture(tmp_path)
    outcome = namespace["write_matrix"](paths, config)
    assert outcome["recovery_jobs"] == 28
    generated = Path(outcome["slurm_root"])
    for script in generated.glob("*.sbatch"):
        source = script.read_text()
        assert "#SBATCH --gres=gpu:a800:1" in source
        assert "#SBATCH --time=01:00:00" in source
        assert "#SBATCH --qos=" not in source
        assert "external-prepare" not in source
        subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True)
    assert len((generated / "recovery_egc_first4.txt").read_text().splitlines()) == 4
    assert len((generated / "recovery_remaining24.txt").read_text().splitlines()) == 24


def test_retained_scaler_and_prediction_roundtrip(tmp_path: Path):
    write_retained_description(
        tmp_path, config={"max_length": 512, "use_float64": True},
        target_scaler={"kind": "standard", "mean": 1.25, "std": 2.5},
    )
    scaler = json.loads((tmp_path / "target_scaler.json").read_text())
    normalized = np.array([-0.5, 0.5, 1.0])
    expected = normalized * 2.5 + 1.25
    report = verify_prediction_roundtrip(
        expected, normalized * scaler["std"] + scaler["mean"], tmp_path / "reload_check.json",
    )
    assert report["maximum_absolute_difference"] == 0
    assert report["test_rows"] == 3
    with pytest.raises(AssertionError):
        verify_prediction_roundtrip(expected, normalized, tmp_path / "wrong_scale.json")
    assert not (tmp_path / "wrong_scale.json").exists()
