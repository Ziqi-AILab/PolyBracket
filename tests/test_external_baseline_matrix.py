from __future__ import annotations

import csv
import runpy
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd

from polyfid.paths import ProjectPaths


PROJECT = Path(__file__).resolve().parents[1]
GENERATOR = PROJECT / "scripts/generate_external_baseline_matrix.py"
BASELINE_CONFIG = PROJECT / "configs/downstream/external_baselines.yaml"


def _paths(tmp_path: Path) -> ProjectPaths:
    project = tmp_path / "project"
    split_root = project / "data/splits"
    split_root.mkdir(parents=True)
    for task in ("egc", "egb", "eea", "ei", "xc", "eps", "nc"):
        pd.DataFrame(
            {
                "sample_id": [f"{task}-{fold}" for fold in range(5)],
                "evaluation_fold": list(range(5)),
            }
        ).to_parquet(split_root / f"transpolymer_{task}.parquet", index=False)
    return ProjectPaths(
        project_root=project,
        shared_data_root=tmp_path / "datasets",
        shared_model_root=tmp_path / "models/chemistry",
        checkpoint_root=tmp_path / "models/paper_104/checkpoints",
    )


def test_transpolymer_external_reference_matrix_is_exact_and_deterministic(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    output = tmp_path / "generated"
    paths = _paths(tmp_path)
    jobs = namespace["write_matrix"](
        paths, output, baseline_config=BASELINE_CONFIG
    )

    assert len(jobs) == 105
    assert Counter(job.task for job in jobs) == {
        "Egc": 15,
        "Egb": 15,
        "Eea": 15,
        "Ei": 15,
        "Xc": 15,
        "EPS": 15,
        "Nc": 15,
    }
    assert {job.fold for job in jobs} == {0, 1, 2, 3, 4}
    assert {job.seed for job in jobs} == {11, 22, 33}
    assert {job.reporting_table for job in jobs} == {
        "same_split_external_reference"
    }
    assert {job.resource for job in jobs} == {"GPU-A800"}
    assert all(
        f"/{job.task.casefold()}/group_ood/fold-{job.fold}/seed-{job.seed}/"
        in job.output
        for job in jobs
    )
    assert all(
        job.checkpoint_dir.startswith(str(paths.checkpoint_root)) for job in jobs
    )
    assert {job.checkpoint_retention for job in jobs} == {"metadata"}
    assert all(job.work_dir.startswith(str(paths.project_root / "runs")) for job in jobs)
    assert all("downstream external-baseline" in job.command for job in jobs)
    assert all("--checkpoint-dir" in job.command for job in jobs)
    assert all("--checkpoint-retention metadata" in job.command for job in jobs)

    scripts = sorted(output.glob("*.sbatch"))
    assert len(scripts) == 105
    for script in (scripts[0], scripts[len(scripts) // 2], scripts[-1]):
        text = script.read_text(encoding="utf-8")
        assert "#SBATCH --partition=gpua800" in text
        assert "#SBATCH --gres=gpu:a800:1" in text
        assert "#SBATCH --qos=" not in text
        assert "source " not in text
        assert "downstream external-baseline" in text
        subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True)

    manifest = output / "transpolymer_external_reference_manifest.tsv"
    job_list = output / "transpolymer_external_reference_job_list.txt"
    with manifest.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 105
    assert len(job_list.read_text(encoding="utf-8").splitlines()) == 105

    first_manifest = manifest.read_text(encoding="utf-8")
    namespace["write_matrix"](paths, output, baseline_config=BASELINE_CONFIG)
    assert manifest.read_text(encoding="utf-8") == first_manifest


def test_matrix_uses_the_folds_present_in_each_manifest(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    paths = _paths(tmp_path)
    pd.DataFrame(
        {"sample_id": ["egc-2", "egc-7"], "evaluation_fold": [2, 7]}
    ).to_parquet(
        paths.project_root / "data/splits/transpolymer_egc.parquet", index=False
    )
    jobs = namespace["build_jobs"](
        paths, tmp_path / "generated", baseline_config=BASELINE_CONFIG
    )
    egc = [job for job in jobs if job.task == "Egc"]
    assert len(egc) == 6
    assert {job.fold for job in egc} == {2, 7}
