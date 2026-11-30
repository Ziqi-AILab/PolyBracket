from __future__ import annotations

import runpy
import shlex
import subprocess
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from polyfid.paths import ProjectPaths


PROJECT = Path(__file__).resolve().parents[1]
GENERATOR = PROJECT / "scripts/generate_controlled_baseline_matrix.py"
CONFIG = PROJECT / "configs/downstream/controlled_baselines.yaml"


def _manifest(path: Path, folds: tuple[int, ...] | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if folds is None:
        pd.DataFrame({"sample_id": ["sample-0"], "split": ["train"]}).to_parquet(
            path, index=False
        )
    else:
        pd.DataFrame(
            {
                "sample_id": [f"sample-{fold}" for fold in folds],
                "evaluation_fold": list(folds),
            }
        ).to_parquet(path, index=False)


def _paths(tmp_path: Path) -> ProjectPaths:
    project = tmp_path / "project"
    split_root = project / "data/splits"
    _manifest(split_root / "aldeghi_pair_id.parquet", (0,))
    _manifest(split_root / "aldeghi_family_ood.parquet", tuple(range(9)))
    _manifest(split_root / "aldeghi_butina_cluster.parquet", tuple(range(5)))
    _manifest(split_root / "aldeghi_random.parquet", tuple(range(10)))
    for task in ("eea", "egb", "egc", "ei", "eps", "nc", "opv", "pe_ii", "xc"):
        _manifest(split_root / f"transpolymer_{task}.parquet", tuple(range(5)))
    _manifest(split_root / "transpolymer_pe_i_official_group_disjoint.parquet", (0,))
    for name in ("openpoly", "esol", "freesolv", "lipophilicity"):
        _manifest(split_root / f"{name}.parquet", None)
    return ProjectPaths(
        project_root=project,
        shared_data_root=tmp_path / "datasets",
        shared_model_root=tmp_path / "models/chemistry",
        checkpoint_root=tmp_path / "models/paper_104/checkpoints",
    )


def test_controlled_baselines_cover_the_frozen_probe_task_units(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    paths = _paths(tmp_path)
    specs = namespace["build_specs"](paths)
    classical = namespace["build_classical_jobs"](paths, config_path=CONFIG)
    chemprop = namespace["build_chemprop_jobs"](
        paths, tmp_path / "chemprop", config_path=CONFIG
    )

    assert len(specs) == 1_785
    assert len(classical) == 16_065
    assert len(chemprop) == 5_355
    assert Counter(job.method for job in classical) == {
        "ecfp-ridge": 1_785,
        "rdkit-ridge": 1_785,
        "nearest-neighbor": 1_785,
        "ecfp-xgboost": 5_355,
        "rdkit-xgboost": 5_355,
    }
    assert {job.seed for job in chemprop} == {11, 22, 33}
    assert {job.resource for job in classical} == {"CPU"}
    assert {job.execution_path for job in classical} == {
        "[CPU → local, no sbatch]"
    }
    assert {job.resource for job in chemprop} == {"GPU-A800"}
    assert {job.execution_path for job in chemprop} == {"[GPU-A800 → sbatch]"}
    assert {job.checkpoint_retention for job in chemprop} == {"metadata"}
    assert {job.reporting_table for job in classical + chemprop} == {
        "controlled_common_table"
    }

    detailed = [
        spec for spec in specs if spec.task in {"EA", "IP", "EGC", "XC"}
    ]
    assert {spec.label_fraction for spec in detailed} == {
        0.01,
        0.05,
        0.10,
        0.25,
        0.50,
        1.00,
    }
    assert {
        spec.subsample_id for spec in specs if spec.label_fraction < 1.0
    } == {0, 1, 2, 3, 4}
    assert {
        spec.subsample_id for spec in specs if spec.label_fraction == 1.0
    } == {0}
    pe_i = [spec for spec in specs if spec.task == "PE-I"]
    assert {spec.input_view for spec in pe_i} == {
        "structure_only",
        "structure_plus_metadata",
    }
    assert all("--run-record" in job.command for job in classical + chemprop)
    assert not any(spec.task.startswith("OpenPoly:") for spec in specs)

    script = tmp_path / "sample.sbatch"
    script.write_text(namespace["_render_chemprop_script"](chemprop[0]), encoding="utf-8")
    text = script.read_text(encoding="utf-8")
    assert "#SBATCH --partition=gpua800" in text
    assert "#SBATCH --gres=gpu:a800:1" in text
    assert "#SBATCH --qos=" not in text
    assert "--checkpoint-dir" in text
    assert "--checkpoint-retention metadata" in text
    subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True)


def test_controlled_baselines_include_openpoly_only_when_enabled(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    paths = _paths(tmp_path)
    enabled = ProjectPaths(
        project_root=paths.project_root,
        shared_data_root=paths.shared_data_root,
        shared_model_root=paths.shared_model_root,
        checkpoint_root=paths.checkpoint_root,
        formal_openpoly=True,
    )

    specs = namespace["build_specs"](enabled)

    assert len({spec.task for spec in specs if spec.task.startswith("OpenPoly:")}) == 30


def test_classical_commands_are_local_and_have_a_batch_runner(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    jobs = namespace["build_classical_jobs"](_paths(tmp_path), config_path=CONFIG)
    assert all("sbatch" not in job.command for job in jobs)
    runner = PROJECT / "scripts/run_local_controlled_baseline_manifest.py"
    assert runner.is_file()
    subprocess.run(
        [str(PROJECT / ".conda/env/bin/python"), str(runner), "--help"],
        check=True,
        capture_output=True,
    )


def test_local_classical_runner_resumes_completed_rows(tmp_path: Path) -> None:
    runner = PROJECT / "scripts/run_local_controlled_baseline_manifest.py"
    output_paths = [tmp_path / f"output-{index}" for index in range(2)]
    record_paths = [tmp_path / f"record-{index}" for index in range(2)]
    output_paths[0].write_text("complete\n", encoding="utf-8")
    record_paths[0].write_text("complete\n", encoding="utf-8")
    command = shlex.join(
        (
            str(PROJECT / ".conda/env/bin/python"),
            "-c",
            (
                "from pathlib import Path; "
                f"Path({str(output_paths[1])!r}).write_text('complete'); "
                f"Path({str(record_paths[1])!r}).write_text('complete')"
            ),
        )
    )
    manifest = tmp_path / "manifest.tsv"
    pd.DataFrame(
        {
            "job_id": ["already-complete", "new-row"],
            "output": [str(path) for path in output_paths],
            "run_record": [str(path) for path in record_paths],
            "command": ["/bin/false", command],
        }
    ).to_csv(manifest, sep="\t", index=False)
    status = tmp_path / "status.txt"
    failures = tmp_path / "failures.tsv"
    subprocess.run(
        [
            str(PROJECT / ".conda/env/bin/python"),
            str(runner),
            "--manifest",
            str(manifest),
            "--all",
            "--workers",
            "2",
            "--skip-complete",
            "--progress-every",
            "1",
            "--status-file",
            str(status),
            "--failure-log",
            str(failures),
        ],
        check=True,
        capture_output=True,
    )
    assert output_paths[1].is_file()
    assert record_paths[1].is_file()
    text = status.read_text(encoding="utf-8")
    assert "skipped_complete=1" in text
    assert "succeeded_this_run=1" in text
    assert "failed_this_run=0" in text
    assert len(failures.read_text(encoding="utf-8").splitlines()) == 1


def test_classical_runner_writes_complete_prediction_and_run_rows(tmp_path: Path) -> None:
    dataset = tmp_path / "endpoint.parquet"
    manifest = tmp_path / "split.parquet"
    output = tmp_path / "predictions.parquet"
    run_record = tmp_path / "run.json"
    feature_cache = tmp_path / "features/ecfp.npz"
    sample_ids = [f"s{index}" for index in range(10)]
    pd.DataFrame(
        {
            "sample_id": sample_ids,
            "task": ["Egc"] * 10,
            "canonical_text": [
                "CC",
                "CCC",
                "CO",
                "CCO",
                "CN",
                "CCN",
                "C=C",
                "C#N",
                "COC",
                "CCCl",
            ],
            "label": [float(index) for index in range(10)],
        }
    ).to_parquet(dataset, index=False)
    pd.DataFrame(
        {
            "sample_id": sample_ids,
            "task": ["Egc"] * 10,
            "group_id": [f"g{index}" for index in range(10)],
            "evaluation_fold": [0] * 10,
            "split": ["train"] * 6 + ["validation"] * 2 + ["test"] * 2,
        }
    ).to_parquet(manifest, index=False)
    subprocess.run(
        [
            str(PROJECT / ".conda/env/bin/python"),
            str(PROJECT / "scripts/evaluate_classical_baselines.py"),
            "run",
            "--method",
            "ecfp-ridge",
            "--dataset",
            str(dataset),
            "--split-manifest",
            str(manifest),
            "--task",
            "Egc",
            "--protocol",
            "group_ood",
            "--fold",
            "0",
            "--seeds",
            "0",
            "--label-fraction",
            "0.5",
            "--subsample-id",
            "2",
            "--input-view",
            "structure_only",
            "--feature-cache",
            str(feature_cache),
            "--output",
            str(output),
            "--run-record",
            str(run_record),
        ],
        check=True,
        capture_output=True,
        cwd=PROJECT,
    )
    predictions = pd.read_parquet(output)
    assert len(predictions) == 2
    assert feature_cache.is_file()
    with np.load(feature_cache, allow_pickle=False) as cached:
        assert cached["sample_ids"].dtype.kind == "U"
    assert set(predictions["label_fraction"]) == {0.5}
    assert set(predictions["subsample_id"]) == {2}
    assert set(predictions["input_view"]) == {"structure_only"}
    assert set(predictions["method"]) == {"baseline_ecfp_ridge"}
    record = json.loads(run_record.read_text(encoding="utf-8"))
    assert record["stage"] == "downstream_controlled_baseline"
    assert record["seed"] == 0
    assert record["input_paths"] == [str(dataset), str(manifest), str(feature_cache)]
    assert record["output_path"] == str(output)
    assert record["resources"]["execution_path"] == "[CPU → local, no sbatch]"
