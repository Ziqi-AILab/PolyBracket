from __future__ import annotations

import csv
import runpy
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

from polyfid.baselines.grin import _native_max_aggregate
from polyfid.baselines.periogt_prepare_bridge import run_upstream_script
from polyfid.paths import ProjectPaths, load_paths


PROJECT = Path(__file__).resolve().parents[1]
GENERATOR = PROJECT / "scripts/generate_graph_external_baseline_matrix.py"
CONFIG = PROJECT / "configs/downstream/external_baselines.yaml"
LOCAL_PREP_RUNNER = PROJECT / "scripts/run_local_periogt_prepare_manifest.py"


def _paths(tmp_path: Path) -> ProjectPaths:
    project = tmp_path / "project"
    splits = project / "data/splits"
    splits.mkdir(parents=True)
    for task in ("egc", "egb", "eea", "ei", "xc", "eps", "nc"):
        pd.DataFrame(
            {
                "sample_id": [f"{task}-{fold}" for fold in range(5)],
                "evaluation_fold": list(range(5)),
            }
        ).to_parquet(splits / f"transpolymer_{task}.parquet", index=False)
    return ProjectPaths(
        project_root=project,
        shared_data_root=tmp_path / "data",
        shared_model_root=tmp_path / "models/chemistry",
        checkpoint_root=tmp_path / "models/paper_104/checkpoints",
    )


def test_native_grin_max_reduction_matches_released_operation_and_backpropagates() -> None:
    source = torch.tensor([[1.0, 3.0], [2.0, 0.0], [-1.0, 4.0]], requires_grad=True)
    index = torch.tensor([0, 0, 2])
    output = _native_max_aggregate(None, source, index, dim_size=4)
    expected = torch.tensor([[2.0, 3.0], [0.0, 0.0], [-1.0, 4.0], [0.0, 0.0]])
    assert torch.equal(output, expected)
    output.sum().backward()
    assert torch.isfinite(source.grad).all()


def test_periogt_prepare_bridge_maps_checkpoint_loading_to_cpu(
    tmp_path: Path, monkeypatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_load(*args, **kwargs):
        calls.append(dict(kwargs))
        return {}

    monkeypatch.setattr(torch, "load", fake_load)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    upstream = tmp_path / "prepare.py"
    upstream.write_text("import torch\ntorch.load('checkpoint.pt')\n", encoding="utf-8")

    run_upstream_script(upstream, [])

    assert calls == [{"map_location": "cpu"}]


def test_graph_external_matrix_is_complete_deterministic_and_single_a800(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    output = tmp_path / "generated"
    paths = _paths(tmp_path)
    prepare, periogt, grin = namespace["write_matrices"](
        paths, output, baseline_config=CONFIG
    )

    assert len(prepare) == 7
    assert len(periogt) == 105
    assert len(grin) == 105
    assert Counter(job.task for job in periogt) == {
        task: 15 for task in ("Egc", "Egb", "Eea", "Ei", "Xc", "EPS", "Nc")
    }
    assert {job.fold for job in periogt + grin} == {0, 1, 2, 3, 4}
    assert {job.seed for job in periogt + grin} == {11, 22, 33}
    assert {job.gpus for job in prepare} == {0}
    assert {job.resource for job in prepare} == {"CPU"}
    assert {job.execution_path for job in prepare} == {"[CPU → local, no sbatch]"}
    assert {job.gpus for job in periogt + grin} == {1}
    assert {job.resource for job in periogt + grin} == {"GPU-A800"}
    assert {job.execution_path for job in periogt + grin} == {
        "[GPU-A800 → sbatch]"
    }
    assert all("external-prepare" in job.command for job in prepare)
    assert all("sbatch" not in job.command for job in prepare)
    assert all(not job.script for job in prepare)
    assert all("--baseline periogt" in job.command for job in periogt)
    assert all("--baseline grin" in job.command for job in grin)
    assert all("--cache-dir" in job.command for job in periogt)
    assert {job.checkpoint_retention for job in periogt + grin} == {"metadata"}
    assert all("--checkpoint-retention metadata" in job.command for job in periogt + grin)

    scripts = [Path(job.script) for job in periogt + grin]
    assert len(scripts) == 210
    for script in (scripts[0], scripts[105], scripts[-1]):
        text = script.read_text(encoding="utf-8")
        assert "#SBATCH --partition=gpua800" in text
        assert "#SBATCH --gres=gpu:a800:1" in text
        assert "#SBATCH --qos=" not in text
        subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True)

    commands = (output / "periogt_prepare_command_list.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(commands) == 7
    assert all("external-prepare" in command for command in commands)
    assert not (output / "periogt_prepare_job_list.txt").exists()

    for name, count in (
        ("periogt_prepare_manifest.tsv", 7),
        ("periogt_external_reference_manifest.tsv", 105),
        ("grin_external_reference_manifest.tsv", 105),
        ("graph_external_reference_training_manifest.tsv", 210),
    ):
        with (output / name).open(encoding="utf-8") as handle:
            assert len(list(csv.DictReader(handle, delimiter="\t"))) == count

    first = (output / "graph_external_reference_training_manifest.tsv").read_text(
        encoding="utf-8"
    )
    namespace["write_matrices"](paths, output, baseline_config=CONFIG)
    assert (
        output / "graph_external_reference_training_manifest.tsv"
    ).read_text(encoding="utf-8") == first

    subprocess.run(
        [str(PROJECT / ".conda/env/bin/python"), str(LOCAL_PREP_RUNNER), "--help"],
        check=True,
        capture_output=True,
    )


def test_real_graph_external_probe_artifacts_match_the_active_assets() -> None:
    paths = load_paths()
    periogt = pd.read_json(
        paths.project_root / "runs/smoke/external_probe/periogt.json", typ="series"
    )
    grin = pd.read_json(
        paths.project_root / "runs/smoke/external_probe/grin.json", typ="series"
    )
    assert bool(periogt["checkpoint_loaded"])
    assert int(periogt["descriptor_count"]) == 1613
    assert int(periogt["representative_fingerprint_size"]) == 1191
    assert list(periogt["representative_prompt_shape"]) == [5, 10, 768]
    assert bool(grin["source_loaded"])
    assert grin["reduction_backend"] == "torch.scatter_reduce"
