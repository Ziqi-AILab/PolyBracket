from __future__ import annotations

import csv
import json
import runpy
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd

from polyfid.paths import ProjectPaths


PROJECT = Path(__file__).resolve().parents[1]
GENERATOR = PROJECT / "scripts/generate_postpretraining_matrix.py"
LOCAL_RUNNER = PROJECT / "scripts/run_local_probe_manifest.py"
FORMAL_LOCAL_RUNNER = PROJECT / "scripts/run_formal_frozen_probes.py"
DEVELOPMENT_SELECTOR = PROJECT / "scripts/select_property_head_from_development.py"


def _paths(tmp_path: Path) -> ProjectPaths:
    return ProjectPaths(
        project_root=tmp_path / "project",
        shared_data_root=tmp_path / "datasets",
        shared_model_root=tmp_path / "models/chemistry",
        checkpoint_root=tmp_path / "models/paper_104/checkpoints",
    )


def test_representation_matrix_has_one_fixed_C_and_thirty_formal_checkpoints(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    representations = namespace["build_representations"](_paths(tmp_path))
    assert len(representations) == 31
    reference = [item for item in representations if item.arm == "C"]
    assert len(reference) == 1
    assert reference[0].representation_seed == 0
    assert reference[0].replicate_role == "fixed_reference"
    assert reference[0].checkpoint == reference[0].base_checkpoint

    trained = [item for item in representations if item.arm != "C"]
    assert len(trained) == 30
    assert Counter(item.arm for item in trained) == {
        "B0": 5,
        "A0": 5,
        "A_att": 5,
        "A_gcl": 5,
        "A_eqs": 5,
        "B_eqs": 5,
    }
    assert all(item.checkpoint.name == "token-100.pt" for item in trained)
    assert all(item.base_checkpoint.name == "chemberta_100m_mlm" for item in trained)


def test_formal_evaluation_matrix_is_31_by_6_one_a800_jobs(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    output = tmp_path / "generated/evaluation"
    jobs = namespace["write_evaluation_matrix"](_paths(tmp_path), output)

    assert len(jobs) == 186
    assert Counter(job.stage for job in jobs) == {
        "embedding_structure_only": 31,
        "embedding_pe_i_metadata": 31,
        "fidelity_relations": 31,
        "fidelity_invariance": 31,
        "fidelity_boundary_mlm": 31,
        "retention_zinc50k_mlm": 31,
    }
    assert Counter(job.arm for job in jobs)["C"] == 6
    assert {job.representation_seed for job in jobs if job.arm == "C"} == {0}
    assert {job.resource for job in jobs} == {"GPU-A800"}
    assert {job.execution_path for job in jobs} == {"[GPU-A800 → sbatch]"}
    assert all("--base-checkpoint" in job.command for job in jobs)
    assert all(
        "token-100.pt" in job.checkpoint for job in jobs if job.arm != "C"
    )
    structure_jobs = [job for job in jobs if job.stage == "embedding_structure_only"]
    assert all("--input-view valid" in job.command for job in structure_jobs)

    scripts = sorted(output.glob("*.sbatch"))
    assert len(scripts) == 186
    for script in (scripts[0], scripts[75], scripts[-1]):
        text = script.read_text(encoding="utf-8")
        assert "#SBATCH --partition=gpua800" in text
        assert "#SBATCH --gres=gpu:a800:1" in text
        assert "#SBATCH --qos=" not in text
        subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True)
    assert len((output / "evaluation_job_list.txt").read_text().splitlines()) == 186


def test_mechanism_control_evaluation_matrix_is_targeted_and_one_a800(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    output = tmp_path / "generated/mechanism_controls"
    jobs = namespace["write_mechanism_control_evaluation_matrix"](
        _paths(tmp_path), output
    )
    frame = pd.DataFrame([job.__dict__ for job in jobs])

    assert len(jobs) == 12
    assert Counter(frame["stage"]) == {
        "fidelity_boundary_mlm": 6,
        "fidelity_relations": 6,
    }
    assert set(frame["representation_seed"]) == {42, 123, 777}
    assert set(frame["replicate_role"]) == {"three_seed_mechanism_control"}
    assert set(frame["resource"]) == {"GPU-A800"}
    assert set(frame["execution_path"]) == {"[GPU-A800 → sbatch]"}

    boundary = frame.loc[frame["stage"].eq("fidelity_boundary_mlm")]
    relations = frame.loc[frame["stage"].eq("fidelity_relations")]
    assert set(boundary["arm"]) == {
        "matched_random_masking",
        "permuted_boundary_masking",
    }
    assert set(relations["arm"]) == {
        "equivalence_only",
        "topology_negative_only",
    }
    assert boundary["command"].str.contains("evaluate_boundary_mlm.py").all()
    assert relations["command"].str.contains("evaluate_fidelity.py").all()
    assert relations["command"].str.contains("--decoy-bank").all()
    assert relations["command"].str.contains("--supplemental-controls").all()
    assert frame["checkpoint"].str.contains("/pretraining/controls/").all()
    assert frame["checkpoint"].map(lambda value: Path(value).name).eq("token-100.pt").all()
    assert boundary["output_path"].str.contains("/fidelity/boundary_mlm/").all()
    assert relations["output_path"].str.contains("/fidelity/relations/").all()

    scripts = sorted(output.glob("*.sbatch"))
    assert len(scripts) == 12
    for script in scripts:
        text = script.read_text(encoding="utf-8")
        assert "#SBATCH --partition=gpua800" in text
        assert "#SBATCH --gres=gpu:a800:1" in text
        assert "#SBATCH --time=00:15:00" in text
        assert "#SBATCH --qos=" not in text
        subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True)
    assert len(
        (output / "mechanism_control_evaluation_job_list.txt")
        .read_text()
        .splitlines()
    ) == 12
    assert len(
        pd.read_csv(
            output / "mechanism_control_evaluation_manifest.tsv", sep="\t"
        )
    ) == 12


def test_token_efficiency_matrix_uses_matched_fixed_masks_without_duplicate_final(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    output = tmp_path / "generated/token_efficiency"
    jobs = namespace["write_token_efficiency_matrix"](_paths(tmp_path), output)
    frame = pd.DataFrame([job.__dict__ for job in jobs])

    assert len(jobs) == 60
    assert set(frame["arm"]) == {"A0", "B0"}
    assert set(frame["representation_seed"]) == {42, 123, 777, 2025, 2026}
    assert set(frame["checkpoint_percent"]) == {1, 5, 10, 25, 50, 100}
    assert frame.groupby(["arm", "representation_seed"]).size().eq(6).all()
    assert all(
        Path(row.checkpoint).name == f"token-{int(row.checkpoint_percent):03d}.pt"
        for row in frame.itertuples()
    )
    final = frame.loc[frame["checkpoint_percent"].eq(100)]
    assert set(Path(path).name for path in final["checkpoint"]) == {"token-100.pt"}
    assert set(frame["split"]) == {"validation"}
    assert set(Path(path).name for path in frame["dataset"]) == {
        "pi1m_periodic_identity.parquet"
    }
    assert set(frame["mask_seed"]) == {10407}
    assert all("evaluate_uniform_mlm.py" in command for command in frame["command"])
    assert all("--mask-probability 0.15" in command for command in frame["command"])
    assert len(list(output.glob("*.sbatch"))) == 60


def test_frozen_probe_manifest_covers_declared_tasks_views_folds_and_curves(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    paths = _paths(tmp_path)
    recipe = paths.project_root / "configs/downstream/selected_property_head.yaml"
    jobs = namespace["build_probe_jobs"](paths, learning_rate_recipe=recipe)
    frame = pd.DataFrame([job.__dict__ for job in jobs])

    # OpenPoly is conditional and therefore absent from the default formal matrix.
    assert len(jobs) == 55_335
    assert frame.groupby(["arm", "representation_seed"], dropna=False).size().nunique() == 1
    assert int(frame.groupby(["arm", "representation_seed"]).size().iloc[0]) == 1_785
    assert set(frame["resource"]) == {"CPU"}
    assert set(frame["execution_path"]) == {"[CPU → local, no sbatch]"}
    assert set(frame["head_seeds"]) == {"11,22,33"}

    reference = frame.loc[frame["arm"].eq("C")]
    assert set(reference["representation_seed"]) == {0}
    pe_i = reference.loc[reference["task"].eq("PE-I")]
    assert set(pe_i["protocol"]) == {"official_group_disjoint"}
    assert set(pe_i["input_view"]) == {
        "structure_only",
        "structure_plus_metadata",
    }
    assert set(
        pe_i.loc[pe_i["input_view"].eq("structure_only"), "protocol_role"]
    ) == {"primary_controlled_comparison"}
    assert set(
        pe_i.loc[pe_i["input_view"].eq("structure_plus_metadata"), "protocol_role"]
    ) == {"secondary_additional_information_reference"}

    openpoly = reference.loc[reference["task"].str.startswith("OpenPoly:")]
    assert openpoly.empty
    detailed = reference.loc[reference["task"].isin({"EA", "IP", "EGC", "XC"})]
    assert set(detailed["label_fraction"]) == {0.01, 0.05, 0.10, 0.25, 0.50, 1.00}
    assert set(frame.loc[frame["label_fraction"].eq(1.0), "subsample_id"]) == {0}
    assert set(frame.loc[frame["label_fraction"].lt(1.0), "subsample_id"]) == {
        0,
        1,
        2,
        3,
        4,
    }
    state_rows = frame.loc[frame["probe_state_dir"].astype(bool)]
    assert len(state_rows) == 3_007
    assert state_rows["label_fraction"].eq(1.0).all()
    assert state_rows["subsample_id"].eq(0).all()
    assert not state_rows["protocol_role"].eq("molecular_retention").any()


def test_probe_writer_produces_only_local_commands(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    paths = _paths(tmp_path)
    output = tmp_path / "probe_manifest"
    jobs = namespace["write_probe_matrix"](
        paths,
        output,
        learning_rate_recipe=tmp_path / "selected_property_head.yaml",
    )
    assert len(jobs) == 55_335
    assert not list(output.glob("*.sbatch"))
    commands = (output / "frozen_probe_command_list.txt").read_text().splitlines()
    assert len(commands) == 55_335
    assert all("run_local_probe_manifest.py" in command for command in commands[:10])
    with (output / "frozen_probe_manifest.tsv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 55_335


def test_property_head_lr_development_uses_only_dev_seeds_and_all_candidates(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    paths = _paths(tmp_path)
    slurm_output = tmp_path / "property_lr_slurm"
    probe_output = tmp_path / "property_lr_cpu"
    embedding_jobs, probe_jobs = namespace["write_property_head_development_matrix"](
        paths,
        slurm_output_dir=slurm_output,
        probe_output_dir=probe_output,
        warm_learning_rate=3e-5,
    )
    frame = pd.DataFrame([job.__dict__ for job in probe_jobs])

    assert len(embedding_jobs) == 4
    assert {job.representation_seed for job in embedding_jobs} == {13, 37}
    assert {job.arm for job in embedding_jobs} == {"A0"}
    assert all(Path(job.checkpoint).name == "final_model" for job in embedding_jobs)
    assert all("--base-checkpoint" in job.command for job in embedding_jobs)
    assert len(list(slurm_output.glob("*.sbatch"))) == 4

    # 100 full-data task/protocol/fold/view units x two dev seeds x three LRs.
    assert len(probe_jobs) == 600
    assert set(frame["representation_seed"]) == {13, 37}
    assert set(frame["learning_rate"].astype(float)) == {1e-4, 3e-4, 1e-3}
    assert set(frame["label_fraction"]) == {1.0}
    assert set(frame["subsample_id"]) == {0}
    assert set(frame["resource"]) == {"CPU"}
    assert not list(probe_output.glob("*.sbatch"))
    assert len(
        (probe_output / "property_head_development_command_list.txt")
        .read_text()
        .splitlines()
    ) == 600


def test_local_probe_completion_requires_final_record_and_all_outputs(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(LOCAL_RUNNER))
    output = tmp_path / "predictions.parquet"
    metrics = tmp_path / "validation_metrics.parquet"
    state_dir = tmp_path / "states"
    row = pd.Series(
        {
            "output": output,
            "metrics_output": metrics,
            "probe_state_dir": state_dir,
        }
    )

    output.touch()
    metrics.touch()
    state_dir.mkdir()
    for seed in (11, 22, 33):
        (state_dir / f"head_seed-{seed}.npz").touch()
    output.with_suffix(".run_record.json").write_text(
        json.dumps({"status": "complete"}), encoding="utf-8"
    )

    assert namespace["row_is_complete"](row)
    metrics.unlink()
    assert not namespace["row_is_complete"](row)


def test_openpoly_requires_explicit_formal_retention(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    paths = _paths(tmp_path)
    enabled = ProjectPaths(
        project_root=paths.project_root,
        shared_data_root=paths.shared_data_root,
        shared_model_root=paths.shared_model_root,
        checkpoint_root=paths.checkpoint_root,
        formal_openpoly=True,
    )

    tasks = {
        spec.task
        for spec in namespace["_probe_specs"](enabled)
        if spec.task.startswith("OpenPoly:")
    }

    assert len(tasks) == 30


def test_adaptation_matrix_matches_declared_lora_and_full_scope(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    output = tmp_path / "generated/adaptation"
    jobs = namespace["write_adaptation_matrix"](_paths(tmp_path), output)
    frame = pd.DataFrame([job.__dict__ for job in jobs])

    assert len(jobs) == 2_940
    assert frame["method"].value_counts().to_dict() == {"lora": 2_520, "full": 420}
    assert set(frame.loc[frame["method"].eq("lora"), "arm"]) == {
        "B0",
        "A0",
        "A_att",
        "A_gcl",
        "A_eqs",
        "B_eqs",
    }
    full = frame.loc[frame["method"].eq("full")]
    lora = frame.loc[frame["method"].eq("lora")]
    assert set(full["arm"]) == {"A0", "A_eqs"}
    assert set(full["task"]) == {"EA", "EGC"}
    assert set(frame["adaptation_seed"]) == {11, 22, 33}
    assert set(lora["checkpoint_retention"]) == {"trainable"}
    assert set(full["checkpoint_retention"]) == {"metadata"}
    assert all(path.endswith(".pt") for path in lora["model_output"])
    assert all(path.endswith(".json") for path in full["model_output"])
    assert all("/runs/adaptation/model_metadata/" in path for path in full["model_output"])
    assert set(frame["resource"]) == {"GPU-A800"}
    assert all(path.endswith("token-100.pt") for path in frame["checkpoint"])
    assert all("--base-checkpoint" in command for command in frame["command"])
    assert all("--checkpoint-retention" in command for command in frame["command"])

    scripts = sorted(output.glob("*.sbatch"))
    assert len(scripts) == 2_940
    assert len((output / "lora_job_list.txt").read_text().splitlines()) == 2_520
    assert len((output / "full_job_list.txt").read_text().splitlines()) == 420
    assert len(pd.read_csv(output / "lora_manifest.tsv", sep="\t")) == 2_520
    assert len(pd.read_csv(output / "full_manifest.tsv", sep="\t")) == 420
    for script in (scripts[0], scripts[len(scripts) // 2], scripts[-1]):
        text = script.read_text(encoding="utf-8")
        assert "#SBATCH --partition=gpua800" in text
        assert "#SBATCH --gres=gpu:a800:1" in text
        assert "#SBATCH --qos=" not in text
        subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True)


def test_local_probe_runner_reads_only_selected_development_recipe(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(LOCAL_RUNNER))
    recipe = tmp_path / "selected.yaml"
    recipe.write_text(
        "selected_recipe:\n  property_head_learning_rate: 0.0003\n",
        encoding="utf-8",
    )
    row = pd.Series(
        {
            "learning_rate_recipe": str(recipe),
            "dataset": "records.parquet",
            "split_manifest": "roles.parquet",
            "embeddings": "embeddings.npz",
            "task": "EA",
            "protocol": "family_ood",
            "label_column": "ea_ev",
            "fold": 0,
            "label_fraction": 0.1,
            "subsample_id": 2,
            "task_type": "regression",
            "output": "predictions.parquet",
            "probe_state_dir": "probe_states",
        }
    )
    command = namespace["command_for_row"](row, python="python")
    assert command[0:2] == ["python", "scripts/evaluate_downstream.py"]
    assert command[command.index("--learning-rate") + 1] == "0.0003"
    assert command[command.index("--device") + 1] == "cpu"
    assert command[command.index("--probe-state-dir") + 1] == "probe_states"

    without_state = row.copy()
    without_state["probe_state_dir"] = ""
    no_state_command = namespace["command_for_row"](without_state, python="python")
    assert "--probe-state-dir" not in no_state_command

    numeric = row.copy()
    numeric["learning_rate"] = "0.001"
    numeric["learning_rate_recipe"] = str(tmp_path / "not_needed.yaml")
    numeric["metrics_output"] = "validation_metrics.parquet"
    development_command = namespace["command_for_row"](numeric, python="python")
    assert development_command[development_command.index("--learning-rate") + 1] == "0.001"
    assert development_command[
        development_command.index("--metrics-output") + 1
    ] == "validation_metrics.parquet"


def test_formal_local_runner_balances_every_manifest_row_once() -> None:
    namespace = runpy.run_path(str(FORMAL_LOCAL_RUNNER))
    ranges = namespace["balanced_ranges"](55_335, 8)
    assert ranges[0][0] == 0
    assert ranges[-1][1] == 55_335
    assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
    assert max(stop - start for start, stop in ranges) - min(
        stop - start for start, stop in ranges
    ) <= 1


def test_property_head_selector_uses_task_protocol_view_units(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(DEVELOPMENT_SELECTOR))
    metrics = pd.DataFrame(
        {
            "learning_rate": [1e-4, 1e-4, 3e-4, 3e-4],
            "task": ["EA", "EA", "EA", "EA"],
            "protocol": ["family_ood"] * 4,
            "input_view": ["structure_only"] * 4,
            "validation_loss": [1.0, 3.0, 0.5, 1.5],
        }
    )
    units = namespace["selection_units"](metrics)
    assert len(units) == 2
    assert units.set_index("learning_rate").loc[1e-4, "validation_loss"] == 2.0
    assert units.set_index("learning_rate").loc[3e-4, "validation_loss"] == 1.0
