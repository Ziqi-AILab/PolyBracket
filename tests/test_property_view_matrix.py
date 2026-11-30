from __future__ import annotations

import runpy
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from polyfid.chemistry import StructureError
from polyfid.paths import ProjectPaths
from polyfid.workflows import property_view_inputs as property_view_workflow
from polyfid.workflows.property_view_inputs import (
    build_property_view_inputs,
    build_verified_property_views,
    property_view_partition_id,
)


PROJECT = Path(__file__).resolve().parents[1]
GENERATOR = PROJECT / "scripts/generate_property_view_matrix.py"


def _paths(tmp_path: Path) -> ProjectPaths:
    return ProjectPaths(
        project_root=tmp_path / "project",
        shared_data_root=tmp_path / "datasets",
        shared_model_root=tmp_path / "models/chemistry",
        checkpoint_root=tmp_path / "models/paper_104/checkpoints",
    )


def test_property_views_merge_traversal_generators_and_keep_periodic_cut_separate() -> None:
    records = pd.DataFrame(
        {
            "sample_id": ["p1", "outside"],
            "reference_text": ["*CCO*", "*CCO*.CC"],
            "structure_text": ["*CCO*", "*CCO*.CC"],
        }
    )
    views, scope = build_verified_property_views(
        records,
        partition_id="toy__structure_only",
        input_view="structure_only",
        randomized_count=5,
        atom_permutation_count=5,
        periodic_count=10,
        seed=17,
    )
    assert set(views["view_family"]) == {"traversal", "periodic_cut"}
    assert set(views["view_generator"]) == {
        "randomized_smiles",
        "atom_order_permutation",
        "alternative_periodic_cut",
    }
    assert views["view_id"].is_unique
    assert set(views["analysis_role"]) == {"equivalence_consistency"}
    assert "semantic_control" not in " ".join(views.columns)
    assert scope.set_index("sample_id").loc["outside", "structural_fidelity_eligible"] == False  # noqa: E712
    assert scope.set_index("sample_id").loc["outside", "traversal_views"] == 0
    eligible = scope.set_index("sample_id").loc["p1"]
    assert eligible["traversal_views"] == (
        eligible["randomized_traversal_views"]
        + eligible["atom_permutation_views"]
    )


def test_metadata_views_change_only_the_structure_prefix() -> None:
    records = pd.DataFrame(
        {
            "sample_id": ["p1"],
            "reference_text": ["*CCO*$temperature=300"],
            "structure_text": ["*CCO*"],
        }
    )
    views, _ = build_verified_property_views(
        records,
        partition_id="pe_i__structure_plus_metadata",
        input_view="structure_plus_metadata",
        randomized_count=3,
        atom_permutation_count=3,
        periodic_count=10,
    )
    assert not views.empty
    assert views["view_text"].str.endswith("$temperature=300").all()
    assert views["reference_text"].eq("*CCO*$temperature=300").all()


def test_observed_randomization_identity_failure_keeps_other_verified_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_randomized(*args: object, **kwargs: object) -> tuple[str, ...]:
        raise StructureError(
            "changed identity", code="randomization_changed_identity"
        )

    monkeypatch.setattr(
        property_view_workflow, "generate_randomized_smiles", fail_randomized
    )
    records = pd.DataFrame(
        {
            "sample_id": ["p1"],
            "reference_text": ["*CCO*"],
            "structure_text": ["*CCO*"],
        }
    )
    views, scope = build_verified_property_views(
        records,
        partition_id="toy__structure_only",
        input_view="structure_only",
        randomized_count=3,
        atom_permutation_count=3,
        periodic_count=10,
    )
    assert "randomized_smiles" not in set(views["view_generator"])
    assert "atom_order_permutation" in set(views["view_generator"])
    assert "alternative_periodic_cut" in set(views["view_generator"])
    assert scope.loc[0, "generation_failure"] == (
        "randomized_smiles:randomization_changed_identity"
    )
    assert scope.loc[0, "randomized_traversal_views"] == 0
    assert scope.loc[0, "atom_permutation_views"] > 0


def test_split_aware_builder_uses_only_formal_test_records(tmp_path: Path) -> None:
    records = pd.DataFrame(
        {
            "sample_id": ["train", "validation", "test"],
            "canonical_text": ["*CCO*", "*CCN*", "*CCO*"],
            "label": [1.0, 2.0, 3.0],
        }
    )
    roles = pd.DataFrame(
        {
            "sample_id": records["sample_id"],
            "split": ["train", "validation", "test"],
            "group_id": ["g0", "g1", "g2"],
        }
    )
    dataset = tmp_path / "toy.parquet"
    split = tmp_path / "toy_split.parquet"
    records.to_parquet(dataset, index=False)
    roles.to_parquet(split, index=False)
    manifest = pd.DataFrame(
        [
            {
                "arm": "C",
                "representation_seed": 0,
                "replicate_role": "fixed_reference",
                "dataset": str(dataset),
                "split_manifest": str(split),
                "task": "TOY",
                "protocol": "group_ood",
                "protocol_role": "primary_polymer_evaluation",
                "input_view": "structure_only",
                "fold": 0,
                "label_column": "label",
                "label_fraction": 1.0,
                "subsample_id": 0,
                "probe_state_dir": "states",
            },
            {
                "arm": "A0",
                "representation_seed": 42,
                "replicate_role": "independent_pretraining",
                "dataset": str(dataset),
                "split_manifest": str(split),
                "task": "TOY",
                "protocol": "group_ood",
                "protocol_role": "primary_polymer_evaluation",
                "input_view": "structure_only",
                "fold": 0,
                "label_column": "label",
                "label_fraction": 1.0,
                "subsample_id": 0,
                "probe_state_dir": "states",
            },
        ]
    )
    manifest_path = tmp_path / "probes.tsv"
    manifest.to_csv(manifest_path, sep="\t", index=False)
    output = tmp_path / "views"
    report = build_property_view_inputs(
        manifest_path,
        output,
        randomized_count=2,
        atom_permutation_count=2,
        periodic_count=2,
    )
    partition = property_view_partition_id(dataset, "structure_only")
    rows = pd.read_parquet(output / "partitions" / f"{partition}.parquet")
    assert set(rows["sample_id"]) == {"test"}
    assert report["test_records"] == 1
    task_scope = pd.read_csv(output / "task_scope_census.tsv", sep="\t")
    assert len(task_scope) == 1
    assert task_scope.loc[0, "test_records"] == 1
    assert task_scope.loc[0, "records_with_atom_permutation"] == 1


def test_matrix_has_31_a800_caches_and_local_full_data_units(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    paths = _paths(tmp_path)
    rows = []
    for representation in namespace["build_representations"](paths):
        rows.append(
            {
                "arm": representation.arm,
                "representation_seed": representation.representation_seed,
                "replicate_role": representation.replicate_role,
                "dataset": str(tmp_path / "toy.parquet"),
                "split_manifest": str(tmp_path / "roles.parquet"),
                "task": "TOY",
                "protocol": "group_ood",
                "protocol_role": "primary_polymer_evaluation",
                "input_view": "structure_only",
                "fold": 0,
                "label_column": "label",
                "label_fraction": 1.0,
                "subsample_id": 0,
                "probe_state_dir": "states",
            }
        )
    manifest = tmp_path / "probes.tsv"
    pd.DataFrame(rows).to_csv(manifest, sep="\t", index=False)
    gpu, cpu = namespace["write_matrix"](
        paths,
        probe_manifest=manifest,
        output_root=tmp_path / "generated",
        prediction_root=tmp_path / "prediction_matrix",
    )
    assert len(gpu) == 31
    assert len(cpu) == 31
    assert sum(job.arm == "C" for job in gpu) == 1
    assert {job.resource for job in gpu} == {"GPU-A800"}
    assert all("--run-record" in job.command for job in gpu)
    assert all(job.run_record.endswith(".json") for job in gpu)
    assert {unit.resource for unit in cpu} == {"CPU"}
    assert set(unit.label_fraction for unit in cpu) == {1.0}
    assert set(unit.subsample_id for unit in cpu) == {0}
    assert len(
        (tmp_path / "prediction_matrix/property_view_local_command_list.txt")
        .read_text()
        .splitlines()
    ) == 31
    for script in list((tmp_path / "generated/embeddings").glob("*.sbatch"))[:2]:
        text = script.read_text()
        assert "#SBATCH --gres=gpu:a800:1" in text
        assert "#SBATCH --qos=" not in text
        subprocess.run(["bash", "-n", str(script)], check=True)


def test_property_view_matrix_excludes_conditional_openpoly_by_default(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(GENERATOR))
    paths = _paths(tmp_path)
    registry = paths.project_root / "data/derived/property_views/registry.tsv"
    registry.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "partition_id": [
                "toy__structure_only",
                "openpoly_live_2026_08_08__structure_only",
            ]
        }
    ).to_csv(registry, sep="\t", index=False)
    jobs = namespace["build_embedding_jobs"](paths, tmp_path / "generated")
    formal_registry = pd.read_csv(jobs[0].input_registry, sep="\t")
    assert formal_registry["partition_id"].tolist() == ["toy__structure_only"]

    rows = []
    for task in ("TOY", "OpenPoly:Tg_K"):
        rows.append(
            {
                "arm": "A0",
                "representation_seed": 42,
                "replicate_role": "independent_pretraining",
                "dataset": str(tmp_path / f"{task}.parquet"),
                "split_manifest": str(tmp_path / f"{task}.roles.parquet"),
                "task": task,
                "protocol": "group_ood",
                "protocol_role": "external_applicability",
                "input_view": "structure_only",
                "fold": 0,
                "label_column": "label",
                "label_fraction": 1.0,
                "subsample_id": 0,
                "probe_state_dir": "states",
            }
        )
    manifest = tmp_path / "probes.tsv"
    pd.DataFrame(rows).to_csv(manifest, sep="\t", index=False)

    units = namespace["build_prediction_units"](paths, manifest)
    assert [unit.task for unit in units] == ["TOY"]
