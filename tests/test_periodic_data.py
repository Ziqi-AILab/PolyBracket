from __future__ import annotations

import pandas as pd

from polyfid.paths import ProjectPaths
from polyfid.workflows.downstream_protection import (
    _candidate_periodic_fields,
    _repeat_components,
    collect_downstream_repeat_candidates,
)
from polyfid.workflows.periodic_data import (
    _pecp_retention_flags,
    _periodic_fields,
    _retained_roles,
)


def test_periodic_identity_fields_distinguish_legacy_one_cell_collision() -> None:
    first = _periodic_fields(("a", "*C=C*"))
    second = _periodic_fields(("b", "*=C=C=*"))
    assert first["closed_smiles_v2"] == second["closed_smiles_v2"]
    assert first["periodic_identity"] != second["periodic_identity"]


def test_periodic_split_keeps_heldout_role_without_relabelling() -> None:
    frame = pd.DataFrame(
        {
            "periodic_identity": ["same", "same", "train-only"],
            "source_split": ["train", "test", "train"],
        }
    )
    retained = _retained_roles(frame)
    assert retained.tolist() == [False, True, True]


def test_periodic_table_keeps_one_deterministic_representative() -> None:
    frame = pd.DataFrame(
        {
            "sample_id": ["train-late", "heldout", "train-early", "other"],
            "source_row_index": [9, 4, 2, 3],
            "periodic_identity": ["shared", "shared", "shared", "other"],
            "source_split": ["train", "test", "test", "train"],
        }
    )

    flags = _pecp_retention_flags(frame, {"other"})

    assert flags["representative"].tolist() == [False, False, True, True]
    assert flags["cross_split_duplicate"].tolist() == [True, False, False, False]
    assert flags["same_split_duplicate"].tolist() == [False, True, False, False]
    assert flags["downstream_overlap"].tolist() == [False, False, False, True]
    assert flags["retained"].tolist() == [False, False, True, False]


def test_downstream_component_extraction_ignores_molecular_sections() -> None:
    assert _repeat_components(["*CC*.*COC*", "CCO|*CCC*"]) == (
        "*CC*",
        "*COC*",
        "CCO",
        "*CCC*",
    )
    assert _candidate_periodic_fields("*CC*")["scope_status"] == "representable"
    assert _candidate_periodic_fields("CCO")["scope_status"] == "non_applicable"
    assert _candidate_periodic_fields("not a smiles")["scope_status"] == "invalid"


def test_protection_collection_does_not_read_molecular_retention_manifests(
    tmp_path,
) -> None:
    project = tmp_path / "project"
    shared = tmp_path / "shared"
    splits = project / "data/splits"
    transpolymer = shared / "standardized/v1/transpolymer"
    splits.mkdir(parents=True)
    transpolymer.mkdir(parents=True)
    pd.DataFrame(
        {
            "sample_id": ["polymer-heldout", "polymer-train"],
            "structure_only_text": ["*CC*|CCO", "*COC*"],
        }
    ).to_parquet(transpolymer / "egc.parquet", index=False)
    pd.DataFrame(
        {
            "sample_id": ["polymer-heldout", "polymer-train"],
            "split": ["test", "train"],
        }
    ).to_parquet(splits / "transpolymer_egc.parquet", index=False)
    pd.DataFrame(
        {"sample_id": ["molecule-heldout"], "split": ["test"]}
    ).to_parquet(splits / "esol.parquet", index=False)
    paths = ProjectPaths(project, shared, tmp_path / "models", tmp_path / "weights")

    candidates, summary = collect_downstream_repeat_candidates(paths)

    assert set(candidates["candidate_psmiles"]) == {"*CC*", "CCO"}
    assert set(candidates["source_dataset"]) == {"transpolymer_egc"}
    assert set(summary["source_counts"]) == {"transpolymer_egc"}
