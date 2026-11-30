from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import yaml

from polyfid.data.public_standardization import (
    PreparedRecords,
    _combine_official_pe_i,
    extract_transpolymer_input,
    prepare_zinc20_records,
)
from polyfid.paths import ProjectPaths


PROJECT = Path(__file__).resolve().parents[1]
SHARED = PROJECT.parents[1] / "Dataset/polymer_fidelity"


def test_public_manifest_records_rebuild_and_scientific_scope() -> None:
    manifest = yaml.safe_load((SHARED / "SOURCES.yaml").read_text(encoding="utf-8"))
    required = {
        "raw_source",
        "public_access",
        "acquisition_command",
        "access_date",
        "license_or_use_note",
        "raw_unit",
        "standardized_output",
        "derived_task",
        "split_group",
        "retained_status",
        "retention_reason",
    }
    for entry in manifest["datasets"].values():
        assert required <= set(entry)

    pi1m = manifest["datasets"]["pi1m"]
    assert "MIT" in pi1m["license_or_use_note"]
    assert "academic purpose only" in pi1m["license_or_use_note"]

    openpoly = manifest["datasets"]["openpoly_website_snapshot_2026_08_08"]
    assert openpoly["retained_status"] == "conditional_external_applicability"
    assert openpoly["formal_retained"] is False
    assert openpoly["acquisition_command"] is None
    assert "not the WangGroupFDU" in openpoly["version"]


def test_pe_i_export_is_already_log10_conductivity_in_s_per_cm() -> None:
    original = pd.read_excel(
        SHARED
        / "raw/transpolymer/upstream/data/original datasets/PE_I.xlsx",
        sheet_name="Database",
    )
    exported = pd.read_csv(SHARED / "raw/transpolymer/exports/PE_I.csv")

    linear_value = float(original.loc[0, "Conductivity [S/cm]"])
    exported_value = float(exported.loc[0, "Conductivity [S/cm]"])
    assert np.isclose(exported_value, np.log10(linear_value))


def test_zinc_standardizer_deduplicates_before_assigning_splits() -> None:
    rows = [
        {"id": "a", "smiles": "CCO"},
        {"id": "b", "smiles": "CCN"},
        {"id": "c", "smiles": "CCC"},
        {"id": "d", "smiles": "CCCl"},
        {"id": "e", "smiles": "c1ccccc1"},
        {"id": "duplicate", "smiles": "OCC"},
    ]

    prepared = prepare_zinc20_records(
        rows,
        train_count=3,
        validation_count=1,
        retention_count=1,
        seed=42,
    )

    assert len(prepared.records) == 5
    assert prepared.counts["duplicates"] == 1
    assert {row["split"] for row in prepared.records} == {
        "train",
        "validation",
        "retention",
    }


def test_transpolymer_scope_fields_are_article_a_specific() -> None:
    record = extract_transpolymer_input("*CC*", task_name="Egc")

    assert record["linear_repeat_eligible"] is True
    assert record["linear_repeat_present"] is True
    assert record["linear_repeat_scope_class"] == "full"


def test_paths_default_to_excluding_conditional_openpoly(tmp_path: Path) -> None:
    default_paths = ProjectPaths.from_yaml(PROJECT / "configs/paths.yaml")
    assert default_paths.formal_openpoly is False

    config = tmp_path / "paths.yaml"
    config.write_text(
        "\n".join(
            (
                f"project_root: {tmp_path / 'project'}",
                f"shared_data_root: {tmp_path / 'data'}",
                f"shared_model_root: {tmp_path / 'models'}",
                f"checkpoint_root: {tmp_path / 'checkpoints'}",
                "formal_retained:",
                "  openpoly: true",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    assert ProjectPaths.from_yaml(config).formal_openpoly is True


def test_public_rebuild_refuses_the_frozen_standardized_directory() -> None:
    result = subprocess.run(
        [
            str(PROJECT / ".conda/env/bin/python"),
            str(PROJECT / "scripts/rebuild_public_data.py"),
            "zinc20",
            "--output-root",
            str(SHARED / "standardized/v1/rebuild_attempt"),
        ],
        cwd=PROJECT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "outside the frozen shared standardized/v1" in result.stderr


def test_pe_i_official_identity_includes_the_source_partition() -> None:
    common = {
        "sample_id": "transpolymer:PE-I:0",
        "source_row_index": 0,
        "task": "PE-I",
    }
    train = PreparedRecords(
        records=({**common, "structure_group_id": "train-group"},),
        rejected=(),
        counts={"written": 1},
        group_fields=("structure_group_id",),
    )
    test = PreparedRecords(
        records=({**common, "structure_group_id": "test-group"},),
        rejected=(),
        counts={"written": 1},
        group_fields=("structure_group_id",),
    )

    combined = _combine_official_pe_i(train, test, seed=42)
    sample_ids = {row["sample_id"] for row in combined.records}

    assert sample_ids == {
        "transpolymer:PE-I:train:0",
        "transpolymer:PE-I:test:0",
    }
    assert {row["source_sample_id"] for row in combined.records} == {
        "transpolymer:PE-I:0"
    }
