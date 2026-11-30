from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from polyfid.baselines.external import (
    detect_external_assets,
    external_model_text,
    materialize_external_fold,
    read_external_predictions,
)
from polyfid.baselines.transpolymer import load_transpolymer_tokenizer
from polyfid.paths import load_paths


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_id": ["train-0", "val-0", "test-0", "test-1"],
            "split": ["train", "validation", "test", "test"],
            "label": [1.0, 2.0, 3.0, 4.0],
            "model_text": ["*CC*", "*CO*", "*CN*", "*CF*"],
            "canonical_structure_sections": [
                np.asarray(["*CC*"]),
                np.asarray(["*CO*"]),
                np.asarray(["*CN*"]),
                np.asarray(["*CF*"]),
            ],
            "raw_text": [
                "[*:1]CC[*:2]|1.0|<1-2:1.0:1.0",
                "[*:1]CO[*:2]|1.0|<1-2:1.0:1.0",
                "[*:1]CN[*:2]|1.0|<1-2:1.0:1.0",
                "[*:1]CF[*:2]|1.0|<1-2:1.0:1.0",
            ],
            "group_id": ["g0", "g1", "g2", "g3"],
            "family_id": [None, None, "f2", "f3"],
            "cluster_id": [None, None, "c2", "c3"],
            "structural_fidelity_eligible": [True, True, True, True],
            "scope_class": ["linear_repeat"] * 4,
        }
    )


def test_external_fold_materialization_preserves_exact_roles_and_rows(tmp_path: Path) -> None:
    frame = _frame()
    files = materialize_external_fold(
        frame, tmp_path, baseline="transpolymer", task="Egc"
    )
    assert [path.name for path in files] == ["train.csv", "validation.csv", "test.csv"]
    assert pd.read_csv(files[0])["sample_id"].tolist() == ["train-0"]
    test = pd.read_csv(files[2])
    assert test["sample_id"].tolist() == ["test-0", "test-1"]
    assert test["smiles"].tolist() == ["*CN*", "*CF*"]


def test_graph_and_weighted_inputs_use_their_declared_information() -> None:
    frame = _frame()
    assert external_model_text(frame, "PerioGT", "Egc").tolist() == frame[
        "model_text"
    ].tolist()
    weighted = external_model_text(frame, "wD-MPNN", "EA")
    assert weighted.str.contains("<1-2", regex=False).all()
    with pytest.raises(ValueError, match="supplemental vocabulary"):
        external_model_text(frame, "TransPolymer", "PE-I")


def test_external_prediction_conversion_reorders_by_sample_id(tmp_path: Path) -> None:
    frame = _frame()
    path = tmp_path / "backend.csv"
    pd.DataFrame(
        {
            "sample_id": ["test-1", "test-0", "val-0"],
            "split": ["test", "test", "validation"],
            "prediction": [4.2, 3.1, 2.1],
        }
    ).to_csv(path, index=False)
    records = read_external_predictions(
        frame,
        path,
        baseline="TransPolymer",
        task="Egc",
        protocol="group_ood",
        fold=2,
        seed=11,
        representation_path="/models/transpolymer_best.pt",
    )
    assert [record.sample_id for record in records] == ["test-0", "test-1"]
    assert [record.y_pred for record in records] == [3.1, 4.2]
    assert {record.method for record in records} == {"transpolymer"}
    assert {record.head_seed for record in records} == {11}
    assert {record.representation_path for record in records} == {
        "/models/transpolymer_best.pt"
    }
    assert [record.family_id for record in records] == ["f2", "f3"]


def test_asset_probe_distinguishes_files_from_runtime(tmp_path: Path) -> None:
    root = tmp_path / "external_baselines/transpolymer"
    for relative in (
        "source/PolymerSmilesTokenization.py",
        "checkpoint/config.json",
        "checkpoint/pytorch_model.bin",
        "tokenizer/roberta-base/vocab.json",
        "tokenizer/roberta-base/merges.txt",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    status = {item.name: item for item in detect_external_assets(tmp_path)}
    assert status["TransPolymer"].asset_present
    assert status["TransPolymer"].required_files_present
    assert status["TransPolymer"].execution_supported
    assert status["TransPolymer"].reporting_table == "same_split_external_reference"
    assert not status["PerioGT"].execution_supported
    assert not status["PoCo"].asset_present


def test_official_transpolymer_tokenizer_keeps_reference_token_ids() -> None:
    model_root = load_paths().shared_model_root
    tokenizer = load_transpolymer_tokenizer(model_root, max_length=32)
    assert tokenizer("*CC*", add_special_tokens=True)["input_ids"] == [
        0,
        3226,
        347,
        347,
        3226,
        2,
    ]
    assert len(tokenizer) == 50_265
