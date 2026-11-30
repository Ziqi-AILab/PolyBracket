from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from polyfid.evaluation.embeddings import EmbeddingTable
from polyfid.evaluation.probes import (
    ProbeState,
    load_probe_state,
    save_probe_state,
    train_frozen_probe,
)
from polyfid.evaluation.property_views import (
    predict_equivalent_property_views,
    predict_property_applicability_controls,
    write_applicability_control_predictions,
    write_equivalent_view_predictions,
)


def _state(task_type: str = "regression") -> ProbeState:
    return ProbeState(
        task_type=task_type,  # type: ignore[arg-type]
        input_dim=2,
        hidden_dim=2,
        dropout=0.1,
        target_center=4.0 if task_type == "regression" else 0.0,
        target_scale=2.0 if task_type == "regression" else 1.0,
        input_weight=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        input_bias=np.asarray([0.0, 0.0], dtype=np.float32),
        output_weight=np.asarray([[1.0, -0.5]], dtype=np.float32),
        output_bias=np.asarray([0.2], dtype=np.float32),
    )


def _records() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_id": ["s1", "s2"],
            "group_id": ["g1", "g2"],
            "split": ["test", "test"],
            "label": [5.0, 2.0],
            "family_id": ["f1", "f2"],
            "repeat_eligible": [True, False],
            "scope_class": ["linear_repeat", "outside_repeat_scope"],
        }
    )


def _reference_table() -> EmbeddingTable:
    return EmbeddingTable(
        sample_ids=np.asarray(["s1", "s2"]),
        embeddings=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        method="A_eqs",
        representation_seed=42,
        input_view="valid",
        checkpoint_fraction=0.25,
        checkpoint_tokens=123_456,
    )


def _equivalent_inputs() -> tuple[pd.DataFrame, EmbeddingTable]:
    rows = pd.DataFrame(
        {
            "sample_id": ["s1", "s1", "s1", "s2", "s2"],
            "view_id": ["r1", "r2", "p1", "r3", "p2"],
            "view_family": [
                "randomized_smiles",
                "randomized_smiles",
                "alternative_periodic_cut",
                "randomized_smiles",
                "alternative_periodic_cut",
            ],
            "view_index": [0, 1, 0, 0, 0],
            "analysis_role": ["equivalence_consistency"] * 5,
        }
    )
    table = EmbeddingTable(
        sample_ids=rows["view_id"].to_numpy(),
        embeddings=np.asarray(
            [[1.1, 0.0], [0.9, 0.0], [1.0, 0.2], [0.0, 1.1], [0.1, 1.0]],
            dtype=np.float32,
        ),
        method="A_eqs",
        representation_seed=42,
        input_view="verified_equivalent",
        checkpoint_fraction=0.25,
        checkpoint_tokens=123_456,
    )
    return rows, table


def test_probe_state_reproduces_predictions_and_train_label_scaling(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    train_x = rng.normal(size=(24, 3)).astype(np.float32)
    train_y = 10.0 + 3.0 * train_x[:, 0] - train_x[:, 1]
    validation_x = rng.normal(size=(8, 3)).astype(np.float32)
    validation_y = 100.0 + validation_x[:, 0]
    test_x = rng.normal(size=(7, 3)).astype(np.float32)
    result = train_frozen_probe(
        train_x,
        train_y,
        validation_x,
        validation_y,
        test_x,
        seed=11,
        learning_rate=1e-3,
        hidden_dim=8,
        max_epochs=8,
        patience=3,
        batch_size=8,
        device="cpu",
    )
    assert result.state.target_center == np.mean(train_y)
    assert result.state.target_scale == np.std(train_y)
    assert np.allclose(result.predictions, result.state.predict(test_x), atol=1e-6)

    path = save_probe_state(result.state, tmp_path / "probe.npz")
    restored = load_probe_state(path)
    assert restored.input_dim == 3
    assert restored.hidden_dim == 8
    assert np.allclose(result.predictions, restored.predict(test_x), atol=1e-6)


def test_equivalent_view_outputs_use_one_head_and_include_reference_in_std(
    tmp_path: Path,
) -> None:
    state = _state()
    rows, view_table = _equivalent_inputs()
    result = predict_equivalent_property_views(
        state,
        _records(),
        _reference_table(),
        rows,
        view_table,
        task="EA",
        head_seed=11,
        protocol="family_ood",
        reference_representation_path="reference.npz",
        view_representation_path="views.npz",
    )
    assert set(result.per_view["scope_class"]) == {
        "linear_repeat",
        "outside_repeat_scope",
    }
    assert set(result.per_view["structural_fidelity_eligible"]) == {True, False}
    assert set(result.per_view["checkpoint_fraction"]) == {0.25}
    assert set(result.per_view["checkpoint_tokens"]) == {123_456}
    assert len(result.per_view) == len(rows)
    assert set(result.per_view["input_view"]) == {
        "verified_equivalent:randomized_smiles",
        "verified_equivalent:alternative_periodic_cut",
    }
    s1_random = result.per_record.loc[
        result.per_record["sample_id"].eq("s1")
        & result.per_record["view_family"].eq("randomized_smiles")
    ].iloc[0]
    view_predictions = result.per_view.loc[
        result.per_view["sample_id"].eq("s1")
        & result.per_view["view_family"].eq("randomized_smiles"),
        "y_pred",
    ].to_numpy()
    expected = np.std(
        np.concatenate(([s1_random["reference_y_pred"]], view_predictions)), ddof=0
    )
    assert s1_random["n_equivalent_views"] == 2
    assert s1_random["n_predictions"] == 3
    assert np.isclose(s1_random["property_prediction_std"], expected)
    assert set(result.family_summary["view_family"]) == {
        "randomized_smiles",
        "alternative_periodic_cut",
    }

    paths = write_equivalent_view_predictions(result, tmp_path / "equivalence")
    assert all(path.is_file() for path in paths.values())
    written = pd.read_parquet(paths["per_view"])
    assert written["view_id"].tolist() == result.per_view["view_id"].tolist()


def test_binary_views_are_probabilities_and_controls_stay_separate(
    tmp_path: Path,
) -> None:
    state = _state("binary")
    view_rows, view_table = _equivalent_inputs()
    equivalent = predict_equivalent_property_views(
        state,
        _records(),
        _reference_table(),
        view_rows,
        view_table,
        task="classification",
        head_seed=22,
    )
    assert equivalent.per_view["y_pred"].between(0.0, 1.0).all()
    assert equivalent.per_record["property_prediction_std"].ge(0.0).all()

    controls = pd.DataFrame(
        {
            "sample_id": ["s1", "s1", "s2", "s2"],
            "control_id": ["s1:valid", "s1:h", "s2:valid", "s2:h"],
            "control_family": ["valid", "h_capped", "valid", "h_capped"],
            "analysis_role": ["applicability_only"] * 4,
        }
    )
    control_table = EmbeddingTable(
        sample_ids=controls["control_id"].to_numpy(),
        embeddings=np.asarray(
            [[1.0, 0.0], [0.3, 0.3], [0.0, 1.0], [0.7, 0.1]], dtype=np.float32
        ),
        method="A_eqs",
        representation_seed=42,
        input_view="applicability_control",
    )
    predictions = predict_property_applicability_controls(
        state,
        _records(),
        _reference_table(),
        controls,
        control_table,
        task="classification",
        head_seed=22,
    )
    assert set(predictions["control_family"]) == {"valid", "h_capped"}
    assert predictions["y_pred"].between(0.0, 1.0).all()
    assert "property_prediction_std" not in predictions
    assert set(predictions["analysis_role"]) == {"applicability_only"}
    path = write_applicability_control_predictions(
        predictions, tmp_path / "semantic_controls.parquet"
    )
    assert path.is_file()


def test_view_scope_annotations_replace_empty_dataset_scope_columns() -> None:
    records = _records().drop(columns="repeat_eligible").copy()
    records["structural_fidelity_eligible"] = None
    records["scope_class"] = None
    rows, table = _equivalent_inputs()
    rows["structural_fidelity_eligible"] = True
    rows["scope_class"] = "linear_dual_attachment_repeat"
    result = predict_equivalent_property_views(
        _state(),
        records,
        _reference_table(),
        rows,
        table,
        task="EA",
        head_seed=11,
    )
    assert set(result.per_view["structural_fidelity_eligible"]) == {True}
    assert set(result.per_view["scope_class"]) == {
        "linear_dual_attachment_repeat"
    }


def test_property_view_runner_writes_separate_formal_outputs(tmp_path: Path) -> None:
    project = Path(__file__).resolve().parents[1]
    records = pd.DataFrame(
        {
            "sample_id": ["train", "validation", "s1", "s2"],
            "task": ["EA"] * 4,
            "canonical_text": ["*CC*", "*CO*", "*CN*", "*CF*"],
            "ea_ev": [1.0, 2.0, 5.0, 2.0],
        }
    )
    roles = pd.DataFrame(
        {
            "sample_id": records["sample_id"],
            "task": records["task"],
            "protocol": ["family_ood"] * 4,
            "evaluation_fold": [0] * 4,
            "split": ["train", "validation", "test", "test"],
            "group_id": ["g0", "g1", "g2", "g3"],
        }
    )
    dataset = tmp_path / "records.parquet"
    manifest = tmp_path / "roles.parquet"
    records.to_parquet(dataset, index=False)
    roles.to_parquet(manifest, index=False)
    probe = save_probe_state(_state(), tmp_path / "probe.npz")
    reference = tmp_path / "reference.npz"
    from polyfid.evaluation.embeddings import save_embedding_table

    save_embedding_table(_reference_table(), reference)
    view_rows, view_table = _equivalent_inputs()
    view_rows_path = tmp_path / "views.parquet"
    view_embeddings_path = tmp_path / "views.npz"
    view_rows.to_parquet(view_rows_path, index=False)
    save_embedding_table(view_table, view_embeddings_path)

    controls = pd.DataFrame(
        {
            "sample_id": ["s1", "s2"],
            "control_id": ["s1:h", "s2:h"],
            "control_family": ["h_capped", "h_capped"],
            "analysis_role": ["applicability_only"] * 2,
        }
    )
    control_rows = tmp_path / "controls.parquet"
    control_embeddings = tmp_path / "controls.npz"
    controls.to_parquet(control_rows, index=False)
    save_embedding_table(
        EmbeddingTable(
            sample_ids=controls["control_id"].to_numpy(),
            embeddings=np.asarray([[0.3, 0.3], [0.7, 0.1]], dtype=np.float32),
            method="A_eqs",
            representation_seed=42,
            input_view="applicability_control",
        ),
        control_embeddings,
    )
    output = tmp_path / "output"
    subprocess.run(
        [
            sys.executable,
            str(project / "scripts/evaluate_property_views.py"),
            "--dataset",
            str(dataset),
            "--split-manifest",
            str(manifest),
            "--probe-state",
            str(probe),
            "--reference-embeddings",
            str(reference),
            "--view-rows",
            str(view_rows_path),
            "--view-embeddings",
            str(view_embeddings_path),
            "--task",
            "EA",
            "--head-seed",
            "11",
            "--protocol",
            "family_ood",
            "--label-column",
            "ea_ev",
            "--semantic-control-rows",
            str(control_rows),
            "--semantic-control-embeddings",
            str(control_embeddings),
            "--device",
            "cpu",
            "--output",
            str(output),
        ],
        cwd=project,
        check=True,
    )
    assert len(pd.read_parquet(output / "equivalent_view_predictions.parquet")) == 5
    within = pd.read_parquet(output / "equivalent_view_within_record.parquet")
    assert set(within["view_family"]) == {
        "randomized_smiles",
        "alternative_periodic_cut",
    }
    assert within["property_prediction_std"].ge(0.0).all()
    assert (output / "equivalent_view_family_summary.csv").is_file()
    semantic = pd.read_parquet(
        output / "semantic_control_property_predictions.parquet"
    )
    assert set(semantic["analysis_role"]) == {"applicability_only"}
    run_record = json.loads((output / "run_record.json").read_text(encoding="utf-8"))
    assert run_record["stage"] == "property_view_evaluation"
    assert run_record["method"] == "A_eqs"
    assert run_record["metrics"]["equivalent_view_rows"] == 5.0
