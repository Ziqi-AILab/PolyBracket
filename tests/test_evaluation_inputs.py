from __future__ import annotations

import pandas as pd
import pytest

from polyfid.workflows.evaluation_inputs import _input_rows, _unique_encoder_rows


def test_embedding_universe_reuses_identical_sample_text() -> None:
    frame = pd.DataFrame(
        {
            "sample_id": ["p1", "p1", "p2"],
            "canonical_text": ["*CC*", "*CC*", "CCO"],
            "source_dataset": ["first", "second", "third"],
        }
    )
    result = _unique_encoder_rows(frame)
    assert result["sample_id"].tolist() == ["p1", "p2"]


def test_embedding_universe_rejects_ambiguous_sample_text() -> None:
    frame = pd.DataFrame(
        {
            "sample_id": ["p1", "p1"],
            "canonical_text": ["*CC*", "*CO*"],
        }
    )
    with pytest.raises(ValueError, match="different model inputs"):
        _unique_encoder_rows(frame)


def test_evaluation_inputs_do_not_carry_memory_project_fields(tmp_path) -> None:
    path = tmp_path / "records.parquet"
    pd.DataFrame(
        {
            "sample_id": ["p1"],
            "canonical_text": ["*CC*"],
            "task": ["egc"],
            "polymer_memory_eligible": [True],
            "source_memory_eligible": [True],
            "target_memory_eligible": [False],
        }
    ).to_parquet(path, index=False)

    result = _input_rows(
        path,
        source_dataset="example",
        text_candidates=("canonical_text",),
    )

    assert result.columns.tolist() == [
        "sample_id",
        "canonical_text",
        "task",
        "source_dataset",
    ]
