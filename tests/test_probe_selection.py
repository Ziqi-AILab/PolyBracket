from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from polyfid.evaluation.probe_selection import (
    select_property_head_learning_rate,
    write_property_head_selection,
)


def _losses() -> pd.DataFrame:
    rows = []
    for learning_rate, validation_loss in (
        (1e-4, 0.8),
        (3e-4, 0.5),
        (1e-3, 0.7),
    ):
        rows.extend(
            [
                {
                    "learning_rate": learning_rate,
                    "validation_loss": validation_loss,
                    "split": "validation",
                    "development_seed": 13,
                },
                {
                    "learning_rate": learning_rate,
                    "validation_loss": validation_loss + 0.1,
                    "split": "validation",
                    "development_seed": 37,
                },
                {
                    "learning_rate": learning_rate,
                    "validation_loss": 0.0 if learning_rate == 1e-3 else 9.0,
                    "split": "test",
                    "development_seed": 13,
                },
            ]
        )
    return pd.DataFrame(rows)


def test_property_head_lr_selection_uses_validation_only(tmp_path: Path) -> None:
    payload = select_property_head_learning_rate(_losses())
    assert payload["selection_split"] == "validation"
    assert payload["selected_recipe"] == {"property_head_learning_rate": 3e-4}
    output = tmp_path / "selected_property_head.yaml"
    write_property_head_selection(_losses(), output)
    assert yaml.safe_load(output.read_text(encoding="utf-8"))["selected_recipe"] == {
        "property_head_learning_rate": 3e-4
    }


def test_property_head_lr_selection_requires_each_declared_candidate() -> None:
    with pytest.raises(ValueError, match="candidate 0.001"):
        select_property_head_learning_rate(
            _losses().loc[~_losses()["learning_rate"].eq(1e-3)]
        )
