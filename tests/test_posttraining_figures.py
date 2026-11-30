from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

import polyfid.analysis.posttraining_figures as output_module

from polyfid.analysis.posttraining_figures import (
    common_split_table,
    pool_fold_metrics,
    render_posttraining_outputs,
    summarize_replicates,
)


def _row(**changes) -> dict:
    return {
        "source_group": "adaptation", "method": "A0_lora", "representation_seed": 42,
        "head_seed": 11, "task": "EGC", "protocol": "group_ood", "split": "test",
        "label_fraction": 1.0, "subsample_id": 0, "input_view": "valid",
        "metric": "rmse", "fold": "0", "value": 1.0, "n_rows": 10,
        "n_groups": 5, **changes,
    }


def test_fold_pooling_reconstructs_errors_instead_of_averaging_rmse() -> None:
    frame = pd.DataFrame([
        _row(value=1.0, n_rows=1),
        _row(fold="1", value=3.0, n_rows=3),
        _row(task="EA", metric="mae", value=1.0, n_rows=1),
        _row(task="EA", metric="mae", fold="1", value=3.0, n_rows=3),
    ])
    pooled = pool_fold_metrics(frame).set_index("task")
    assert pooled.loc["EGC", "value"] == pytest.approx(np.sqrt(7.0))
    assert pooled.loc["EA", "value"] == pytest.approx(2.5)
    assert (pooled["n_rows"] == 4).all()
    assert (pooled["folds"] == "0;1").all()


def test_representations_are_equal_weight_with_heads_nested() -> None:
    frame = pd.DataFrame([
        _row(representation_seed=42, head_seed=11, value=1.0),
        _row(representation_seed=42, head_seed=22, value=3.0),
        _row(representation_seed=123, head_seed=11, value=10.0),
    ])
    row = summarize_replicates(pool_fold_metrics(frame)).iloc[0]
    assert row["mean"] == pytest.approx(6.0)
    assert row["sd"] == pytest.approx(np.std([2.0, 10.0], ddof=1))
    assert row["n_outer_repeats"] == 2
    assert row["n_seed_fit_cells"] == 3
    assert "heads nested" in row["sd_basis"]


def test_deterministic_baseline_seed_labels_are_not_independent_repeats() -> None:
    frame = pd.DataFrame([
        _row(source_group="classical", method="baseline_ecfp_ridge", representation_seed=0, head_seed=seed)
        for seed in (11, 22, 33)
    ])
    row = summarize_replicates(pool_fold_metrics(frame)).iloc[0]
    assert row["n_representation_seeds"] == 0
    assert row["n_recorded_head_seeds_max"] == 3
    assert row["n_outer_repeats"] == row["n_seed_fit_cells"] == 1
    assert np.isnan(row["sd"])


def test_fixed_representation_reports_training_seed_variation() -> None:
    frame = pd.DataFrame([
        _row(source_group="chemprop", method="baseline_chemprop_dpnn", representation_seed=0,
             head_seed=seed, value=value)
        for seed, value in ((11, 1.0), (22, 2.0), (33, 3.0))
    ])
    row = summarize_replicates(pool_fold_metrics(frame)).iloc[0]
    assert row["n_representation_seeds"] == 0
    assert row["n_outer_repeats"] == 3
    assert row["mean"] == 2.0
    assert row["sd"] == 1.0
    assert "fixed representation" in row["sd_basis"]


def test_common_table_keeps_conditions_and_excludes_external_or_other_folds() -> None:
    frame = pd.DataFrame([
        _row(source_group="frozen_probe", method="A0"),
        _row(source_group="chemprop", method="baseline_chemprop_dpnn", representation_seed=0),
        _row(source_group="classical", method="baseline_ecfp_ridge", representation_seed=0, fold="1"),
        _row(source_group="grin", method="grin", representation_seed=0),
        _row(source_group="chemprop", method="baseline_chemprop_dpnn", representation_seed=0,
             label_fraction=0.1),
        _row(source_group="chemprop", method="baseline_chemprop_dpnn", representation_seed=0,
             input_view="structure_plus_metadata_secondary"),
    ])
    summary = summarize_replicates(pool_fold_metrics(frame))
    common = common_split_table(summary)
    assert set(common["method"]) == {"A0", "baseline_chemprop_dpnn"}
    assert set(common["label_fraction"]) == {1.0}
    assert set(common["input_view"]) == {"valid"}
    assert len(summary) == 6


def _write_metrics(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_render_uses_compact_tables_and_keeps_learning_curve_rows(tmp_path: Path) -> None:
    project = tmp_path / "project"
    analysis = project / "results/statistics/posttraining"
    _write_metrics(project / "results/statistics/formal_frozen_probes/task_metrics.csv", [
        _row(source_group="frozen_probe", method="A0", label_fraction=fraction, subsample_id=subsample)
        for fraction, subsample in ((0.1, 0), (0.1, 1), (1.0, 0))
    ])
    _write_metrics(analysis / "metrics/chemprop/task_metrics.csv", [
        _row(method="baseline_chemprop_dpnn", representation_seed=0, input_view="structure_only",
             label_fraction=fraction, subsample_id=subsample)
        for fraction, subsample in ((0.1, 0), (0.1, 1), (1.0, 0))
    ])
    _write_metrics(analysis / "metrics/adaptation/task_metrics.csv", [_row()])
    _write_metrics(analysis / "metrics/grin/task_metrics.csv", [
        _row(method="grin", representation_seed=0, task="eea")
    ])
    pd.DataFrame([{
        "comparison": "initialization_lora", "candidate": "A0_lora", "baseline": "B0_lora",
        "task": "aggregate", "protocol": "task_specific_ood", "n_tasks": 4,
        "estimate": -0.1, "ci_lower": -0.2, "ci_upper": 0.04,
    }]).to_csv(analysis / "secondary_aggregate.csv", index=False)
    pd.DataFrame([{
        "comparison": "initialization_lora", "candidate": "A0_lora", "baseline": "B0_lora",
        "task": "EGC", "protocol": "group_ood", "estimate": -0.05,
        "ci_lower": -0.1, "ci_upper": 0.04,
    }]).to_csv(analysis / "task_bootstrap.csv", index=False)
    outputs = render_posttraining_outputs(project, analysis)
    assert outputs and all(path.is_file() for path in outputs)
    common = pd.read_csv(analysis / "tables/common_split_baselines.csv")
    assert len(common) == 6
    assert set(common["label_fraction"]) == {0.1, 1.0}
    assert set(common["subsample_id"]) == {0, 1}
    external = pd.read_csv(analysis / "tables/external_reference.csv")
    assert set(external["method"]) == {"grin"}
    assert set(external["task"]) == {"EEA"}
    assert (analysis / "figures/adaptation_aggregate_effects.pdf").is_file()
    assert (analysis / "figures/adaptation_task_effects.pdf").is_file()
    assert (analysis / "tables/common_split_baselines.tex").is_file()
    assert not (project / "figures/figure5_downstream_utility.pdf").exists()


def test_empty_inputs_do_not_generate_placeholder_figures(tmp_path: Path) -> None:
    assert render_posttraining_outputs(tmp_path, tmp_path / "analysis") == []


def test_aggregate_plot_labels_different_task_unions(tmp_path: Path, monkeypatch) -> None:
    captured = []

    def capture(figure, root, stem):
        captured.extend(tick.get_text() for tick in figure.axes[0].get_yticklabels())
        plt.close(figure)
        return [root / f"{stem}.pdf"]

    monkeypatch.setattr(output_module, "_save", capture)
    rows = pd.DataFrame([
        {"task": "aggregate", "protocol": "task_specific_ood", "analysis_family": family,
         "candidate": candidate, "baseline": baseline, "n_tasks": count,
         "estimate": -0.1, "ci_lower": -0.2, "ci_upper": 0.04}
        for family, candidate, baseline, count in (
            ("lora", "A0_lora", "B0_lora", 4),
            ("full", "A_eqs_full", "A0_full", 2),
        )
    ])
    paths = output_module._effect_plot(rows, tmp_path, "aggregate", "OOD unions")
    assert len(paths) == 1
    assert any("4-task OOD union" in label for label in captured)
    assert any("2-task OOD union" in label for label in captured)
