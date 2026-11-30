from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import polyfid.analysis.figures as figure_module
from polyfid.analysis.figures import (
    _has_complete_token_efficiency_grid,
    _learning_curve_scope,
    make_all_figures,
)
from polyfid.analysis.manuscript import latex_escape, render_observed_tables, render_primary_comparison_table


TOKEN_EFFICIENCY_FRACTIONS = (0.01, 0.05, 0.10, 0.25, 0.50, 1.00)
FORMAL_SEEDS = (42, 123, 777, 2025, 2026)


def _write_complete_token_efficiency_inputs(results: Path) -> None:
    for method, offset in (("A0", 0.0), ("B0", 0.3)):
        for seed in FORMAL_SEEDS:
            for checkpoint_index, fraction in enumerate(TOKEN_EFFICIENCY_FRACTIONS):
                metric_root = (
                    results
                    / "token_efficiency"
                    / method
                    / f"seed-{seed}"
                    / f"fraction-{int(fraction * 100):03d}"
                )
                metric_root.mkdir(parents=True, exist_ok=True)
                (metric_root / "metrics.json").write_text(
                    json.dumps(
                        {
                            "method": method,
                            "representation_seed": seed,
                            "checkpoint_fraction": fraction,
                            "checkpoint_tokens": int(fraction * 100_000_000),
                            "token_mean_nll": 2.8 + offset - checkpoint_index * 0.15,
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )


def _write_boundary_inputs(results: Path) -> None:
    local_root = results / "boundary"
    local_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "method": method,
                "representation_seed": seed,
                "stratum": stratum,
                "mean_nll": value,
            }
            for method, offset in (("A0", 0.0), ("A_att", -0.2))
            for seed in FORMAL_SEEDS
            for stratum, value in zip(
                (
                    "distance_0",
                    "distance_1",
                    "distance_2",
                    "distance_3_plus",
                    "interior",
                ),
                (2.8 + offset, 2.6 + offset, 2.4 + offset, 2.2, 2.2),
                strict=True,
            )
        ]
    ).to_csv(local_root / "local_mlm_summary.csv", index=False)


def test_figures_report_missing_inputs_without_placeholders(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / "results").mkdir(parents=True)
    outcomes = make_all_figures(project, project / "results", project / "figures")
    assert all(outcome.status == "unavailable" for outcome in outcomes)
    assert not list((project / "figures").glob("*.png"))
    report = json.loads((project / "figures/availability.json").read_text())
    assert len(report) == 5
    assert all(item["message"] for item in report)


def test_learning_curve_scope_keeps_all_declared_label_fractions() -> None:
    rows = []
    for task, protocol in (("EA", "family_ood"), ("EGC", "group_ood")):
        for fraction in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
            rows.append(
                {
                    "task": task,
                    "protocol": protocol,
                    "split": "test",
                    "input_view": "valid",
                    "label_fraction": fraction,
                    "representation_seed": 42,
                }
            )
    rows.append(
        {
            "task": "EA",
            "protocol": "random",
            "split": "test",
            "input_view": "valid",
            "label_fraction": 1.0,
            "representation_seed": 42,
        }
    )
    selected = _learning_curve_scope(pd.DataFrame(rows))
    assert sorted(selected["label_fraction"].unique()) == [
        0.01,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
    ]
    assert set(selected["protocol"]) == {"family_ood", "group_ood"}


def test_figure3_requires_the_complete_token_efficiency_grid() -> None:
    complete = pd.DataFrame(
        [
            {
                "method": method,
                "representation_seed": seed,
                "checkpoint_fraction": fraction,
            }
            for method in ("A0", "B0")
            for seed in FORMAL_SEEDS
            for fraction in TOKEN_EFFICIENCY_FRACTIONS
        ]
    )
    assert _has_complete_token_efficiency_grid(complete)
    assert not _has_complete_token_efficiency_grid(complete.iloc[:-1])


def test_figure3_plots_interior_only_once(tmp_path: Path, monkeypatch) -> None:
    results = tmp_path / "results/formal"
    _write_complete_token_efficiency_inputs(results)
    _write_boundary_inputs(results)
    captured: dict[str, list[str]] = {}

    def capture_figure(figure, output_root, stem):
        captured["boundary_ticks"] = [
            tick.get_text() for tick in figure.axes[1].get_xticklabels()
        ]
        plt.close(figure)
        return (str(output_root / f"{stem}.pdf"),)

    monkeypatch.setattr(figure_module, "_save", capture_figure)
    outcome = figure_module.figure3_initialization_and_boundary(
        results, tmp_path / "figures"
    )
    assert outcome.status == "generated"
    assert captured["boundary_ticks"] == ["d=0", "d=1", "d=2", "interior"]


def test_figure3_waits_for_all_three_masking_control_seeds(
    tmp_path: Path, monkeypatch
) -> None:
    results = tmp_path / "results/formal"
    _write_complete_token_efficiency_inputs(results)
    _write_boundary_inputs(results)
    summary_path = results / "boundary/local_mlm_summary.csv"
    base = pd.read_csv(summary_path)
    control_rows = pd.DataFrame(
        [
            {
                "method": "matched_random_masking",
                "representation_seed": seed,
                "stratum": stratum,
                "mean_nll": 2.5,
            }
            for seed in (42, 123, 777)
            for stratum in ("distance_0", "distance_1", "distance_2", "interior")
        ]
    )
    legend_snapshots: list[list[str]] = []

    def capture_figure(figure, output_root, stem):
        legend_snapshots.append(
            [text.get_text() for text in figure.axes[1].get_legend().get_texts()]
        )
        plt.close(figure)
        return (str(output_root / f"{stem}.pdf"),)

    monkeypatch.setattr(figure_module, "_save", capture_figure)
    pd.concat(
        [base, control_rows.loc[control_rows["representation_seed"].isin((42, 123))]],
        ignore_index=True,
    ).to_csv(summary_path, index=False)
    partial = figure_module.figure3_initialization_and_boundary(
        results, tmp_path / "figures"
    )

    pd.concat([base, control_rows], ignore_index=True).to_csv(summary_path, index=False)
    complete = figure_module.figure3_initialization_and_boundary(
        results, tmp_path / "figures"
    )

    assert partial.status == complete.status == "generated"
    assert "matched random" not in legend_snapshots[0]
    assert "matched random" in legend_snapshots[1]


def test_figure3_requires_all_five_a_att_seeds(tmp_path: Path) -> None:
    results = tmp_path / "results/formal"
    _write_complete_token_efficiency_inputs(results)
    _write_boundary_inputs(results)
    summary_path = results / "boundary/local_mlm_summary.csv"
    local = pd.read_csv(summary_path)
    local = local.loc[
        ~(local["method"].eq("A_att") & local["representation_seed"].eq(2026))
    ]
    local.to_csv(summary_path, index=False)

    outcome = figure_module.figure3_initialization_and_boundary(
        results, tmp_path / "figures"
    )
    assert outcome.status == "unavailable"


def test_relation_and_observed_statistics_generate_supported_figures(tmp_path: Path) -> None:
    project = tmp_path / "project"
    relation_root = project / "data/relations/train"
    relation_root.mkdir(parents=True)
    pd.DataFrame(
        {
            "split": ["train"] * 8,
            "anchor_psmiles": ["*CCOCC*"] * 8,
            "positive_psmiles": ["*OCCCC*"] * 8,
            "negative_psmiles": ["*CCCOC*"] * 8,
            "positive_relation": ["randomized_traversal", "alternative_periodic_cut"] * 4,
            "morgan_similarity": [0.61, 0.72, 0.65, 0.82] * 2,
            "anchor_token_length": [10, 11, 12, 13] * 2,
            "negative_token_length": [11, 10, 12, 14] * 2,
            "anchor_formula": ["C4H8O"] * 8,
            "negative_formula": ["C4H8O"] * 8,
            "anchor_atom_count": [5] * 8,
            "negative_atom_count": [5] * 8,
            "anchor_periodic_identity_representable": [True] * 8,
            "anchor_nontrivial_periodic_cut_available": [True] * 8,
        }
    ).to_parquet(relation_root / "pi1m_triplets.parquet", index=False)
    pd.DataFrame(
        {
            "split": ["train"] * 5,
            "anchor_id": ["a1", "a1", "a2", "a3", "a4"],
            "relation_class": [
                "equivalence_preserving",
                "topology_changing",
                "polymer_semantics_inapplicable",
                "unknown_or_ineligible",
                "equivalence_preserving",
            ],
            "training_eligible": [True, True, False, False, True],
        }
    ).to_parquet(relation_root / "typed_relation_registry.parquet", index=False)
    config_root = project / "configs/pretraining"
    config_root.mkdir(parents=True)
    (config_root / "arms.yaml").write_text(
        """reference_arm:
  id: C
  initialization: molecular_pretrained
  pi1m_training: none
trained_arms:
  - {id: B0, initialization: random, objective: uniform_mlm}
  - {id: A0, initialization: molecular_pretrained, objective: uniform_mlm}
  - {id: A_att, initialization: molecular_pretrained, objective: boundary_mlm}
  - {id: A_gcl, initialization: molecular_pretrained, objective: boundary_mlm_generic_contrastive}
  - {id: A_eqs, initialization: molecular_pretrained, objective: boundary_mlm_equivalence_topology}
  - {id: B_eqs, initialization: random, objective: boundary_mlm_equivalence_topology}
fairness:
  shared_split: true
  shared_batch_stream: true
""",
        encoding="utf-8",
    )
    outcomes = make_all_figures(project, project / "results", project / "figures")
    generated = {outcome.figure for outcome in outcomes if outcome.status == "generated"}
    assert "figure1_relation_benchmark" in generated
    assert "figure2_controlled_pretraining" in generated
    assert "figure5_downstream_utility" not in generated
    assert (project / "figures/figure1_relation_benchmark.pdf").is_file()
    assert (project / "figures/figure2_controlled_pretraining.png").is_file()


def test_result_figures_require_and_use_all_story_panels(tmp_path: Path, monkeypatch) -> None:
    figure5_text = []
    save = figure_module._save

    def capture(figure, output_root, stem):
        if stem == "figure5_downstream_utility":
            for axis in figure.axes:
                figure5_text.extend([axis.get_title(loc="left"), axis.get_title(), axis.get_xlabel()])
                figure5_text.extend(item.get_text() for item in axis.texts)
                figure5_text.extend(item.get_text() for item in axis.get_yticklabels())
        return save(figure, output_root, stem)

    monkeypatch.setattr(figure_module, "_save", capture)
    project = tmp_path / "project"
    results = project / "results/formal"
    results.mkdir(parents=True)

    _write_complete_token_efficiency_inputs(results)
    _write_boundary_inputs(results)

    fidelity_root = results / "fidelity"
    fidelity_root.mkdir()
    pd.DataFrame(
        [
            {
                "method": method,
                "representation_seed": seed,
                "split": "test",
                "positive_relation": family,
                "anchor_positive_cosine": 0.88 + effect,
                "topology_margin": 0.12 + effect,
                "triplet_correct": True,
                "retrieval_correct_at_1": method == "A_eqs",
                "reciprocal_rank": 1.0 if method == "A_eqs" else 0.5,
            }
            for method, effect in (("A_att", 0.0), ("A_gcl", 0.01), ("A_eqs", 0.03))
            for seed in (42, 123)
            for family in (
                "alternative_periodic_cut",
                "randomized_traversal",
                "reverse_when_non_noop",
            )
        ]
    ).to_parquet(fidelity_root / "triplet_metrics.parquet", index=False)

    statistics = results / "statistics"
    statistics.mkdir()
    comparisons = ["molecular_initialization", "boundary_supervision", "verified_relations"]
    pd.DataFrame(
        {
            "comparison": comparisons,
            "estimate": [-0.2, -0.1, 0.03],
            "ci_lower": [-0.3, -0.2, -0.05],
            "ci_upper": [-0.1, 0.0, 0.11],
        }
    ).to_csv(statistics / "primary_aggregate.csv", index=False)
    effect_rows = [
        {
            "comparison": comparison,
            "task": task,
            "label_fraction": fraction,
            "paired_log_error_ratio": -0.1,
            "representation_seed": 42,
            "head_seed": 11,
            "split": "test",
            "subsample_id": 0,
            "input_view": "valid",
            "protocol": "group_ood",
        }
        for comparison in comparisons
        for task in ("Egc", "Xc")
        for fraction in (0.1, 1.0)
    ]
    pd.DataFrame(effect_rows).to_csv(statistics / "task_effects.csv", index=False)

    metric_rows = [
        {
            "method": method,
            "task": task,
            "value": value + method_index * 0.05,
            "metric": "rmse",
            "n_rows": 20,
            "fold": 0,
            "representation_seed": 0 if method == "C" else 42,
            "head_seed": 11,
            "split": "test",
            "label_fraction": 1.0,
            "subsample_id": 0,
            "input_view": "valid",
            "protocol": "group_ood",
        }
        for method_index, method in enumerate(("C", "B0", "A0", "A_att", "A_gcl", "A_eqs", "B_eqs"))
        for task, value in (("Egc", 1.0), ("Xc", 2.0), ("ESOL", 0.8), ("FreeSolv", 1.1), ("Lipophilicity", 0.6))
    ]
    pd.DataFrame(metric_rows).to_csv(statistics / "task_metrics.csv", index=False)
    scope_root = results / "invariance"
    scope_root.mkdir()
    pd.DataFrame(
        {"sample_id": ["s1", "s2", "s3"], "repeat_eligible": [True, True, False]}
    ).to_parquet(scope_root / "scope.parquet", index=False)

    outcomes = make_all_figures(project, results, project / "figures")
    statuses = {outcome.figure: outcome.status for outcome in outcomes}
    assert statuses["figure3_boundary_locality"] == "generated"
    assert statuses["figure4_fidelity_tradeoff"] == "generated"
    assert statuses["figure5_downstream_utility"] == "generated"
    assert (project / "figures/figure3_boundary_locality.pdf").is_file()
    assert (project / "figures/figure4_fidelity_tradeoff.pdf").is_file()
    assert (project / "figures/figure5_downstream_utility.pdf").is_file()
    assert "f  Scope of the relation-test cohort" in figure5_text
    assert any("Not a downstream-wide eligibility estimate" in text for text in figure5_text)
    assert any("polymer-relation supervision" in text for text in figure5_text)


def test_main_fidelity_loader_excludes_three_seed_mechanism_controls(
    tmp_path: Path,
) -> None:
    results = tmp_path / "results"
    source = results / "fidelity/relations/combined/triplet_metrics.parquet"
    source.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "method": [
                "A_gcl",
                "A_eqs",
                "equivalence_only",
                "topology_negative_only",
            ],
            "representation_seed": [42, 42, 42, 42],
            "split": ["test", "test", "test", "test"],
        }
    ).to_parquet(source, index=False)

    frame, sources = figure_module._fidelity_triplets(results)

    assert set(frame["method"]) == {"A_gcl", "A_eqs"}
    assert sources == [source]


def test_manuscript_table_uses_only_observed_aggregate_rows(tmp_path: Path) -> None:
    statistics = tmp_path / "statistics"
    statistics.mkdir()
    pd.DataFrame(
        {
            "comparison": ["A_eqs_vs_A_gcl"],
            "estimate": [-0.1234],
            "ci_lower": [-0.2],
            "ci_upper": [-0.04],
            "holm_adjusted_p": [0.03],
        }
    ).to_csv(statistics / "primary_aggregate.csv", index=False)
    output = tmp_path / "primary.tex"
    render_primary_comparison_table(statistics, output)
    text = output.read_text()
    assert "-0.123" in text
    assert "A eqs vs A gcl" in text
    assert latex_escape("PE_I & EA") == r"PE\_I \& EA"


def test_manuscript_table_prefers_declared_frozen_probe_statistics(tmp_path: Path) -> None:
    statistics = tmp_path / "results/statistics"
    declared = statistics / "formal_frozen_probes"
    declared.mkdir(parents=True)
    row = {"comparison": "verified_relations", "estimate": -0.25,
           "ci_lower": -0.4, "ci_upper": -0.1, "holm_adjusted_p": 0.01}
    pd.DataFrame([row]).to_csv(declared / "primary_aggregate.csv", index=False)
    pd.DataFrame([{**row, "estimate": 9.0}]).to_csv(statistics / "primary_aggregate.csv", index=False)
    outputs = render_observed_tables(tmp_path)
    assert outputs == [tmp_path / "paper/generated/primary_comparisons.tex"]
    text = outputs[0].read_text()
    assert "-0.250" in text
    assert "9.000" not in text
