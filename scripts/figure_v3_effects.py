#!/usr/bin/env python3
"""Render Figures 2–4 from the completed analyses, without new resampling."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import figure_v3_common as C


FAMILIES = ["overall", "alternative_periodic_cut", "randomized_traversal", "reverse_when_non_noop"]
FAMILY_LABELS = ["Overall", "Periodic cut", "Traversal", "Reversal"]
COMPARISONS = [
    ("molecular_initialization", "A0 / B0", "A0"),
    ("boundary_supervision", "A-att / A0", "A_att"),
    ("verified_relations", "A-eqs / A-gcl", "A_eqs"),
]


def _read(source):
    return pd.read_csv(C.ROOT / "results/statistics" / source, float_precision="round_trip")


def _rows(frame, panel, source, **extra):
    """Attach display provenance while preserving unrounded source columns."""
    return frame.assign(figure_panel=panel, source_table=f"results/statistics/{source}", **extra)


def _forest(ax, frame, labels, *, color, marker="o", scale=1., logarithmic=False,
            aggregate=False, show_labels=True, positions=None):
    transform = (lambda values: 100 * np.expm1(values)) if logarithmic else (lambda values: scale * values)
    estimate, low, high = [transform(frame[column].to_numpy(float))
                           for column in ("estimate", "ci_lower", "ci_upper")]
    yy = np.arange(len(frame), dtype=float)[::-1] if positions is None else np.asarray(positions)
    if aggregate:
        yy[:-1] += .5
        ax.axhline(.75, color=C.STYLE["light"], lw=.7, zorder=0)
    for i, (point, lower, upper, y) in enumerate(zip(estimate, low, high, yy)):
        row_marker = marker if isinstance(marker, str) else marker[i]
        row_color = color if isinstance(color, str) else color[i]
        symbol = "D" if aggregate and i == len(frame) - 1 else row_marker
        ax.errorbar(point, y, xerr=[[point - lower], [upper - point]],
                    fmt=symbol, ms=5 if symbol == "D" and aggregate else 4,
                    capsize=2, elinewidth=1.1, markeredgewidth=.7,
                    color=row_color, zorder=3)
    ax.axvline(0, color=C.STYLE["muted"], lw=.75, ls=(0, (3, 3)), zorder=0)
    ax.set_yticks(yy, labels if show_labels else [""] * len(labels))
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_ylim(-.55, max(yy) + .55)
    ax.spines["left"].set_visible(False)
    return frame.assign(display_estimate=estimate, display_ci_lower=low, display_ci_upper=high)


def figure2():
    geometry_source = "draft_closure/geometry/intervals.csv"
    decomposition_source = "draft_closure/cosine_decomposition_descriptive.csv"
    controls_source = "mechanism_controls/relation_control_comparisons.csv"
    geometry = _read(geometry_source)
    decomposition = _read(decomposition_source)
    controls = _read(controls_source)
    fig = plt.figure(figsize=(6.5, 6.25))
    grid = fig.add_gridspec(2, 3, left=.115, right=.975, bottom=.125, top=.88,
                           wspace=.84, hspace=.9, height_ratios=[1, 1.08])
    axa, axb, axc = [fig.add_subplot(grid[0, i]) for i in range(3)]
    axd, axe = [fig.add_subplot(grid[1, i]) for i in range(2)]
    fig.text(.115, .966, "STRUCTURAL RESPONSE", fontsize=9, fontweight="bold")
    fig.text(.115, .936, "A-eqs versus A-gcl · five representation seeds", fontsize=8.5)
    rows = []

    means = decomposition.groupby("method", sort=False)[
        ["anchor_positive_cosine", "anchor_negative_cosine"]].mean()
    for y, column in zip([1, 0], ["anchor_positive_cosine", "anchor_negative_cosine"]):
        x = [means.loc[method, column] for method in ["A_gcl", "A_eqs"]]
        axa.plot(x, [y, y], color=C.STYLE["light"], lw=2.2, zorder=1)
        for method, value in zip(["A_gcl", "A_eqs"], x):
            axa.plot(value, y, linestyle="none", color=C.COLORS[method],
                     marker=C.MARKERS[method], ms=5, zorder=2)
    axa.set_yticks([1, 0], ["Positive", "Negative"])
    axa.set_ylim(-.6, 1.6)
    axa.set_xlim(.70, .90)
    axa.set_xticks([.70, .80, .90])
    axa.set_xlabel("Mean cosine")
    axa.spines["left"].set_visible(False)
    axa.tick_params(axis="y", length=0)
    C.panel(axa, "a", "Cosine decomposition")
    axa.legend(handles=C.method_handles(["A_gcl", "A_eqs"]), loc="upper left",
               bbox_to_anchor=(-.07, -.32), handlelength=1.5, handletextpad=.4,
               borderaxespad=0, ncol=1, labelspacing=.35)
    rows.append(_rows(decomposition, "a", decomposition_source,
                      display_role="seed means; plotted method means are descriptive"))

    for ax, metric, letter, title, scale in [
            (axb, "topology_margin", "b", "Topology margin", 1.),
            (axc, "triplet_accuracy", "c", "Triplet accuracy", 100.),
            (axd, "recall_at_1", "d", "Retrieval Recall@1", 100.)]:
        frame = geometry.loc[geometry.metric.eq(metric) & geometry.scope.isin(FAMILIES)].set_index("scope").loc[FAMILIES].reset_index()
        displayed = _forest(ax, frame, FAMILY_LABELS, color=C.COLORS["A_eqs"], scale=scale)
        C.panel(ax, letter, title)
        ax.set_xlabel("Difference (pp)" if scale == 100 else "Cosine difference")
        rows.append(_rows(displayed, letter, geometry_source,
                          display_role="paired difference and existing 95% CI"))
    axb.set_xlim(-.055, .16)
    axb.set_xticks([-.05, 0, .05, .10, .15], ["−.05", "0", ".05", ".10", ".15"])
    axc.set_xlim(-12, 44)
    axc.set_xticks([-10, 0, 20, 40])
    axd.set_xlim(-18, 48)
    axd.set_xticks([-10, 0, 20, 40])

    frame = geometry.loc[geometry.metric.eq("triplet_accuracy") & geometry.scope.isin(
        ["endpoint_relocation", "closure_rewiring"])].set_index("scope").loc[
            ["endpoint_relocation", "closure_rewiring"]].reset_index()
    displayed = _forest(axe, frame, ["Endpoint\nrelocation", "Closure\nrewiring"],
                        color=C.COLORS["A_eqs"], scale=100)
    C.panel(axe, "e", "Connection-edit controls")
    axe.set_xlabel("Accuracy difference (pp)")
    axe.set_xlim(-1, 21)
    axe.set_xticks([0, 10, 20])
    rows.append(_rows(displayed, "e", geometry_source,
                      display_role="paired difference and existing 95% CI"))

    group_box = grid[1, 2].get_position(fig)
    fig.text(group_box.x0 - .023, group_box.y1 + .062, "f", fontsize=10, fontweight="bold")
    fig.text(group_box.x0, group_box.y1 + .049, "Cut objective control", fontsize=9)
    fig.text(group_box.x0, group_box.y1 + .025, "Three shared seeds", fontsize=8, color=C.STYLE["muted"])
    mini = grid[1, 2].subgridspec(3, 1, hspace=1.1)
    chosen = controls.loc[controls.candidate.eq("equivalence_only") &
                          controls.relation_family.eq("alternative_periodic_cut")].set_index("metric")
    for i, (metric, title, bounds, ticks, factor) in enumerate([
            ("equivalence_cosine", "Positive cosine", (.84, .93), [.85, .90], 1.),
            ("topology_margin", "Topology margin", (-.06, .16), [-.05, .10], 1.),
            ("triplet_accuracy", "Triplet accuracy (%)", (30, 95), [40, 60, 80], 100.)]):
        ax = fig.add_subplot(mini[i])
        row = chosen.loc[metric]
        values = factor * np.array([row.full_objective_mean, row.candidate_mean])
        ax.plot(values, [0, 0], color=C.STYLE["light"], lw=2)
        ax.plot(values[0], 0, marker="o", ms=5, color=C.COLORS["A_eqs"])
        ax.plot(values[1], 0, marker="s", ms=5, markerfacecolor="white",
                markeredgecolor=C.STYLE["muted"], color=C.STYLE["muted"])
        ax.set_yticks([])
        ax.set_ylim(-.8, .8)
        ax.set_xlim(bounds)
        ax.set_xticks(ticks)
        ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=8, loc="left", pad=3)
        if metric == "topology_margin":
            ax.axvline(0, color=C.STYLE["muted"], lw=.65, ls=(0, (3, 3)))
        rows.append(_rows(chosen.loc[[metric]].reset_index(), f"f.{i+1}", controls_source,
                          display_role="descriptive three-seed means", display_scale=factor))
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="none", color=C.COLORS["A_eqs"], label="Full A-eqs", ms=4),
        Line2D([], [], marker="s", ls="none", color=C.STYLE["muted"], mfc="white", label="Eq-only", ms=4)
    ], loc="lower right", bbox_to_anchor=(.987, .016), fontsize=8,
        handlelength=.8, handletextpad=.35, labelspacing=.35)
    fig.text(.115, .026, "b–e: A-eqs − A-gcl · 95% CI\npp = percentage points", fontsize=8,
             color=C.STYLE["muted"], linespacing=1.3)
    data = pd.concat(rows, ignore_index=True)
    C.export_plot_data("figure2_structural_response", data,
                       [f"results/statistics/{source}" for source in [geometry_source, decomposition_source, controls_source]],
                       "Original 14 displayed intervals, 10 seed-level cosine summaries, and 3 component metrics. Panel f has independent axes; no new intervals.")
    C.save_figure(fig, "figure2_structural_response")


def figure3():
    source = "draft_closure/property_bridge/intervals.csv"
    frame = _read(source)
    order = C.SEVEN + ["aggregate"]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.8))
    fig.subplots_adjust(left=.13, right=.97, bottom=.18, top=.78, wspace=.28)
    fig.text(.13, .956, "STABILITY AND TRUE ERROR ON THE SAME RECORDS", fontsize=9, fontweight="bold")
    fig.text(.13, .911, "A-eqs / A-gcl · seven task cohorts · five representation seeds", fontsize=8.5)
    rows = []
    for index, (ax, metric, title) in enumerate(zip(axes,
            ["periodic_cut_prediction_sd", "traversal_prediction_sd", "reference_rmse"],
            ["Periodic-cut SD", "Traversal SD", "Reference RMSE"])):
        selected = frame.loc[frame.metric.eq(metric)].set_index("task").loc[order].reset_index()
        displayed = _forest(ax, selected, ["Task-equal" if task == "aggregate" else task for task in order],
                            color=C.STYLE["responses"][metric], logarithmic=True,
                            aggregate=True, show_labels=index == 0)
        C.panel(ax, "abc"[index], title)
        ax.set_xlabel("Relative change (%)")
        if index < 2:
            ax.set_xlim(-45, 45)
            ax.set_xticks([-40, -20, 0, 20, 40])
        else:
            ax.set_xlim(-12, 8)
            ax.set_xticks([-10, -5, 0, 5])
        rows.append(_rows(displayed, "abc"[index], source,
                          display_role="100 × expm1(log ratio), including saved 95% bounds"))
    fig.text(.13, .043, "Negative = lower SD or error · diamonds = task-equal aggregates · 95% CI", fontsize=8,
             color=C.STYLE["muted"])
    C.export_plot_data("figure3_same_record_bridge", pd.concat(rows, ignore_index=True),
                       [f"results/statistics/{source}"],
                       "All 24 existing intervals. The first two panels share ±45%; RMSE has a separately labeled −12% to +8% axis. Cohorts: 4,765 task-records / 2,801 groups.")
    C.save_figure(fig, "figure3_same_record_bridge")


def figure4():
    task_source = "completed_experiments/task_bootstrap.csv"
    aggregate_source = "completed_experiments/secondary_aggregate.csv"
    tasks = _read(task_source)
    aggregates = _read(aggregate_source)
    fig = plt.figure(figsize=(6.5, 6.55))
    grid = fig.add_gridspec(2, 3, left=.11, right=.975, bottom=.17, top=.87,
                           wspace=.36, hspace=.77, height_ratios=[1.9, 1])
    top_axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    low_axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
    fig.text(.11, .969, "PROPERTY-PREDICTION EFFECTS", fontsize=9, fontweight="bold")
    fig.text(.11, .937, "Frozen representations · twelve tasks · five representation seeds", fontsize=8.5)
    rows = []
    for index, (ax, (comparison, label, method)) in enumerate(zip(top_axes, COMPARISONS)):
        selected = tasks.loc[tasks.analysis_family.eq("frozen_task_intervals") &
                             tasks.comparison.eq(comparison)].set_index("task").loc[C.TASKS].reset_index()
        displayed = _forest(ax, selected, C.TASKS, color=C.COLORS[method],
                            marker=C.MARKERS[method], logarithmic=True, show_labels=index == 0)
        C.panel(ax, "abc"[index], label)
        ax.set_xlim(-30, 20)
        ax.set_xticks([-20, 0, 20])
        ax.set_xlabel("Error change (%)")
        rows.append(_rows(displayed, "abc"[index], task_source))
    # All lower panels are secondary adaptation analyses, not frozen main tests.
    low_y = grid[1, 0].get_position(fig).y1
    fig.text(.11, low_y + .082, "Secondary adaptation · same original evaluation scopes", fontsize=8.5)
    adaptation_order = ["EA", "IP", "EGC", "XC", "aggregate"]
    for index, (ax, comparison, label, method) in enumerate([
            (low_axes[0], "molecular_initialization", "LoRA: A0 / B0", "A0"),
            (low_axes[1], "verified_relations", "LoRA: A-eqs / A-gcl", "A_eqs")]):
        selected_tasks = tasks.loc[tasks.analysis_family.eq("lora") & tasks.comparison.eq(comparison)].copy()
        selected_aggregate = aggregates.loc[aggregates.analysis_family.eq("lora") &
                                            aggregates.comparison.eq(comparison)].copy()
        selected_tasks["source_table"] = f"results/statistics/{task_source}"
        selected_aggregate["source_table"] = f"results/statistics/{aggregate_source}"
        selected = pd.concat([selected_tasks, selected_aggregate]).set_index("task").loc[adaptation_order].reset_index()
        displayed = _forest(ax, selected, ["Task-equal" if task == "aggregate" else task for task in adaptation_order],
                            color=C.COLORS[method], marker=C.MARKERS[method], logarithmic=True,
                            aggregate=True, show_labels=index == 0)
        C.panel(ax, "de"[index], label)
        ax.set_xlim(-25, 15)
        ax.set_xticks([-20, 0, 10])
        ax.set_xlabel("Error change (%)")
        rows.append(displayed.assign(figure_panel="de"[index]))
    selected = tasks.loc[tasks.analysis_family.eq("adaptation_sensitivity")].copy().sort_values(["candidate", "task"])
    ax = low_axes[2]
    # Method labels are drawn inside the panel to avoid colliding with panel e.
    labels = [f"{row.candidate.removesuffix('_full').replace('_', '-')} · {row.task}"
              for row in selected.itertuples()]
    row_methods = [value.removesuffix("_full") for value in selected.candidate]
    displayed = _forest(ax, selected, [""] * len(selected),
                        color=[C.COLORS[value] for value in row_methods],
                        marker=[C.MARKERS[value] for value in row_methods],
                        logarithmic=True, positions=[4.4, 3.1, 1.5, .2])
    ax.set_ylim(-.4, 5.2)
    for label, y in zip(labels, [4.4, 3.1, 1.5, .2]):
        ax.text(.02, y + .30, label, transform=ax.get_yaxis_transform(), fontsize=8,
                ha="left", va="bottom", bbox={"facecolor": "white", "edgecolor": "none", "pad": .1})
    C.panel(ax, "f", "Full FT / LoRA")
    ax.set_xlim(-15, 30)
    ax.set_xticks([-10, 0, 10, 20, 30])
    ax.set_xlabel("Error change (%)")
    rows.append(_rows(displayed, "f", task_source))
    fig.text(.11, .063,
             "Negative = lower error · 95% CI · adaptation initialization was not seed-matched\n"
             "EA/IP: family OOD; remaining tasks: declared task-specific protocols",
             fontsize=8, color=C.STYLE["muted"], linespacing=1.35)
    C.export_plot_data("figure4_predictive_utility", pd.concat(rows, ignore_index=True),
                       [f"results/statistics/{task_source}", f"results/statistics/{aggregate_source}"],
                       "Same plotted scopes as v0.3: 36 frozen task intervals, 8 LoRA task plus 2 LoRA aggregate intervals, and 4 full-versus-LoRA task intervals. No added tests.")
    C.save_figure(fig, "figure4_predictive_utility")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--project-root", type=Path)
    args = parser.parse_args()
    C.configure(args.output_dir, args.project_root)
    figure2()
    figure3()
    figure4()
    print(f"Rendered Figures 2–4 to {C.OUT}; original intervals and scientific sources unchanged.")


if __name__ == "__main__":
    main()
