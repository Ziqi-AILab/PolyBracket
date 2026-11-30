#!/usr/bin/env python3
"""Render initialization, cost, learning-curve and retention figures from saved results.

Run with the project Python environment. The Fig. 5 vector compositor additionally
calls ``python`` on PATH with PyMuPDF (``fitz``); in the author workspace this is the
base interpreter. RDKit geometry is read from the existing chemistry SVG, not
redrawn or rasterized here.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

import figure_v3_common as C


def _forest(ax, data, labels, field, color, marker="o", sizes=None):
    y = np.arange(len(data))[::-1]
    estimate = data[field].to_numpy(float)
    low = data[field + "_ci_lower"].to_numpy(float)
    high = data[field + "_ci_upper"].to_numpy(float)
    ax.axvline(0, color=C.STYLE["muted"], lw=.7, ls="--", zorder=0)
    ax.errorbar(estimate, y, xerr=[estimate-low, high-estimate], fmt=marker,
                color=color, markersize=4, capsize=2, elinewidth=1.1)
    ax.set_yticks(y, labels)
    ax.set_ylim(-.55, len(data)-.45)
    ax.xaxis.set_major_locator(MaxNLocator(4))


def _insert_chemistry(stem):
    """Insert native RDKit vector geometry into the figure's reserved top strip."""
    ns = "http://www.w3.org/2000/svg"
    path = C.OUT / f"{stem}.svg"
    tree = ET.parse(path)
    root = tree.getroot()
    chemical = ET.parse(C.OUT / "chemistry/boundary_neighborhood.svg").getroot()
    bounds = chemical.get("viewBox")
    if bounds:
        _, _, width, height = map(float, bounds.split())
    else:
        width = float(chemical.get("width").replace("px", ""))
        height = float(chemical.get("height").replace("px", ""))
    scale = min(432 / width, 74 / height)
    group = ET.SubElement(root, f"{{{ns}}}g", {"transform": f"translate({(468-width*scale)/2:g},6) scale({scale:g})"})
    for node in chemical:
        group.append(node)
    tree.write(path, encoding="unicode", xml_declaration=True)
    converter = "import fitz,sys; p=fitz.open(sys.argv[1]); c=fitz.open('pdf',p.convert_to_pdf()); d=fitz.open(sys.argv[2]); d[0].show_pdf_page(fitz.Rect(*map(float,sys.argv[5:9])),c,0); d.saveIncr(); d[0].get_pixmap(dpi=int(sys.argv[4]),alpha=False).save(sys.argv[3])"
    left = (468-width*scale)/2
    subprocess.run(["python", "-c", converter, str(C.OUT/"chemistry/boundary_neighborhood.svg"),
                    str(C.OUT/f"{stem}.pdf"), str(C.OUT/f"{stem}.png"), str(C.STYLE["png_dpi"]),
                    str(left), "6", str(left+width*scale), str(6+height*scale)], check=True)


def figure5():
    sources = ["token_efficiency/formal/fraction_effects.csv",
               "mechanism_controls/boundary_main_comparison.csv",
               "mechanism_controls/boundary_control_comparisons.csv"]
    d, b, control = [C.read_stat(p) for p in sources]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 6.8))
    fig.subplots_adjust(left=.11, right=.97, bottom=.16, top=.73, hspace=.69, wspace=.64)
    ax = axes[0, 0]
    plotted = []
    for method, role in [("A0", "candidate"), ("B0", "baseline")]:
        x = d[f"{role}_checkpoint_tokens_mean"] / 1e6
        value = d[f"{role}_token_mean_nll"]
        ax.plot(x, value, **C.method_style(method))
        plotted.append(pd.DataFrame({"panel": "a", "method": method,
            "checkpoint_percent": d.checkpoint_percent, "x": x, "y": value,
            "x_quantity": "observed_anchor_tokens_millions", "y_quantity": "token_mean_nll"}))
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax.set_xlabel("Observed anchor tokens (millions)")
    ax.set_ylabel("Token NLL")
    ax.legend(loc="upper right", handlelength=1.5)
    C.panel(ax, "a", "Initialization: learning progress")
    _forest(axes[0, 1], d, [f"{v:g}%" for v in d.checkpoint_percent], "relative_percent", C.COLORS["A0"])
    axes[0, 1].set_xlabel("A0 / B0: NLL change (%)")
    C.panel(axes[0, 1], "b", "Initialization: paired intervals")
    labels = {"distance_0": "d = 0", "distance_1": "d = 1", "distance_2": "d = 2", "interior": "Interior"}
    b = b.set_index("stratum").loc[list(labels)].reset_index()
    _forest(axes[1, 0], b, [labels[x] for x in b.stratum], "relative_nll_percent", C.COLORS["A_att"], "v")
    axes[1, 0].set_xlabel("A-att / A0: NLL change (%)")
    C.panel(axes[1, 0], "c", "Boundary supervision (5 seeds)")
    ax = axes[1, 1]
    ax.axvline(0, color=C.STYLE["muted"], lw=.7, ls="--", zorder=0)
    for index, (candidate, marker) in enumerate([("matched_random_masking", "o"), ("permuted_boundary_masking", "s")]):
        q = control[control.candidate.eq(candidate)].set_index("stratum").loc[list(labels)].reset_index()
        yy = np.arange(4)[::-1] + (.13 if index == 0 else -.13)
        value = q.relative_nll_percent.to_numpy()
        ax.errorbar(value, yy, xerr=[value-q.relative_nll_percent_ci_lower, q.relative_nll_percent_ci_upper-value],
                    fmt=marker, color=C.STYLE["muted"], markerfacecolor="white" if index else C.STYLE["muted"],
                    markersize=4, capsize=2, lw=1,
                    label="Matched random" if index == 0 else "Permuted boundary")
    ax.set_yticks(np.arange(4)[::-1], list(labels.values()))
    ax.set_ylim(-.55, 3.55)
    ax.set_xlabel("Control / A0: NLL change (%)")
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(.77, .025),
               ncol=1, handletextpad=.5)
    C.panel(ax, "d", "Masking controls (3 seeds)")
    fig.text(.11, .795, "d: minimum bond distance from either attachment atom; * is not a prediction target.",
             fontsize=8, color=C.STYLE["muted"])
    stem = "figure5_initialization_boundary"
    C.save_figure(fig, stem)
    _insert_chemistry(stem)
    for panel, frame, field in [("b", d, "relative_percent"), ("c", b, "relative_nll_percent"), ("d", control, "relative_nll_percent")]:
        q = frame.copy()
        q["panel"] = panel
        q["plotted_estimate"] = q[field]
        q["plotted_lower"] = q[field+"_ci_lower"]
        q["plotted_upper"] = q[field+"_ci_upper"]
        plotted.append(q)
    C.export_plot_data(stem, pd.concat(plotted, ignore_index=True),
        ["results/statistics/"+p for p in sources]+["paper/figures_v3/chemistry/boundary_neighborhood.svg"],
        "Existing five-seed primary and three-seed control intervals. Panel d is regrouped by stratum; estimates are unchanged. Native RDKit SVG is composed into the top strip.")


def _cost_core_labels(ax, frame):
    """Separate labels vertically, never displace the measured data coordinates."""
    q = frame[frame.method.isin(C.ARMS)].sort_values("rmse")
    low, high = ax.get_ylim()
    positions = ((q.rmse-low)/(high-low)).to_numpy()
    spacing = .076
    for i in range(1, len(positions)):
        positions[i] = max(positions[i], positions[i-1]+spacing)
    if positions[-1] > .94:
        positions -= positions[-1]-.94
    if positions[0] < .06:
        positions += .06-positions[0]
    for r, yy in zip(q.itertuples(), positions):
        ax.annotate(C.LABELS[r.method],
            xy=(r.amortized_latency_median_ms_per_record, r.rmse), xycoords="data",
            xytext=(.70, yy), textcoords="axes fraction", ha="left", va="center", fontsize=8,
            color=C.COLORS[r.method],
            arrowprops={"arrowstyle": "-", "color": C.COLORS[r.method], "lw": .5,
                        "shrinkA": 1, "shrinkB": 2})


def figure6(batch=1):
    source = "cost_analysis/profiling_cost_performance.csv"
    d = C.read_stat(source)
    all_cost = d[d["mode"].eq("gpu") & d.regime.eq("prepared_input_end_to_end")].copy()
    f = all_cost[all_cost.batch_size.eq(batch)].copy()
    methods = C.ARMS + ["chemprop", "transpolymer", "periogt", "grin"]
    fig = plt.figure(figsize=(6.5, 7.2))
    grid = fig.add_gridspec(3, 3, left=.10, right=.98, bottom=.065, top=.94, hspace=.64, wspace=.57)
    x_min = f.amortized_latency_median_ms_per_record.min() / 1.25
    x_max = f.amortized_latency_median_ms_per_record.max() * 1.25
    for i, task in enumerate(C.SEVEN):
        ax = fig.add_subplot(grid[i//3, i%3])
        q = f[f.task.eq(task)]
        both = all_cost[all_cost.task.eq(task)].rmse
        gap = both.max()-both.min()
        ax.set_ylim(both.min()-.12*gap, both.max()+.12*gap)
        ax.set_xlim(x_min, x_max)
        for method in methods:
            r = q[q.method.eq(method)].iloc[0]
            ax.scatter(r.amortized_latency_median_ms_per_record, r.rmse,
                       s=24 if method in C.ARMS else 34, marker=C.MARKERS[method],
                       facecolors="none" if (method in C.ARMS and method != "A_eqs") or C.STYLE["methods"][method]["fill"] == "none" else C.COLORS[method],
                       edgecolors=C.COLORS[method], linewidths=.9, zorder=3)
        ax.set_xscale("log")
        ticks = [1, 3, 10, 30] if batch == 1 else [.2, .5, 1, 3]
        ax.xaxis.set_major_locator(FixedLocator([v for v in ticks if x_min < v < x_max]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel("Median ms / record")
        unit = "eV" if task in ["EEA", "EGB", "EGC", "EI"] else "pp" if task == "XC" else "unitless"
        ax.set_ylabel(f"RMSE ({unit})")
        C.panel(ax, "abcdefg"[i], task)
        _cost_core_labels(ax, q)
    legend = fig.add_subplot(grid[2, 1:])
    legend.axis("off")
    handles = [Line2D([], [], color=C.COLORS[m], marker=C.MARKERS[m], linestyle="", markersize=5,
                      markerfacecolor="none" if (m in C.ARMS and m != "A_eqs") or C.STYLE["methods"][m]["fill"] == "none" else C.COLORS[m],
                      label=C.LABELS[m]) for m in methods]
    legend.legend(handles=handles, loc="upper left", ncol=2, columnspacing=1.8, handletextpad=.6)
    legend.text(0, -.03, f"Batch {batch} · 7 tasks × 11 methods\nPrepared-input online workflows\nOriginal precision and input length", transform=legend.transAxes,
                fontsize=8, va="bottom", color=C.STYLE["muted"], linespacing=1.45)
    stem = "figure6_cost_error" if batch == 1 else "supp_cost_error_batch32"
    C.save_figure(fig, stem)
    f["plotted_x"] = f.amortized_latency_median_ms_per_record
    f["plotted_y"] = f.rmse
    f["x_scale"] = "log"
    C.export_plot_data(stem, f, ["results/statistics/"+source],
        "All 77 exact model-task coordinates; no jitter. X limits shared within each batch figure; task-specific Y limits use both batch sizes. Core-arm labels have leader lines; label placement does not alter data. Original dtype, input length and forward retained.")


def _main_scope(frame):
    protocols = frame.task.map({"EA": "family_ood", "IP": "family_ood", "PE-I": "official_group_disjoint"}).fillna("group_ood")
    return frame[frame.protocol.eq(protocols) & frame.input_view.eq("valid")]


def _low_data(d):
    f = _main_scope(d[d.method.isin(C.ARMS)])
    curves = f[f.task.isin(["EA", "IP", "EGC", "XC"])].groupby(["task", "method", "label_fraction"], as_index=False)["mean"].mean()
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.7))
    fig.subplots_adjust(left=.11, right=.98, top=.93, bottom=.17, hspace=.52, wspace=.40)
    for ax, task, letter in zip(axes.flat, ["EA", "IP", "EGC", "XC"], "abcd"):
        for method in C.ARMS:
            q = curves[curves.task.eq(task) & curves.method.eq(method)].sort_values("label_fraction")
            ax.plot(q.label_fraction*100, q["mean"], **C.method_style(method))
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 50, 100], ["1", "5", "10", "25", "50", "100"])
        ax.set_xlabel("Labeled training groups (%)")
        ax.set_ylabel("MAE (eV)" if task in ["EA", "IP"] else "RMSE (eV)" if task == "EGC" else "RMSE (pp)")
        C.panel(ax, letter, task + (" · family OOD" if task in ["EA", "IP"] else " · group OOD"))
    fig.legend(handles=C.method_handles(), loc="lower center", ncol=4, bbox_to_anchor=(.53, .025), columnspacing=1.2, handlelength=2.0)
    stem = "supp_low_data_curves"
    C.save_figure(fig, stem)
    C.export_plot_data(stem, curves, ["results/statistics/completed_experiments/tables/all_method_summary.csv"],
        "Original descriptive means, equally averaged over the existing group subsamples at each fraction. Seven arms × four tasks × six fractions. No new uncertainty interval or fit.")


def _retention(d):
    retention, drift, sources = [], [], []
    for subdir in ["retention/zinc50k_mlm", "fidelity/invariance"]:
        for path in sorted((C.ROOT/"results/metrics"/subdir).glob("*/metrics.json")):
            j = json.loads(path.read_text())
            if j.get("method") not in C.ARMS or (j.get("method") != "C" and j.get("representation_seed") not in [42, 123, 777, 2025, 2026]):
                continue
            sources.append(str(path.relative_to(C.ROOT)))
            if subdir.startswith("retention"):
                retention.append(j)
            else:
                drift.extend({"method": j["method"], "seed": j["representation_seed"], **r} for r in j["layer_drift_summary"])
    z, dr = pd.DataFrame(retention), pd.DataFrame(drift)
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 6.1))
    fig.subplots_adjust(left=.12, right=.97, top=.93, bottom=.15, hspace=.53, wspace=.55)
    export = []
    for index, field in enumerate(["token_mean_nll", "atom_group_mean_nll"]):
        q = z.groupby("method")[field].mean().reindex(C.ARMS)
        ax = axes[0, index]
        for y, method in enumerate(C.ARMS[::-1]):
            style = C.method_style(method)
            style["linestyle"] = ""
            ax.plot(q[method], y, **style)
            export.append({"panel": "ab"[index], "method": method, "metric": field, "value": q[method]})
        ax.set_yticks(range(7), [C.LABELS[m] for m in C.ARMS[::-1]])
        ax.set_xlabel("Mean NLL")
        ax.set_ylim(-.6, 6.6)
        C.panel(ax, "ab"[index], ["ZINC · token-weighted", "ZINC · atom-group-equal"][index])
    q = d[d.method.isin(C.ARMS) & d.task.isin(["ESOL", "FREESOLV", "LIPOPHILICITY"]) & d.label_fraction.eq(1) & d.input_view.eq("valid")]
    a = q.pivot_table(index="method", columns="task", values="mean").reindex(C.ARMS)[["ESOL", "FREESOLV", "LIPOPHILICITY"]]
    ratios = np.log(a/a.loc["C"])
    cmap = LinearSegmentedColormap.from_list("pecp_response", [C.STYLE["responses"]["periodic_cut_prediction_sd"], "#FFFFFF", C.STYLE["responses"]["traversal_prediction_sd"]])
    image = axes[1, 0].pcolormesh(np.arange(4)-.5, np.arange(8)-.5, ratios.to_numpy(),
        cmap=cmap, norm=TwoSlopeNorm(vmin=-.23, vcenter=0, vmax=.23), shading="flat", rasterized=False)
    axes[1, 0].set_ylim(6.5, -.5)
    axes[1, 0].set_yticks(range(7), [C.LABELS[m] for m in C.ARMS])
    axes[1, 0].set_xticks(range(3), ["ESOL", "FreeSolv", "Lipophilicity"], rotation=25, ha="right")
    for i, method in enumerate(C.ARMS):
        for k, task in enumerate(ratios.columns):
            value = ratios.loc[method, task]
            axes[1, 0].text(k, i, f"{value:+.2f}" if value else "0", ha="center", va="center", fontsize=8,
                             color="white" if abs(value) > .15 else C.STYLE["ink"])
            export.append({"panel": "c", "method": method, "task": task, "metric": "log_error_over_C", "value": value, "original_mean": a.loc[method, task]})
    C.panel(axes[1, 0], "c", "Property retention")
    cb = fig.colorbar(image, ax=axes[1, 0], orientation="horizontal", fraction=.075, pad=.28)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0)
    cb.solids.set_antialiased(False)
    cb.set_ticks([-.2, 0, .2])
    cb.set_label("log(error / C)", fontsize=8)
    a = dr.groupby(["method", "layer"], as_index=False).mean(numeric_only=True)
    for method in C.ARMS:
        q = a[a.method.eq(method)].sort_values("layer")
        style = C.method_style(method)
        style["markerfacecolor"] = "none"
        axes[1, 1].plot(q.layer, q.mean_checkpoint_cosine, **style)
        export.extend({"panel": "d", "method": method, "layer": r.layer, "metric": "mean_checkpoint_cosine", "value": r.mean_checkpoint_cosine} for r in q.itertuples())
    axes[1, 1].set_xlabel("Layer (0 = embedding)")
    axes[1, 1].set_ylabel("Cosine to fixed C")
    axes[1, 1].set_xticks([0, 3, 6, 9, 12])
    axes[1, 1].set_ylim(-.08, 1.055)
    axes[1, 1].set_xlim(-.6, 17.3)
    endpoint = a[a.layer.eq(12)].sort_values("mean_checkpoint_cosine")
    positions = endpoint.mean_checkpoint_cosine.to_numpy().copy()
    for index in range(1, len(positions)):
        positions[index] = max(positions[index], positions[index-1]+.075)
    for row, ypos in zip(endpoint.itertuples(), positions):
        axes[1, 1].annotate(C.LABELS[row.method], xy=(12, row.mean_checkpoint_cosine), xytext=(14, ypos),
            fontsize=8, color=C.COLORS[row.method], va="center", ha="left",
            arrowprops={"arrowstyle": "-", "color": C.COLORS[row.method], "lw": .5})
    C.panel(axes[1, 1], "d", "PI1M coordinate drift")
    fig.legend(handles=C.method_handles(), loc="lower center", ncol=4, bbox_to_anchor=(.53, .01), columnspacing=1.2)
    stem = "supp_retention_and_drift"
    C.save_figure(fig, stem)
    C.export_plot_data(stem, pd.DataFrame(export), sources+["results/statistics/completed_experiments/tables/all_method_summary.csv"],
        "Original seed means. NLL shown as horizontal points without invented intervals. Property log(error/C) retains original +/-0.23 zero-centered limits. Layer points at 0/3/6/9/12 are unshifted; hollow method-specific markers and line patterns distinguish coincident trends.")


def supplement():
    d = C.read_stat("completed_experiments/tables/all_method_summary.csv")
    _low_data(d)
    _retention(d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir")
    parser.add_argument("--project-root")
    args = parser.parse_args()
    C.configure(args.output_dir, args.project_root)
    figure5()
    figure6(1)
    supplement()
    figure6(32)


if __name__ == "__main__":
    main()
