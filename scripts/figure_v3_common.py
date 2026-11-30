"""Shared styling and source exports for the independent PECP figure revision."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures_v3"
STAT = ROOT / "results/statistics"
STYLE = {}
COLORS = {}
MARKERS = {}
LABELS = {}
ARMS = ["C", "B0", "A0", "A_att", "A_gcl", "A_eqs", "B_eqs"]
SEVEN = ["EEA", "EGB", "EGC", "EI", "EPS", "NC", "XC"]
TASKS = ["EA", "IP", "EGC", "EGB", "EEA", "EI", "XC", "EPS", "NC", "OPV", "PE-II", "PE-I"]


def configure(output_dir=None, project_root=None):
    global ROOT, OUT, STAT, STYLE, COLORS, MARKERS, LABELS
    if project_root is not None:
        ROOT = Path(project_root).resolve()
    OUT = Path(output_dir).resolve() if output_dir else ROOT / "paper/figures_v3"
    STAT = ROOT / "results/statistics"
    STYLE = yaml.safe_load((ROOT / "configs/figures/style.yaml").read_text())
    for path in font_manager.findSystemFonts():
        if "NimbusSans" in path:
            font_manager.fontManager.addfont(path)
    COLORS = {key: value["color"] for key, value in STYLE["methods"].items()}
    MARKERS = {key: value["marker"] for key, value in STYLE["methods"].items()}
    LABELS = {key: value["label"] for key, value in STYLE["methods"].items()}
    plt.rcParams.update({
        "font.family": STYLE["font"], "font.size": STYLE["label_size_pt"],
        "axes.labelsize": STYLE["label_size_pt"], "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "text.color": STYLE["ink"],
        "axes.labelcolor": STYLE["ink"], "xtick.color": STYLE["ink"],
        "ytick.color": STYLE["ink"], "axes.edgecolor": STYLE["ink"],
        "axes.linewidth": .65, "lines.linewidth": 1.15,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "figure.facecolor": "white",
        "savefig.facecolor": "white", "legend.frameon": False,
    })
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data").mkdir(exist_ok=True)
    return OUT


def read_stat(relative):
    return pd.read_csv(STAT / relative, float_precision="round_trip")


def panel(ax, letter, title):
    ax.set_title(title, loc="left", pad=8, fontsize=9, fontweight="normal")
    ax.text(-.02, 1.10, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="right")
    ax.tick_params(direction="out", length=3, pad=3)


def method_style(method, **extra):
    spec = STYLE["methods"][method]
    return dict(color=spec["color"], marker=spec["marker"],
                linestyle=spec["line"], markerfacecolor=("white" if spec["fill"] == "none" else spec["color"]),
                markeredgecolor=spec["color"], markersize=4,
                label=spec["label"], **extra)


def method_handles(methods=None):
    return [Line2D([], [], **method_style(method)) for method in (methods or ARMS)]


def save_figure(fig, stem):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=STYLE["png_dpi"])
    plt.close(fig)


def export_plot_data(stem, frame, sources, notes=""):
    """Save just the rows used for a figure; scientific inputs remain read-only."""
    frame.to_csv(OUT / "data" / f"{stem}.csv", index=False)
    (OUT / "data" / f"{stem}.sources.json").write_text(json.dumps({
        "figure": stem, "source_paths": list(sources), "notes": notes,
        "rows": len(frame), "scientific_resampling": False,
    }, indent=2, ensure_ascii=False) + "\n")


configure()
