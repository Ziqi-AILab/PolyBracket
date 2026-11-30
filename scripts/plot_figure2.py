# -*- coding: utf-8 -*-
"""Figure 2 for the v0.10 manuscript: recognition, controls, mechanisms.

All numbers come from the archived CSVs in ``scripts/data`` (provenance in
``scripts/data/README.txt``).  Figure width is locked to 8.3 cm (3.27 in), the
RSC single-column measure, so the on-page scale factor is 1.00 and every source
font size below is also its effective printed size.  The retained minimum is
8.0 pt, per the figure legibility gate.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
load = lambda n: pd.read_csv(os.path.join(D, n))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.linewidth": 0.6,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.0,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
INK = "#22282b"; TEAL = "#0f8b8d"; CORAL = "#d1495b"; GREY = "#7d8a97"
LETTER_PT = 9.0


def letter(ax, text):
    """Panel letter, placed in points so it can never fall outside the canvas."""
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction",
                xytext=(-14, 6), textcoords="offset points",
                fontsize=LETTER_PT, fontweight="bold", ha="right", va="bottom")


geo = load("per_seed_metrics.csv")
geo = geo[geo.metric == "triplet_accuracy"]
layers = load("equivalence_summary_by_seed.csv")
ctrl = load("relation_control_comparisons.csv")
ctrl_seed = load("relation_seed_effects.csv")
bond = load("recognition_by_bond.csv")

fig = plt.figure(figsize=(3.27, 4.80))
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.95],
                      hspace=0.95, wspace=0.50,
                      left=0.235, right=0.985, top=0.930, bottom=0.150)

SEEDS = sorted(geo.representation_seed.unique())
XJ = np.linspace(-0.15, 0.15, len(SEEDS))


def mean_line(ax, xpos, value, color):
    ax.plot([xpos - 0.20, xpos + 0.20], [value] * 2, color=color, lw=1.6,
            solid_capstyle="butt")


def pair(ax, scope, offset_scale=1.0):
    d = geo[geo.scope == scope]
    for j, seed in enumerate(SEEDS):
        r = d[d.representation_seed == seed]
        if r.empty:
            continue
        ax.scatter(0 + XJ[j] * offset_scale, r.baseline_value.iloc[0],
                   s=9, color=CORAL, alpha=.5, linewidths=0)
        ax.scatter(1 + XJ[j] * offset_scale, r.candidate_value.iloc[0],
                   s=9, color=TEAL, alpha=.5, linewidths=0)
    mean_line(ax, 0, d.baseline_value.mean(), CORAL)
    mean_line(ax, 1, d.candidate_value.mean(), TEAL)


# a -- boundary-shift triplet accuracy
ax_a = fig.add_subplot(gs[0, 0])
pair(ax_a, "alternative_periodic_cut")
ax_a.set_xticks([0, 1]); ax_a.set_xticklabels(["ASC", "PECP"])
ax_a.set_xlim(-0.45, 1.45); ax_a.set_ylim(0.42, 0.90)
ax_a.set_yticks([0.5, 0.7, 0.9])
ax_a.set_ylabel("Triplet accuracy")
letter(ax_a, "a")

# b -- the two connectivity edits, distinguished by marker shape
ax_b = fig.add_subplot(gs[0, 1])
edits = (("endpoint_relocation", -0.17, "o"), ("closure_rewiring", 0.17, "^"))
for scope, off, marker in edits:
    d = geo[geo.scope == scope]
    open_marker = marker == "^"
    for j, seed in enumerate(SEEDS):
        r = d[d.representation_seed == seed]
        if r.empty:
            continue
        kw = dict(s=9, linewidths=0.7, alpha=.75, marker=marker)
        if open_marker:
            kw.update(facecolors="none")
        ax_b.scatter(off + XJ[j] * .4, r.baseline_value.iloc[0], edgecolors=CORAL, **kw)
        ax_b.scatter(1 + off + XJ[j] * .4, r.candidate_value.iloc[0], edgecolors=TEAL, **kw)
    ax_b.plot([off - .10, off + .10], [d.baseline_value.mean()] * 2, color=CORAL, lw=1.4)
    ax_b.plot([1 + off - .10, 1 + off + .10], [d.candidate_value.mean()] * 2,
              color=TEAL, lw=1.4)
ax_b.set_xticks([0, 1]); ax_b.set_xticklabels(["ASC", "PECP"])
ax_b.set_xlim(-0.55, 1.55); ax_b.set_ylim(0.50, 1.16)
ax_b.set_yticks([0.6, 0.7, 0.8])
ax_b.set_ylabel("Triplet accuracy")
letter(ax_b, "b")
handles = [plt.Line2D([], [], ls="none", marker="o", markerfacecolor=GREY,
                      markeredgecolor=GREY, markersize=3.4, label="relocated"),
           plt.Line2D([], [], ls="none", marker="^", markerfacecolor="none",
                      markeredgecolor=GREY, markersize=4.2, label="rewired")]
ax_b.legend(handles=handles, loc="upper left", ncol=1, handletextpad=0.25,
            labelspacing=0.10, borderpad=0.0, bbox_to_anchor=(-0.03, 1.01))

# c -- component control, with the three shared seeds
ax_c = fig.add_subplot(gs[1, 0])
rows = ctrl[(ctrl.metric == "triplet_accuracy") &
            (ctrl.comparison.isin(["equivalence_only_vs_full_objective",
                                   "topology_negative_only_vs_full_objective"]))]
vals = [rows.full_objective_mean.mean(),
        rows[rows.comparison.str.startswith("equivalence")].candidate_mean.mean(),
        rows[rows.comparison.str.startswith("topology")].candidate_mean.mean()]
ax_c.bar([0, 1, 2], vals, color=[TEAL, CORAL, CORAL], width=.62, linewidth=0)
cseed = ctrl_seed[(ctrl_seed.metric == "triplet_accuracy") &
                  (ctrl_seed.analysis_scope == "overall") &
                  (ctrl_seed.comparison.isin(["equivalence_only_vs_full_objective",
                                              "topology_negative_only_vs_full_objective"]))]
for x, comp in ((1, "equivalence_only_vs_full_objective"),
                (2, "topology_negative_only_vs_full_objective")):
    s = cseed[cseed.comparison == comp]
    ax_c.scatter(x + np.linspace(-.12, .12, len(s)), s.candidate_mean, s=6,
                 color="#33393d", alpha=.65, linewidths=0)
full_seed = cseed[cseed.comparison == "equivalence_only_vs_full_objective"]
ax_c.scatter(0 + np.linspace(-.12, .12, len(full_seed)), full_seed.reference_mean,
             s=6, color="#33393d", alpha=.65, linewidths=0)
ax_c.set_xticks([0, 1, 2])
ax_c.set_xticklabels(["full", "$-$neg.", "$-$eq."])
ax_c.set_ylim(0, 1.15); ax_c.set_yticks([0, 0.5, 1.0])
ax_c.set_ylabel("Triplet accuracy")
letter(ax_c, "c")
ax_c.text(0.5, 1.03, "cos 0.865\n$\\rightarrow$ 0.864", transform=ax_c.transAxes,
          fontsize=8.0, color=INK, ha="center", va="top", linespacing=1.15)

# d -- layer-resolved geometry
ax_d = fig.add_subplot(gs[1, 1])
style = {"alternative_periodic_cut": ("boundary", TEAL),
         "atom_order_permutation": ("atom order", CORAL)}
for fam, (label, color) in style.items():
    for method, ls in (("A_eqs", "-"), ("A_gcl", "--")):
        d = layers[(layers.view_family == fam) & (layers.method == method)]
        if d.empty:
            continue
        for _, sd in d.groupby("representation_seed"):
            gm = sd.groupby("layer").mean_cosine.mean()
            ax_d.plot(gm.index, gm.values, color=color, lw=.35, alpha=.30, ls=ls)
        gm = d.groupby("layer").mean_cosine.mean()
        ax_d.plot(gm.index, gm.values, color=color, lw=1.35, ls=ls)
ax_d.set_xlabel("Layer", labelpad=2); ax_d.set_ylabel("Cosine to anchor")
ax_d.set_xticks([0, 6, 12]); ax_d.set_xlim(-0.5, 12.6); ax_d.set_ylim(0.70, 1.01)
ax_d.set_yticks([0.8, 0.9, 1.0])
letter(ax_d, "d")
handles = [plt.Line2D([], [], color=style[f][1], lw=1.35, ls="-", label=style[f][0])
           for f in style]
ax_d.legend(handles=handles, loc="lower left", handlelength=1.5,
            labelspacing=0.12, borderpad=0.0, handletextpad=0.4,
            bbox_to_anchor=(-0.02, 0.02))
# the solid/dashed convention is stated above the panel to avoid overplotting
ax_d.set_title("solid PECP $\\cdot$ dashed ASC", loc="right", pad=4, fontsize=8.0,
               color=GREY)
ax_d.set_xlabel("Layer", labelpad=2)

# e -- per-bond-class Recall@1 gain with sample sizes
ax_e = fig.add_subplot(gs[2, :])
names = {"C-C SINGLE": "C\u2013C", "C-C DOUBLE": "C=C", "C-C TRIPLE": "C$\\equiv$C",
         "C-O SINGLE": "C\u2013O", "C-N SINGLE": "C\u2013N", "C-S SINGLE": "C\u2013S",
         "N-P DOUBLE": "N=P", "C-N DOUBLE": "C=N", "C-O DOUBLE": "C=O",
         "C-P SINGLE": "C\u2013P"}
order = np.argsort(-bond.recall_difference_percentage_points.values)
labels = ["%s (%d)" % (names.get(bond.bond_type.iloc[i], bond.bond_type.iloc[i]),
                       int(bond.n_triplets.iloc[i])) for i in order]
ax_e.barh(range(len(order)), bond.recall_difference_percentage_points.values[order],
          color=TEAL, height=.62, linewidth=0)
ax_e.set_yticks(range(len(order)))
ax_e.set_yticklabels(labels)
ax_e.invert_yaxis()
ax_e.set_xlabel("Recall@1 gain (pp)")
ax_e.set_xlim(0, 58); ax_e.set_xticks([0, 20, 40])
letter(ax_e, "e")

for ax in (ax_a, ax_b, ax_c, ax_d, ax_e):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

fig.savefig(os.path.join(HERE, "figure2.pdf"), dpi=600)
fig.savefig(os.path.join(HERE, "figure2.png"), dpi=300)
print("ok")
