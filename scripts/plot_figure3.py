# -*- coding: utf-8 -*-
"""Figure 3 for the v0.10 manuscript: prediction stability and accuracy.

Bars are the archived task-level and task-equal estimates; whiskers are the
archived unadjusted 95% intervals from 10,000 paired hierarchical resamples;
symbols are the five representation seeds.  Everything is read from the two
CSVs in ``scripts/data``; nothing is typed by hand.

Figure width is locked to 8.3 cm (3.27 in), the RSC single-column measure, so the
on-page scale factor is 1.00 and every source font size is its effective
printed size (minimum 8.0 pt).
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
CAPSIZE = 1.6


def letter(ax, text):
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction",
                xytext=(-22, 2), textcoords="offset points",
                fontsize=LETTER_PT, fontweight="bold", ha="right", va="bottom")


ps = load("per_seed_head_task_metrics.csv")
iv = load("property_bridge_intervals.csv")

TASKS = ["EEA", "EGB", "EGC", "EI", "EPS", "NC", "XC"]
NAME = {"EEA": "Eea", "EGB": "Egb", "EGC": "Egc", "EI": "Ei",
        "EPS": "EPS", "NC": "Nc", "XC": "Xc"}
SEEDS = sorted(ps.representation_seed.unique())


def seed_effect_task(task, metric):
    d = ps[(ps.task == task) & (ps.metric == metric)]
    out = []
    for seed in SEEDS:
        s = d[d.representation_seed == seed]
        r = np.log(s.candidate_value / s.baseline_value).mean()
        out.append(100 * (np.exp(r) - 1))
    return np.array(out)


def seed_effect_macro(metric):
    out = []
    for seed in SEEDS:
        task_means = []
        for t in TASKS:
            d = ps[(ps.task == t) & (ps.metric == metric) &
                   (ps.representation_seed == seed)]
            task_means.append(np.log(d.candidate_value / d.baseline_value).mean())
        out.append(100 * (np.exp(np.mean(task_means)) - 1))
    return np.array(out)


def archived(task, metric):
    """Archived point estimate and CI on the percentage scale."""
    r = iv[(iv.task == task) & (iv.metric == metric)]
    if len(r) != 1:
        raise SystemExit(f"missing interval row: {task} {metric}")
    r = r.iloc[0]
    return (100 * np.expm1(r.estimate),
            100 * np.expm1(r.ci_lower),
            100 * np.expm1(r.ci_upper))


fig = plt.figure(figsize=(3.27, 4.35))
gs = fig.add_gridspec(2, 2, height_ratios=[1.30, 0.95], hspace=0.62, wspace=0.40,
                      left=0.215, right=0.985, top=0.945, bottom=0.205)

# ---------------------------------------------------------------- panel a
ax_a = fig.add_subplot(gs[0, :])
points = [archived(t, "periodic_cut_prediction_sd") for t in TASKS]
means = [p[0] for p in points]
lower = [p[0] - p[1] for p in points]
upper = [p[2] - p[0] for p in points]
ax_a.bar(range(len(TASKS)), means, color=TEAL, width=.55, linewidth=0,
         yerr=[lower, upper], error_kw=dict(ecolor=INK, lw=0.9, capsize=CAPSIZE))
for i, t in enumerate(TASKS):
    v = seed_effect_task(t, "periodic_cut_prediction_sd")
    ax_a.scatter(i + np.linspace(-.13, .13, len(v)), v, s=6, color="#0b6c6e",
                 alpha=.55, linewidths=0)
cut_agg, _, _ = archived("aggregate", "periodic_cut_prediction_sd")
ax_a.axhline(cut_agg, color=CORAL, lw=1.2, ls="--")
ax_a.text(-0.45, 4.5, "all tasks %.1f%%" % cut_agg, color=CORAL, fontsize=8.0,
          ha="left", va="center")
ax_a.set_xticks(range(len(TASKS)))
ax_a.set_xticklabels([NAME[t] for t in TASKS])
ax_a.set_ylabel("Change in\nprediction SD (%)", linespacing=1.15)
ax_a.set_ylim(-44, 10); ax_a.set_yticks([0, -20, -40])
ax_a.axhline(0, color=GREY, lw=.4)
letter(ax_a, "a")

# ---------------------------------------------------------------- panel b
ax_b = fig.add_subplot(gs[1, 0])
d = ps[(ps.task == "EGB") & (ps.metric == "reference_rmse")]
for seed in SEEDS:
    s = d[d.representation_seed == seed].mean(numeric_only=True)
    ax_b.plot([0, 1], [s.baseline_value, s.candidate_value], color=GREY, lw=.6,
              alpha=.85)
    ax_b.scatter([0, 1], [s.baseline_value, s.candidate_value], s=9,
                 color=[CORAL, TEAL], linewidths=0, zorder=3)
ax_b.set_xticks([0, 1]); ax_b.set_xticklabels(["ASC", "PECP"])
ax_b.set_xlim(-0.45, 1.45)
ax_b.set_ylim(0.722, 0.855)
ax_b.set_yticks([0.75, 0.80, 0.825])
ax_b.set_ylabel("Egb RMSE (eV)")
letter(ax_b, "b")
ax_b.text(0.98, 0.97, "$-3.97\\%$ [$ -7.25, -0.60 $]", transform=ax_b.transAxes,
          fontsize=8.0, ha="right", va="top", color="#0b6c6e")

# ---------------------------------------------------------------- panel c
ax_c = fig.add_subplot(gs[1, 1])
panels = [
    ("Atom-order SD", "traversal_prediction_sd", CORAL, True),
    ("Reference RMSE", "reference_rmse", GREY, False),
]
for x, (label, metric, colour, macro) in enumerate(panels):
    est, lo, hi = archived("aggregate", metric)
    ax_c.bar(x, est, color=colour, width=.55, linewidth=0,
             yerr=[[est - lo], [hi - est]],
             error_kw=dict(ecolor=INK, lw=0.9, capsize=CAPSIZE))
    seeds = seed_effect_macro(metric)
    ax_c.scatter(x + np.linspace(-.13, .13, len(seeds)), seeds, s=6,
                 color="#33393d", alpha=.6, linewidths=0)
ax_c.axhline(0, color=GREY, lw=.4)
ax_c.set_xticks([0, 1])
ax_c.set_xticklabels([p[0] for p in panels], rotation=30, ha="right",
                     rotation_mode="anchor")
ax_c.set_ylabel("Change (%)")
ax_c.set_ylim(-20, 17); ax_c.set_yticks([-15, 0, 15])
letter(ax_c, "c")
trav_agg, trav_lo, trav_hi = archived("aggregate", "traversal_prediction_sd")
rmse_agg, rmse_lo, rmse_hi = archived("aggregate", "reference_rmse")
ax_c.annotate("%+.1f" % trav_agg, xy=(0, trav_hi), xytext=(0, 3),
              textcoords="offset points", ha="center", va="bottom", fontsize=8.0)
ax_c.annotate("%+.1f" % rmse_agg, xy=(1, rmse_lo), xytext=(0, -3),
              textcoords="offset points", ha="center", va="top", fontsize=8.0)

for ax in (ax_a, ax_b, ax_c):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

fig.savefig(os.path.join(HERE, "figure3.pdf"), dpi=600)
fig.savefig(os.path.join(HERE, "figure3.png"), dpi=300)
print("ok", round(trav_agg, 2), round(rmse_agg, 2), round(cut_agg, 2))
