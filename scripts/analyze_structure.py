#!/usr/bin/env python
"""Describe saved test predictions by the chemistry of their repeat boundary.

No model is loaded, no prediction is regenerated, and no resampling is used.
All outputs stay under ChemComm/new/analysis/structure.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import Ellipse, PathPatch, Rectangle
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "analysis" / "structure"
FIG = OUT / "figures"
SEEDS = (42, 123, 777, 2025, 2026)
HEADS = (11, 22, 33)
TASKS = ("EEA", "EGB", "EGC", "EI", "EPS", "NC", "XC")
METHODS = ("A_gcl", "A_eqs")
DISPLAY = {"A_gcl": "Randomized positives (A_gcl)", "A_eqs": "Mixed positives (A_eqs)"}
METRICS = ("retrieval_correct_at_1", "reciprocal_rank", "topology_margin", "triplet_correct", "anchor_positive_cosine")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def save(frame, name):
    frame.to_csv(OUT / name, index=False, float_format="%.10g")


def boundary(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot parse saved repeat: {smiles}")
    dummy = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummy) != 2 or any(a.GetDegree() != 1 for a in dummy):
        raise ValueError(f"Not a dual-attachment repeat: {smiles}")
    adjacent = [a.GetNeighbors()[0] for a in dummy]
    bonds = [mol.GetBondBetweenAtoms(d.GetIdx(), a.GetIdx()) for d, a in zip(dummy, adjacent)]
    orders = [str(b.GetBondType()) for b in bonds]
    if orders[0] != orders[1]:
        raise ValueError("Saved repeat has inconsistent terminal bond orders")
    return "-".join(sorted(a.GetSymbol() for a in adjacent)) + " " + orders[0]


def bond_name(key):
    atoms, order = key.split()
    return atoms.replace("-", {"SINGLE": "–", "DOUBLE": "=", "TRIPLE": "≡"}[order])


def tex_bond(key):
    atoms, order = key.split()
    return atoms.replace("-", {"SINGLE": "--", "DOUBLE": "=", "TRIPLE": r"$\equiv$"}[order])


def save_figure(fig, stem):
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{stem}.{suffix}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def recognition():
    path = ROOT / "data/relations/test/pi1m_triplets.parquet"
    relations = pd.read_parquet(path)
    relations = relations.loc[relations.positive_relation.eq("alternative_periodic_cut")].copy()
    relations["bond_type"] = relations.positive_psmiles.map(boundary)
    relations["non_dummy_atoms"] = relations.anchor_psmiles.map(
        lambda s: sum(a.GetAtomicNum() != 0 for a in Chem.MolFromSmiles(s).GetAtoms()))
    keys = ["split", "triplet_id", "anchor_sample_id", "positive_sample_id", "negative_sample_id"]
    annotation = relations[keys + ["bond_type", "non_dummy_atoms"]]
    save(relations.drop(columns="retrieval_decoy_bank_indices"), "recognition_triplet_structures.csv")
    blocks, files = [], []
    for method in METHODS:
        for seed in SEEDS:
            source = ROOT / f"results/metrics/fidelity/relations/{method}_seed-{seed}/triplet_metrics.parquet"
            frame = pd.read_parquet(source, columns=keys + ["positive_relation", "method", "representation_seed", *METRICS])
            frame = frame.loc[frame.positive_relation.eq("alternative_periodic_cut")]
            frame = frame.merge(annotation, on=keys, validate="one_to_one")
            for metric in METRICS:
                frame[metric] = frame[metric].astype(float)
            blocks.append(frame)
            files.append({"analysis": "recognition", "source_path": str(source), "selected_rows": len(frame)})
    records = pd.concat(blocks, ignore_index=True)
    save(records, "recognition_per_triplet_seed.csv")
    seed = records.groupby(["bond_type", "method", "representation_seed"], as_index=False)[list(METRICS)].mean()
    save(seed, "recognition_per_seed.csv")
    means = seed.groupby(["bond_type", "method"])[list(METRICS)].mean().unstack("method")
    means.columns = [f"{a}_{b}" for a, b in means.columns]
    means = means.reset_index().merge(relations.groupby("bond_type").agg(
        n_triplets=("triplet_id", "size"), n_periodic_identities=("anchor_identity", "nunique")).reset_index())
    means["recall_difference_percentage_points"] = 100 * (means.retrieval_correct_at_1_A_eqs - means.retrieval_correct_at_1_A_gcl)
    means["margin_difference"] = means.topology_margin_A_eqs - means.topology_margin_A_gcl
    means = means.sort_values("n_triplets", ascending=False).reset_index(drop=True)
    save(means, "recognition_by_bond.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), constrained_layout=True)
    colors = {"A_gcl": "#777777", "A_eqs": "#007d8a"}
    y = np.arange(len(means))
    for ax, metric, xlabel in zip(axes, ["retrieval_correct_at_1", "topology_margin"], ["Recall@1", "Topology margin"]):
        for j, method in enumerate(METHODS):
            offset = (j - .5) * .18
            ax.plot(means[f"{metric}_{method}"], y + offset, "o", color=colors[method], label=DISPLAY[method], ms=6)
            for i, key in enumerate(means.bond_type):
                values = seed.loc[seed.bond_type.eq(key) & seed.method.eq(method), metric]
                ax.plot(values, np.full(len(values), i + offset), "|", color=colors[method], alpha=.6, ms=8)
        ax.set_yticks(y, [f"{bond_name(r.bond_type)}  (n={r.n_triplets})" for r in means.itertuples()])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=.2)
    axes[0].set_xlim(-.025, 1.025)
    axes[1].axvline(0, color="#bbbbbb", lw=.7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="upper center",
               bbox_to_anchor=(.5, 1.075), ncol=2)
    save_figure(fig, "recognition_by_boundary_bond")
    return relations, records, means, files


def property_analysis():
    labels = []
    for task in TASKS:
        frame = pd.read_parquet(ROOT / f"data/derived/property_views/partitions/{task.lower()}__structure_only.parquet")
        frame = frame.loc[frame.view_family.eq("periodic_cut")].copy()
        frame["task"] = task
        frame["bond_type"] = frame.view_text.map(boundary)
        labels.append(frame)
    labels = pd.concat(labels, ignore_index=True)
    save(labels, "property_saved_cut_structures.csv")
    task_counts = labels.groupby(["task", "bond_type"]).agg(
        n_views=("view_id", "size"), n_records=("sample_id", "nunique"),
        n_periodic_identities=("canonical_identity", "nunique")).reset_index()
    counts = labels.groupby("bond_type").agg(n_views=("view_id", "size"),
        n_task_records=("sample_id", "nunique"), n_periodic_identities=("canonical_identity", "nunique")).reset_index()
    counts = counts.sort_values("n_views", ascending=False).reset_index(drop=True)
    save(counts, "property_bond_counts.csv")
    scope = labels.groupby("task").agg(n_cut_views=("view_id", "size"), n_records=("sample_id", "nunique"),
        n_periodic_identities=("canonical_identity", "nunique")).reset_index()
    scope = pd.concat([scope, pd.DataFrame([{"task": "aggregate", "n_cut_views": len(labels),
        "n_records": labels[["task", "sample_id"]].drop_duplicates().shape[0],
        "n_periodic_identities": labels.canonical_identity.nunique()}])], ignore_index=True)
    save(scope, "property_scope.csv")
    if tuple(scope.loc[scope.task.eq("aggregate"), ["n_cut_views", "n_records", "n_periodic_identities"]].iloc[0]) != (17835, 4765, 2801):
        raise ValueError("Property scope differs from the approved existing cohort")
    manifest = pd.read_csv(ROOT / "runs/manifests/property_views/property_view_prediction_manifest.tsv", sep="\t")
    selected = manifest.loc[manifest.arm.isin(METHODS) & manifest.representation_seed.isin(SEEDS)
        & manifest.task.isin(TASKS) & manifest.protocol.eq("group_ood")
        & manifest.input_view.eq("structure_only") & manifest.label_fraction.eq(1.0) & manifest.subsample_id.eq(0)]
    annotation = labels[["partition_id", "view_id", "bond_type", "canonical_identity"]]
    blocks, files = [], []
    columns = ["sample_id", "task", "split", "group_id", "method", "representation_seed", "head_seed",
        "protocol", "fold", "view_id", "partition_id", "view_family", "reference_y_pred", "y_pred"]
    for index, row in enumerate(selected.itertuples(index=False)):
        for head in HEADS:
            path = Path(row.output_root) / f"head-seed-{head}/equivalent_view_predictions.parquet"
            frame = pd.read_parquet(path, columns=columns, filters=[("view_family", "=", "periodic_cut")])
            frame = frame.loc[frame.split.eq("test")]
            frame = frame.merge(annotation, on=["partition_id", "view_id"], how="left", validate="one_to_one")
            if frame.bond_type.isna().any():
                raise ValueError(f"Unlabelled saved cut in {path}")
            files.append({"analysis": "property", "source_path": str(path), "selected_rows": len(frame)})
            # Keep reference once, regardless of the number of cut views in the class.
            rows = []
            for (sample, bond), cell in frame.groupby(["sample_id", "bond_type"], sort=False):
                first = cell.iloc[0]
                values = np.r_[float(first.reference_y_pred), cell.y_pred.to_numpy(dtype=float)]
                rows.append({"sample_id": sample, "task": row.task, "protocol": row.protocol,
                    "fold": int(row.fold), "method": row.arm, "representation_seed": int(row.representation_seed),
                    "head_seed": head, "bond_type": bond, "group_id": first.group_id,
                    "canonical_identity": first.canonical_identity, "n_cut_views": len(cell),
                    "n_predictions": len(values), "reference_y_pred": float(first.reference_y_pred),
                    "bond_prediction_sd": float(np.std(values, ddof=0)),
                    "mean_absolute_view_delta": float(np.mean(np.abs(values[1:] - values[0])))})
            blocks.append(pd.DataFrame(rows))
        if index % 25 == 0:
            print(f"Property files: {(index + 1) * len(HEADS)}/{len(selected) * len(HEADS)}", flush=True)
    records = pd.concat(blocks, ignore_index=True)
    save(records, "property_per_record_bond_seed_head.csv")
    pairkeys = ["task", "protocol", "fold", "sample_id", "bond_type", "representation_seed", "head_seed"]
    paired = records.loc[records.method.eq("A_eqs"), pairkeys + ["bond_prediction_sd"]].merge(
        records.loc[records.method.eq("A_gcl"), pairkeys + ["bond_prediction_sd"]],
        on=pairkeys, how="outer", validate="one_to_one", suffixes=("_A_eqs", "_A_gcl"))
    if paired.isna().any().any():
        raise ValueError("The two models do not share the same saved property rows")
    perrun = records.groupby(["task", "bond_type", "method", "representation_seed", "head_seed"], as_index=False).agg(
        mean_prediction_sd=("bond_prediction_sd", "mean"), n_records=("sample_id", "size"))
    save(perrun, "property_per_task_bond_seed_head.csv")
    seed = perrun.groupby(["task", "bond_type", "method", "representation_seed"], as_index=False).agg(
        mean_prediction_sd=("mean_prediction_sd", "mean"), n_records=("n_records", "first"))
    save(seed, "property_per_task_bond_seed.csv")
    means = seed.groupby(["task", "bond_type", "method"]).mean_prediction_sd.mean().unstack("method").reset_index()
    means = means.rename(columns={m: f"mean_sd_{m}" for m in METHODS})
    means["sd_difference"] = means.mean_sd_A_eqs - means.mean_sd_A_gcl
    means["sd_change_percent"] = 100 * (means.mean_sd_A_eqs / means.mean_sd_A_gcl - 1)
    grid = pd.MultiIndex.from_product([TASKS, counts.bond_type], names=["task", "bond_type"]).to_frame(index=False)
    means = grid.merge(task_counts, how="left").merge(means, how="left")
    for col in ("n_views", "n_records", "n_periodic_identities"):
        means[col] = means[col].fillna(0).astype(int)
    save(means, "property_by_task_bond.csv")
    supported = means.loc[means.n_records.gt(0)]
    aggregate = supported.groupby("bond_type").agg(n_tasks=("task", "size"),
        task_macro_sd_change_percent=("sd_change_percent", "mean"),
        minimum_task_change_percent=("sd_change_percent", "min"),
        maximum_task_change_percent=("sd_change_percent", "max"),
        n_tasks_lower_sd=("sd_change_percent", lambda x: int((x < 0).sum())),
        n_tasks_higher_sd=("sd_change_percent", lambda x: int((x > 0).sum()))).reset_index().merge(counts)
    save(aggregate, "property_by_bond_task_macro.csv")
    draw_property_heatmap(means, counts)
    return means, counts, scope, aggregate, files


def draw_property_heatmap(means, counts):
    change = means.pivot(index="bond_type", columns="task", values="sd_change_percent").reindex(index=counts.bond_type, columns=TASKS)
    n = means.pivot(index="bond_type", columns="task", values="n_records").reindex(index=counts.bond_type, columns=TASKS)
    fig, ax = plt.subplots(figsize=(10.7, 9.1), constrained_layout=True)
    scale = max(15., float(np.nanmax(np.abs(change.to_numpy()))))
    mesh = ax.imshow(np.ma.masked_invalid(change.to_numpy()), cmap="RdBu_r", vmin=-scale, vmax=scale, aspect="auto")
    ax.set_xticks(np.arange(len(TASKS)), TASKS)
    ax.set_yticks(np.arange(len(counts)), [bond_name(x) for x in counts.bond_type])
    for i in range(len(counts)):
        for j in range(len(TASKS)):
            value, number = change.iloc[i, j], int(n.iloc[i, j])
            text = f"{value:+.1f}%\nn={number}" if number else "No records"
            color = "white" if number and abs(value) > scale * .55 else "#222222"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.2, color=color)
    ax.set_title("Prediction SD by the bond at the new repeat boundary", loc="left", fontsize=12, pad=12)
    fig.colorbar(mesh, ax=ax, shrink=.7, label="SD change relative to A_gcl (randomized positives) (%)\nNegative = lower prediction SD")
    save_figure(fig, "property_sd_by_boundary_bond")


def svg_path(data):
    """Read the absolute SVG path commands emitted by RDKit into vector paths."""
    tokens = re.findall(r"[A-Za-z]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", data)
    vertices, codes, i, command = [], [], 0, None
    sizes = {"M": 2, "L": 2, "Q": 4, "C": 6}
    while i < len(tokens):
        if tokens[i].isalpha():
            command = tokens[i]
            i += 1
        if command in ("Z", "z"):
            vertices.append((0., 0.)); codes.append(MplPath.CLOSEPOLY); command = None
            continue
        if command not in sizes:
            raise ValueError(f"Unsupported RDKit SVG command {command}")
        size = sizes[command]
        values = list(map(float, tokens[i:i + size])); i += size
        vertices.extend(zip(values[::2], values[1::2]))
        code = {"M": MplPath.MOVETO, "L": MplPath.LINETO, "Q": MplPath.CURVE3, "C": MplPath.CURVE4}[command]
        codes.extend([code] * (size // 2))
        if command == "M":
            command = "L"
    return MplPath(vertices, codes)


def draw_repeat(ax, smiles):
    mol = Chem.MolFromSmiles(smiles)
    dummy = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    atoms = sorted({a.GetIdx() for a in dummy} | {a.GetNeighbors()[0].GetIdx() for a in dummy})
    bonds = [mol.GetBondBetweenAtoms(a.GetIdx(), a.GetNeighbors()[0].GetIdx()).GetIdx() for a in dummy]
    drawer = rdMolDraw2D.MolDraw2DSVG(1000, 220)
    options = drawer.drawOptions()
    options.padding = .08
    options.minFontSize = 18
    options.maxFontSize = 24
    options.bondLineWidth = 1.7
    options.highlightBondWidthMultiplier = 12
    options.setHighlightColour((.80, .90, .93))
    drawer.DrawMolecule(mol, highlightAtoms=atoms, highlightBonds=bonds)
    drawer.FinishDrawing()
    document = ET.fromstring(drawer.GetDrawingText())
    for item in document.iter():
        tag = item.tag.rsplit("}", 1)[-1]
        style = dict(p.split(":", 1) for p in item.attrib.get("style", "").split(";") if ":" in p)
        fill, stroke = style.get("fill", item.attrib.get("fill", "none")), style.get("stroke", "none")
        width = float(style.get("stroke-width", "0").replace("px", ""))
        kwargs = {"facecolor": fill, "edgecolor": stroke, "linewidth": width * .6}
        if tag == "path":
            ax.add_patch(PathPatch(svg_path(item.attrib["d"]), **kwargs))
        elif tag == "ellipse":
            ax.add_patch(Ellipse((float(item.attrib["cx"]), float(item.attrib["cy"])),
                2 * float(item.attrib["rx"]), 2 * float(item.attrib["ry"]), **kwargs))
        elif tag == "rect":
            ax.add_patch(Rectangle((float(item.attrib.get("x", 0)), float(item.attrib.get("y", 0))),
                float(item.attrib["width"]), float(item.attrib["height"]), **kwargs))
    ax.set(xlim=(0, 1000), ylim=(220, 0), aspect="equal")
    ax.axis("off")


def example_figures(relations, records):
    chosen = []
    for bond, cell in relations.groupby("bond_type", sort=True):
        candidate = cell.assign(distance=(cell.non_dummy_atoms - cell.non_dummy_atoms.median()).abs(),
            numeric_id=cell.triplet_id.str.split(":").str[-1].astype(int)).sort_values(["distance", "numeric_id"]).iloc[0].to_dict()
        candidate["selection"] = "nearest class median non-dummy atom count; tie by numeric triplet ID"
        candidate["example_role"] = "bond_class_representative"
        chosen.append(candidate)
    outcome = records.groupby(["triplet_id", "method"]).retrieval_correct_at_1.sum().unstack("method")
    failed = outcome.index[(outcome.A_gcl == 0) & (outcome.A_eqs == 0)]
    failures = relations.loc[relations.triplet_id.isin(failed)].copy()
    candidate = failures.assign(distance=(failures.non_dummy_atoms - failures.non_dummy_atoms.median()).abs(),
        numeric_id=failures.triplet_id.str.split(":").str[-1].astype(int)).sort_values(["distance", "numeric_id"]).iloc[0].to_dict()
    candidate["selection"] = "Recall@1=0/5 for both models; nearest shared-failure median atom count; tie by numeric triplet ID"
    candidate["example_role"] = "shared_failure"
    chosen.append(candidate)
    examples = pd.DataFrame(chosen).drop(columns="retrieval_decoy_bank_indices", errors="ignore")
    scores = records.loc[records.triplet_id.isin(examples.triplet_id)].copy()
    save(scores, "example_per_seed_scores.csv")
    summary = scores.groupby(["triplet_id", "method"]).agg(
        correct_retrieval_seeds=("retrieval_correct_at_1", "sum"), mean_topology_margin=("topology_margin", "mean"),
        mean_anchor_positive_cosine=("anchor_positive_cosine", "mean"), correct_triplet_seeds=("triplet_correct", "sum")).unstack("method")
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    examples = examples.merge(summary.reset_index(), on="triplet_id", how="left", validate="one_to_one")
    stems = []
    for i, row in enumerate(examples.itertuples(index=False), 1):
        stem = f"example_{i:02d}_{row.triplet_id.replace(':', '_')}"
        stems.append(stem)
        fig, axes = plt.subplots(3, 1, figsize=(9.4, 7.9))
        titles = ("Reference repeat unit", "Same periodic chain: shifted boundary", "Observed different connectivity")
        for ax, smiles, title in zip(axes, [row.anchor_psmiles, row.positive_psmiles, row.negative_psmiles], titles):
            draw_repeat(ax, smiles)
            ax.set_title(title, fontsize=12, pad=3, loc="left")
        role = "Shared retrieval failure" if row.example_role == "shared_failure" else f"{bond_name(row.bond_type)} boundary"
        fig.suptitle(f"{role}  |  {row.triplet_id}  |  {row.non_dummy_atoms} non-dummy atoms", fontsize=13, y=.99)
        fig.text(.5, .045,
            f"Recall@1 successes in five seeds: randomized positives (A_gcl) {int(row.correct_retrieval_seeds_A_gcl)}/5; mixed positives (A_eqs) {int(row.correct_retrieval_seeds_A_eqs)}/5.\n"
            f"Mean topology margin: {row.mean_topology_margin_A_gcl:+.3f} and {row.mean_topology_margin_A_eqs:+.3f}, respectively.",
            ha="center", fontsize=10.5)
        fig.subplots_adjust(top=.91, bottom=.11, left=.035, right=.99, hspace=.23)
        save_figure(fig, stem)
    examples["figure_stem"] = stems
    save(examples, "selected_examples.csv")
    return examples


def write_text(recognition_summary, properties, counts, scope, aggregate, examples):
    observed = properties.loc[properties.n_records.gt(0)]
    worse = observed.loc[observed.sd_change_percent.gt(0)]
    better = observed.loc[observed.sd_change_percent.lt(0)]
    details = [f"{r.task} {bond_name(r.bond_type)}: {r.sd_change_percent:+.2f}% (n={r.n_records})" for r in worse.itertuples()]
    paragraphs = ["# Boundary-bond analysis of saved test predictions", "",
        "Execution: [CPU → local, no sbatch]. No model loading, training, inference, new confidence interval, bootstrap or hypothesis test was used.", "",
        "## Scope and interpretation", "",
        "The label is the element pair and bond order joining the two attachment neighbours in the saved alternative repeat unit. It describes the new repeat boundary, not the original boundary or a polymer family. In particular, C–C single bonds are not labelled as exclusively aliphatic. All six recognition classes and all twenty property classes are reported.", "",
        "Recognition uses 627 test triplets and the same five representation seeds for each model. Property analysis preserves seven group-OOD tasks, 4,765 task-records and 2,801 distinct periodic identities, with 17,835 saved alternative-cut views. PE-I is not added. Structures shared between tasks are not described as independent new polymers.", "",
        "For each record and bond class, population SD is calculated from the reference prediction included once plus all saved alternative-cut predictions in that class. This differs from the earlier whole-record SD over every cut type. No whole-record SD is duplicated across bond classes. Means are formed within a task and head/representation run, then averaged over three heads and five representation seeds. Raw SD remains in each task's original units. Signed percentage change is 100 × (periodic-equivalence mean SD / generic-contrastive mean SD − 1); negative means lower prediction SD and positive means higher prediction SD.", "",
        "## Results", ""]
    for r in recognition_summary.itertuples():
        paragraphs.append(f"- {bond_name(r.bond_type)}, n={r.n_triplets}: Recall@1 {r.retrieval_correct_at_1_A_gcl:.4f} → {r.retrieval_correct_at_1_A_eqs:.4f} ({r.recall_difference_percentage_points:+.2f} percentage points); topology margin {r.topology_margin_A_gcl:+.4f} → {r.topology_margin_A_eqs:+.4f}.")
    paragraphs.extend(["", f"Among {len(observed)} observed task-by-bond cells, {len(better)} have lower mean prediction SD and {len(worse)} have higher SD. {len(properties) - len(observed)} task-by-bond cells have no records and are shown explicitly, not assigned zero variability.", "",
        "Higher-SD cells: " + ("; ".join(details) if details else "none") + ".", "",
        "Differences between bond classes are descriptive: their polymers, view counts and tasks differ. A rare class with one record is an example, not evidence of a general bond-specific mechanism. Lower prediction SD is consistency across equivalent representations, not evidence of improved property accuracy. A residual recognition error is not proof of an incorrect chemical transformation.", "",
        "## Actual held-out drawings", "",
        "For each of the six recognition classes, select the triplet nearest that class's median non-dummy atom count, breaking ties by numeric triplet ID. Selection does not use model performance. The additional shared failure has Recall@1=0/5 for both methods and is chosen by the same median-size rule within shared failures. Thus the representative examples can include no improvement or failure.", "",
        "Drawings use the exact saved anchor, equivalent positive and observed negative PSMILES. The two attachment bonds and their neighbours are highlighted in each drawing. These are repeat units, not hydrogen-capped molecules. No unique atom correspondence between drawings is claimed: atom-map/cut-index metadata was not saved in the flat test table. The two-cell graph identities, rather than a drawing layout, define the original equivalence relation. No property values are attached to PI1M examples.", "",
        "## Files", "",
        "recognition_by_bond.csv and recognition_per_seed.csv contain all six groups; recognition_per_triplet_seed.csv retains paired metric rows. property_by_task_bond.csv contains all 140 task-by-bond cells, including n=0 cells. property_per_record_bond_seed_head.csv is the new SD source table; property_saved_cut_structures.csv contains labels and exact saved texts. property_by_bond_task_macro.csv gives a descriptive mean of task percentage changes, not an average of incompatible raw units. selected_examples.csv and example_per_seed_scores.csv record the drawings and scores. input_sources.csv records original file paths and selected row counts. Figures are vector PDF/SVG and PNG; si_structure_fragment.tex is ready for integration with figure paths relative to manuscript/."])
    (OUT / "conclusions.md").write_text("\n".join(paragraphs) + "\n")
    tex = [r"\subsection{Dependence on the bond at the repeat boundary}",
        r"The following descriptive analysis uses only saved test predictions. The boundary bond is labelled by the element pair of the two atoms adjacent to the attachment markers and their common terminal bond order in the alternative repeat unit. This does not assign a polymer-family label or identify a unique atom mapping onto the reference drawing.",
        r"All 627 held-out periodic-cut triplets are retained. Table~\ref{tab:boundary-recognition} reports means over the five representation seeds; no new confidence intervals or significance tests are calculated.",
        r"\begin{table}[htbp]\centering\small",
        r"\caption{Recognition by alternative boundary bond. G: generic contrastive training; P: periodic-equivalence training. Recall differences are percentage points.}\label{tab:boundary-recognition}",
        r"\begin{tabular}{lrrrrrr}\hline Bond & $n$ & Recall G & Recall P & $\Delta$Recall & Margin G & Margin P \\\hline"]
    for r in recognition_summary.itertuples():
        tex.append(f"{tex_bond(r.bond_type)} & {r.n_triplets} & {r.retrieval_correct_at_1_A_gcl:.3f} & {r.retrieval_correct_at_1_A_eqs:.3f} & {r.recall_difference_percentage_points:+.2f} & {r.topology_margin_A_gcl:+.3f} & {r.topology_margin_A_eqs:+.3f} " + r"\\")
    tex += [r"\hline\end{tabular}\end{table}",
        r"\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{../analysis/structure/figures/recognition_by_boundary_bond.pdf}",
        r"\caption{All six boundary-bond classes. Large dots show means and short ticks show the five representation seeds; these are not confidence intervals.}\end{figure}",
        r"For property predictions, the seven-task group-OOD cohort remains 4,765 task-records (2,801 distinct periodic identities), with 17,835 saved cut views. Within each record and bond class, population SD is calculated from the reference prediction once and all saved cut predictions in that class. The three head seeds and five representation seeds are averaged after the within-task record mean. Thus these bond-specific SDs are not the previously reported SD over all cut types. No different physical units are pooled.",
        f"Of the {len(observed)} observed task--bond cells, {len(better)} have lower and {len(worse)} have higher mean SD under periodic-equivalence training. Empty task--bond cells remain empty. These comparisons are descriptive because group composition and view counts differ; a one-record group cannot support a general bond-specific conclusion. Lower SD denotes consistency, not improved accuracy.",
        r"\begin{figure}[htbp]\centering\includegraphics[width=0.96\linewidth]{../analysis/structure/figures/property_sd_by_boundary_bond.pdf}",
        r"\caption{All twenty observed boundary-bond classes across seven tasks. Values are $100(\mathrm{SD}_{P}/\mathrm{SD}_{G}-1)$ using the task mean SDs; negative values mean lower SD and positive values mean higher SD. $n$ is the number of task-records contributing that bond class, not the number of independent seeds. ``No records'' cells have no estimate. A record may contribute multiple bond classes.}\end{figure}",
        r"\begin{longtable}{llrrrrr}",
        r"\caption{Absolute bond-specific mean prediction SD in each task's original units. All observed task--bond cells are included.}\label{tab:boundary-property}\\",
        r"\hline Task & Bond & Records & Views & SD G & SD P & Change (\%) \\\hline\endfirsthead",
        r"\hline Task & Bond & Records & Views & SD G & SD P & Change (\%) \\\hline\endhead"]
    for r in observed.itertuples():
        tex.append(f"{r.task} & {tex_bond(r.bond_type)} & {r.n_records} & {r.n_views} & {r.mean_sd_A_gcl:.4g} & {r.mean_sd_A_eqs:.4g} & {r.sd_change_percent:+.2f} " + r"\\")
    tex += [r"\hline\end{longtable}", r"\subsection{Drawings of held-out triplets}",
        r"One triplet per boundary-bond class is selected by proximity to the class median non-dummy atom count, with ties resolved by numeric triplet ID; model scores are not used for this choice. A shared retrieval failure is additionally selected by the same size rule among triplets with zero Recall@1 successes in all five seeds for both methods. Exact saved PSMILES are drawn with attachment bonds and neighbours highlighted; no unique cross-drawing atom map is asserted. The right-hand structures are observed topology negatives, not generated property measurements."]
    for r in examples.itertuples():
        role = "Shared retrieval failure" if r.example_role == "shared_failure" else f"{tex_bond(r.bond_type)} representative"
        tex += [r"\begin{figure}[htbp]\centering", f"\\includegraphics[width=\\linewidth]{{../analysis/structure/figures/{r.figure_stem}.pdf}}",
            f"\\caption{{{role}, {r.triplet_id}. Anchor {r.anchor_sample_id}; observed negative {r.negative_sample_id}. Repeat units retain their attachment markers. Scores printed below the drawings use the five saved representation seeds.}}\\end{{figure}}"]
    (OUT / "si_structure_fragment.tex").write_text("\n".join(tex) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    relations, records, rec_summary, sources = recognition()
    prop, counts, scope, aggregate, prop_sources = property_analysis()
    examples = example_figures(relations, records)
    save(pd.DataFrame(sources + prop_sources), "input_sources.csv")
    write_text(rec_summary, prop, counts, scope, aggregate, examples)
    print("Recognition groups:\n" + rec_summary.to_string(index=False), flush=True)
    print("Property higher-SD cells:\n" + prop.loc[prop.sd_change_percent.gt(0)].to_string(index=False), flush=True)
    print("Examples:\n" + examples[["triplet_id", "bond_type", "non_dummy_atoms", "example_role"]].to_string(index=False), flush=True)
    print(f"Complete: {OUT}", flush=True)


if __name__ == "__main__":
    main()
