#!/usr/bin/env python3
"""Descriptive chemical partitions of the saved 455-record EGB bridge.

Read saved structures and predictions only. No fitting, inference, resampling,
new intervals or hypothesis tests. Outputs are confined to new/analysis/egb.
Run with the PECP .conda/env/bin/python (RDKit 2023.09.6).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


NEW = Path(__file__).resolve().parents[1]
PROJECT = NEW.parents[1]
OUTPUT = NEW / "analysis/egb"
SOURCE = PROJECT / "results/statistics/draft_closure/property_bridge"
SEEDS = (42, 123, 777, 2025, 2026)
HEADS = (11, 22, 33)
METHODS = ("A_eqs", "A_gcl")
KEYS = ["task", "protocol", "fold", "sample_id"]
FIT_KEYS = [*KEYS, "representation_seed", "head_seed"]
METRICS = ("reference_rmse", "periodic_cut_prediction_sd", "traversal_prediction_sd")
FACTORS = {
    "aromatic_backbone": ("Absent", "Present", "Unclassified"),
    "reference_window_rotors": ("0", "1-2", ">=3", "Unclassified"),
    "evaluated_cut_views": (*map(str, range(1, 9)), "9 (capped)", "Unclassified"),
}


def backbone_atoms(molecule: Chem.Mol) -> set[int]:
    """Union of all simple paths between the two attachment neighbours.

    The block-cut tree has a unique path. Every vertex of a biconnected block
    along that path lies on at least one such simple path. Pendant blocks are
    excluded, including pendant aromatic rings attached at one articulation.
    """
    dummies = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(dummies) != 2 or any(molecule.GetAtomWithIdx(i).GetDegree() != 1 for i in dummies):
        raise ValueError("expected two terminal attachment markers")
    endpoints = [molecule.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() for i in dummies]
    if endpoints[0] == endpoints[1]:
        raise ValueError("attachment neighbours must differ")
    graph = nx.Graph()
    graph.add_nodes_from(atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() != 0)
    graph.add_edges_from((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds()
                         if bond.GetBeginAtomIdx() not in dummies and bond.GetEndAtomIdx() not in dummies)
    if not nx.is_connected(graph):
        raise ValueError("repeat core is not connected")
    blocks = list(nx.biconnected_components(graph))
    articulations = set(nx.articulation_points(graph))
    tree = nx.Graph()
    for index, block in enumerate(blocks):
        node = ("block", index)
        tree.add_node(node)
        for atom in block & articulations:
            tree.add_edge(node, ("atom", atom))

    def locate(atom: int) -> tuple[str, int]:
        if atom in articulations:
            return ("atom", atom)
        return next(("block", i) for i, block in enumerate(blocks) if atom in block)

    result = set(endpoints)
    for kind, index in nx.shortest_path(tree, locate(endpoints[0]), locate(endpoints[1])):
        result.update(blocks[index] if kind == "block" else [index])
    return result


def self_checks() -> None:
    # The pendant phenyl must not be classified as a backbone aromatic ring;
    # both paths through a backbone phenyl must be retained.
    for text, aromatic in (("*CCC*", False), ("*CC(c1ccccc1)C*", False),
                           ("*Cc1ccc(C*)cc1", True)):
        molecule = Chem.MolFromSmiles(text)
        selected = backbone_atoms(molecule)
        assert any(molecule.GetAtomWithIdx(i).GetIsAromatic() for i in selected) == aromatic
        endpoints = [a.GetNeighbors()[0].GetIdx() for a in molecule.GetAtoms() if a.GetAtomicNum() == 0]
        graph = nx.Graph([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molecule.GetBonds()])
        graph.remove_nodes_from(a.GetIdx() for a in molecule.GetAtoms() if a.GetAtomicNum() == 0)
        explicit = set().union(*map(set, nx.all_simple_paths(graph, *endpoints)))
        assert selected == explicit


def load_records(manifest: pd.DataFrame) -> pd.DataFrame:
    cohort = pd.read_csv(SOURCE / "cohort.csv")
    cohort = cohort.loc[cohort.task.eq("EGB")].copy()
    assert len(cohort) == 455 and cohort.group_id.nunique() == 455
    assert not cohort[KEYS].duplicated().any()
    dataset_path = Path(manifest.dataset.unique().item())
    dataset = pd.read_parquet(dataset_path, columns=[
        "sample_id", "source_row_index", "raw_text", "structure_only_text", "label", "group_id", "fold"])
    dataset = dataset.rename(columns={"group_id": "source_group_id", "fold": "source_fold"})
    records = cohort.merge(dataset, on="sample_id", how="left", validate="one_to_one", indicator=True)
    assert records._merge.eq("both").all()
    assert records.group_id.eq(records.source_group_id).all()
    assert records.fold.eq(records.source_fold).all()
    records = records.drop(columns="_merge")
    scope = pd.read_parquet(Path(manifest.scope_rows.unique().item()))
    records = records.merge(scope, on="sample_id", how="left", validate="one_to_one", indicator=True)
    assert records._merge.eq("both").all()
    assert records.structural_fidelity_eligible.all()
    assert records.periodic_cut_views.between(1, 9).all()
    assert records.traversal_views.ge(1).all()
    records = records.drop(columns="_merge")
    descriptors = []
    for row in records.itertuples(index=False):
        result = {"sample_id": row.sample_id, "aromatic_backbone": "Unclassified",
                  "reference_window_rotors": "Unclassified", "descriptor_status": "ok",
                  "backbone_atom_count": np.nan, "backbone_aromatic_atom_count": np.nan,
                  "pendant_aromatic_atom_count": np.nan, "strict_rotatable_bond_count": np.nan}
        molecule = Chem.MolFromSmiles(row.structure_only_text)
        if molecule is None:
            result["descriptor_status"] = "RDKit parse failure"
        else:
            try:
                backbone = backbone_atoms(molecule)
                aromatic = {a.GetIdx() for a in molecule.GetAtoms() if a.GetIsAromatic()}
                result.update(backbone_atom_count=len(backbone),
                              backbone_aromatic_atom_count=len(backbone & aromatic),
                              pendant_aromatic_atom_count=len(aromatic - backbone),
                              aromatic_backbone="Present" if backbone & aromatic else "Absent")
            except (ValueError, StopIteration, nx.NetworkXException) as exc:
                result["descriptor_status"] = f"backbone: {exc}"
            try:
                count = rdMolDescriptors.CalcNumRotatableBonds(
                    molecule, rdMolDescriptors.NumRotatableBondsOptions.Strict)
                result.update(strict_rotatable_bond_count=count,
                              reference_window_rotors="0" if count == 0 else "1-2" if count <= 2 else ">=3")
            except (ValueError, RuntimeError) as exc:
                result["descriptor_status"] += f"; rotor: {exc}"
        descriptors.append(result)
    records = records.merge(pd.DataFrame(descriptors), on="sample_id", validate="one_to_one")
    records["evaluated_cut_views"] = records.periodic_cut_views.map(
        lambda value: "9 (capped)" if value == 9 else str(int(value)))
    records["rdkit_version"] = rdkit.__version__
    return records.sort_values(KEYS).reset_index(drop=True)


def load_paired_predictions(manifest: pd.DataFrame, records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    blocks, sources = [], []
    columns = [*FIT_KEYS, "group_id", "y_true", "reference_y_pred", "view_family", "split",
               "property_prediction_std", "n_equivalent_views", "n_predictions", "method"]
    for row in manifest.itertuples(index=False):
        for head in HEADS:
            path = Path(row.output_root) / f"head-seed-{head}/equivalent_view_within_record.parquet"
            frame = pd.read_parquet(path, columns=columns)
            frame = frame.loc[frame.split.eq("test")].copy()
            frame = frame.merge(records[KEYS], on=KEYS, how="inner", validate="many_to_one")
            assert frame.method.eq(row.arm).all() and frame.head_seed.eq(head).all()
            assert frame.representation_seed.eq(row.representation_seed).all()
            sources.append({"method": row.arm, "representation_seed": row.representation_seed,
                            "head_seed": head, "fold": row.fold, "selected_family_rows": len(frame),
                            "path": str(path)})
            cut = frame.loc[frame.view_family.eq("periodic_cut")].drop(columns=["view_family", "split"])
            traversal = frame.loc[frame.view_family.eq("traversal"), [
                *FIT_KEYS, "reference_y_pred", "y_true", "property_prediction_std", "n_equivalent_views"]]
            cell = cut.merge(traversal, on=FIT_KEYS, how="outer", validate="one_to_one",
                             suffixes=("_cut", "_traversal"), indicator=True)
            assert cell._merge.eq("both").all()
            assert np.allclose(cell.reference_y_pred_cut, cell.reference_y_pred_traversal, atol=0, rtol=0)
            assert np.allclose(cell.y_true_cut, cell.y_true_traversal, atol=0, rtol=0)
            assert cell.n_predictions.eq(cell.n_equivalent_views_cut + 1).all()
            cell = cell.rename(columns={"reference_y_pred_cut": "reference_y_pred", "y_true_cut": "y_true",
                                        "property_prediction_std_cut": "periodic_cut_prediction_sd",
                                        "property_prediction_std_traversal": "traversal_prediction_sd"})
            cell["squared_error"] = np.square(cell.reference_y_pred - cell.y_true)
            blocks.append(cell.drop(columns=["_merge", "reference_y_pred_traversal", "y_true_traversal"]))
    combined = pd.concat(blocks, ignore_index=True)
    pairs = combined.loc[combined.method.eq("A_eqs")].merge(
        combined.loc[combined.method.eq("A_gcl")], on=FIT_KEYS, how="outer", validate="one_to_one",
        suffixes=("_A_eqs", "_A_gcl"), indicator=True)
    assert pairs._merge.eq("both").all()
    assert len(pairs) == 455 * 5 * 3
    assert pairs.groupby(KEYS).size().eq(15).all()
    for key in ("group_id", "y_true", "n_equivalent_views_cut", "n_equivalent_views_traversal"):
        assert pairs[f"{key}_A_eqs"].eq(pairs[f"{key}_A_gcl"]).all()
    pairs = pairs.drop(columns="_merge").merge(
        records[[*KEYS, "group_id", "label", "periodic_cut_views", "traversal_views", *FACTORS]],
        on=KEYS, how="left", validate="many_to_one")
    assert pairs.group_id.eq(pairs.group_id_A_eqs).all()
    assert np.allclose(pairs.label, pairs.y_true_A_eqs, atol=0, rtol=0)
    assert pairs.periodic_cut_views.eq(pairs.n_equivalent_views_cut_A_eqs).all()
    assert pairs.traversal_views.eq(pairs.n_equivalent_views_traversal_A_eqs).all()
    return pairs.sort_values(FIT_KEYS).reset_index(drop=True), pd.DataFrame(sources)


def summarize(records: pd.DataFrame, paired: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fits, groups = [], []
    partitions = [("whole_cohort", "All", records)]
    partitions.extend((factor, category, records.loc[records[factor].eq(category)])
                      for factor, categories in FACTORS.items() for category in categories)
    for factor, category, selected in partitions:
        sample_ids = set(selected.sample_id)
        values = paired.loc[paired.sample_id.isin(sample_ids)]
        n_records, n_groups = len(selected), selected.group_id.nunique()
        for metric in METRICS:
            effect_by_rep, candidate_by_fit, baseline_by_fit = [], [], []
            for rep in SEEDS:
                effect_by_head = []
                for head in HEADS:
                    cell = values.loc[values.representation_seed.eq(rep) & values.head_seed.eq(head)]
                    assert len(cell) == n_records
                    measures = []
                    for method in METHODS:
                        column = "squared_error" if metric == "reference_rmse" else metric
                        value = float(cell[f"{column}_{method}"].mean()) if n_records else np.nan
                        measures.append(np.sqrt(value) if metric == "reference_rmse" else value)
                    candidate, baseline = measures
                    log_ratio = np.log(candidate / baseline) if candidate > 0 and baseline > 0 else np.nan
                    effect_by_head.append(log_ratio)
                    candidate_by_fit.append(candidate)
                    baseline_by_fit.append(baseline)
                    fits.append({"factor": factor, "category": category, "metric": metric,
                                 "representation_seed": rep, "head_seed": head, "n_records": n_records,
                                 "n_structure_groups": n_groups, "candidate_value": candidate,
                                 "baseline_value": baseline, "paired_log_ratio": log_ratio})
                effect_by_rep.append(np.mean(effect_by_head))
            estimate = float(np.mean(effect_by_rep))
            groups.append({"factor": factor, "category": category, "metric": metric,
                           "n_records": n_records, "n_structure_groups": n_groups,
                           "n_representation_seeds": len(SEEDS) if n_records else 0,
                           "n_head_seeds": len(HEADS) if n_records else 0,
                           "n_paired_fits": len(SEEDS) * len(HEADS) if n_records else 0,
                           "candidate": "A_eqs", "baseline": "A_gcl",
                           "candidate_value": np.mean(candidate_by_fit),
                           "baseline_value": np.mean(baseline_by_fit),
                           "paired_log_ratio": estimate, "percent_change": 100 * np.expm1(estimate),
                           "status": "empty" if not n_records else "descriptive_only"})
    return pd.DataFrame(groups), pd.DataFrame(fits)


def verify_original(groups: pd.DataFrame) -> pd.DataFrame:
    saved = pd.read_csv(SOURCE / "plot_data.csv")
    saved = saved.loc[saved.task.eq("EGB"), ["metric", "candidate_value", "baseline_value", "estimate", "plot_estimate"]]
    current = groups.loc[groups.factor.eq("whole_cohort")]
    check = current.merge(saved, on="metric", validate="one_to_one", suffixes=("_recomputed", "_saved"))
    for new, old in (("candidate_value_recomputed", "candidate_value_saved"),
                     ("baseline_value_recomputed", "baseline_value_saved"),
                     ("paired_log_ratio", "estimate"), ("percent_change", "plot_estimate")):
        check[f"difference_{new}"] = check[new] - check[old]
        assert np.allclose(check[new], check[old], rtol=0, atol=1e-10), (new, old)
    check["reproduced"] = True
    return check


def make_figure(groups: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.8, 7.8))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 2.1])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
    styles = [("reference_rmse", "Reference RMSE", "#2374AB", "o"),
              ("periodic_cut_prediction_sd", "Cut SD", "#D55E00", "s"),
              ("traversal_prediction_sd", "Traversal SD", "#008875", "^")]
    titles = ["A  Aromatic backbone", "B  Reference-window rotors", "C  Evaluated cut views"]
    finite = groups.loc[~groups.factor.eq("whole_cohort"), "percent_change"].dropna()
    lower, upper = min(-5, finite.min() - 4), max(5, finite.max() + 4)
    for axis, (factor, categories), title in zip(axes, FACTORS.items(), titles):
        cell = groups.loc[groups.factor.eq(factor)]
        labels = []
        for index, category in enumerate(categories):
            row = cell.loc[cell.category.eq(category)]
            count = int(row.n_records.iloc[0])
            display = category.replace(">=", "≥")
            labels.append(f"{display}  (n={count})")
            if count == 0:
                axis.text(0.97, index, "NA", transform=axis.get_yaxis_transform(),
                          ha="right", va="center", color="0.6", fontsize=8)
            for offset, (metric, label, color, marker) in zip((-0.22, 0, 0.22), styles):
                value = row.loc[row.metric.eq(metric), "percent_change"].iloc[0]
                if np.isfinite(value):
                    axis.scatter(value, index + offset, s=32, marker=marker, color=color,
                                 label=label if factor == "aromatic_backbone" and index == 0 else None, zorder=3)
        axis.axvline(0, color="0.5", lw=0.8, zorder=1)
        axis.set_yticks(range(len(categories)), labels)
        axis.set_ylim(len(categories) - 0.5, -0.6)
        axis.set_xlim(lower, upper)
        axis.grid(axis="x", alpha=0.15)
        axis.set_title(title, loc="left", fontsize=10, fontweight="bold")
        axis.set_xlabel("Paired relative change (%)")
        axis.tick_params(axis="y", length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.55, 0.955), ncol=3, frameon=False)
    fig.suptitle("EGB: fixed 455-record cohort; five representation seeds × three heads", fontsize=10, y=0.988)
    fig.text(0.5, 0.015, "Negative = lower error or variation. Descriptive points only; no new intervals or tests.\n"
             "Rotor counts refer to the standardized repeat window. Nine evaluated cuts is a capped category.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=0.25, right=0.98, bottom=0.13, top=0.89, wspace=1.05, hspace=0.52)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUTPUT / f"egb_subgroups.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def text_outputs(records: pd.DataFrame, groups: pd.DataFrame, checks: pd.DataFrame) -> None:
    def value(factor: str, category: str, metric: str = "reference_rmse") -> float:
        return float(groups.loc[groups.factor.eq(factor) & groups.category.eq(category) & groups.metric.eq(metric),
                                "percent_change"].iloc[0])

    def count(factor: str, category: str) -> int:
        return int(groups.loc[groups.factor.eq(factor) & groups.category.eq(category), "n_records"].iloc[0])

    def signed(number: float) -> str:
        return f"{number:+.2f}"

    aromatic = "; ".join(f"{c.lower()}: n={count('aromatic_backbone', c)}, RMSE {signed(value('aromatic_backbone', c))}%"
                          for c in ("Absent", "Present"))
    rotors = "; ".join(f"{c} rotors: n={count('reference_window_rotors', c)}, RMSE {signed(value('reference_window_rotors', c))}%"
                        for c in ("0", "1-2", ">=3"))
    cuts = "; ".join(f"{c}: n={count('evaluated_cut_views', c)}, RMSE {signed(value('evaluated_cut_views', c))}%"
                      for c in FACTORS["evaluated_cut_views"] if count("evaluated_cut_views", c))
    whole = ", ".join(f"{metric}: {signed(value('whole_cohort', 'All', metric))}%" for metric in METRICS)
    report = f"""# EGB descriptive chemical partitions

Execution path: [CPU → local, no sbatch]. No fitting, model inference, resampling, new confidence intervals or hypothesis tests.

The original 455 records and 455 saved structure groups are retained. Every record has both methods, five representation seeds (42, 123, 777, 2025, 2026), three head seeds (11, 22, 33), and both saved view families. RDKit version: {rdkit.__version__}. Descriptor failures: {int(records.descriptor_status.ne('ok').sum())}.

## Result and interpretation (English)

Whole-cohort reproduction: {whole}. All three original absolute metrics and paired log-ratio points reproduce within 1e-10; original EGB intervals are not recalculated or replaced.

Aromatic backbone {aromatic}.

Reference-repeat-window descriptor: {rotors}.

Evaluated non-reference cut views: {cuts}.

The reference-RMSE point reduction is present in both aromatic-backbone classes, with similar cut-SD changes; it is not confined to aromatic backbones. By reference-window rotor count, cut-SD changes are {signed(value('reference_window_rotors', '0', 'periodic_cut_prediction_sd'))}%, {signed(value('reference_window_rotors', '1-2', 'periodic_cut_prediction_sd'))}% and {signed(value('reference_window_rotors', '>=3', 'periodic_cut_prediction_sd'))}% for 0, 1–2 and ≥3, respectively. The zero-rotor category contains only 11 records. This variation in cut sensitivity is descriptive and does not identify flexibility as its cause.

The cut-count categories do not show a uniform or monotonic reference-error benefit. At six, eight and capped-nine views, reference RMSE increases by {signed(value('evaluated_cut_views', '6'))}%, {signed(value('evaluated_cut_views', '8'))}% and {signed(value('evaluated_cut_views', '9 (capped)'))}%, respectively, even though cut SD decreases in each category; their sample sizes are 9, 9 and 21. These adverse categories are retained alongside the favourable ones. Thus smaller variation under changed repeat windows does not by itself ensure lower error against the reference labels.

These partitions localize the existing EGB point estimate; they do not establish subgroup significance or a chemical mechanism. Each factor is examined separately, so aromaticity, rotor count, repeat size and number of retained cuts may covary. Counts for every category, including empty/unclassified categories, and all three response metrics are reported in group_means.csv and the figure. Sparse categories remain visible and should not determine a chemical conclusion. The number of retained cut views is an input-coverage descriptor, not a measured material property.

## 结果解释（中文）

固定使用原有 455 条记录、455 个结构组与每条记录的 5×3 个配对拟合结果。整体参考输入 RMSE 的配对相对变化为 {value('whole_cohort', 'All'):.2f}%，与原始 −3.97% 点估计一致；不改写原有区间，也不新增区间或显著性检验。

芳香主链分组（无／有）分别为 n={count('aromatic_backbone', 'Absent')}／{count('aromatic_backbone', 'Present')}，RMSE 变化 {signed(value('aromatic_backbone', 'Absent'))}%／{signed(value('aromatic_backbone', 'Present'))}%。参考重复单元窗口中的严格可旋转键计数分为 0、1–2、≥3 三组，对应 RMSE 变化 {signed(value('reference_window_rotors', '0'))}%、{signed(value('reference_window_rotors', '1-2'))}%、{signed(value('reference_window_rotors', '>=3'))}%。这里的可旋转键计数不是聚合物链的内禀柔性；保留的等价切割视图数也不是所有化学可行切割位置的总数，9 表示达到保存上限。

RMSE 的点估计改善并非只出现在芳香主链组；两类芳香主链分组的 cut SD 变化也相近。按可旋转键分组，0、1–2、≥3 三组的 cut SD 变化分别为 {signed(value('reference_window_rotors', '0', 'periodic_cut_prediction_sd'))}%、{signed(value('reference_window_rotors', '1-2', 'periodic_cut_prediction_sd'))}%、{signed(value('reference_window_rotors', '>=3', 'periodic_cut_prediction_sd'))}%，但零可旋转键组仅有 11 条记录。不能据此认定链柔性是变化原因。

切割视图数量与参考误差改善之间并无统一或单调关系：6、8、9（封顶）组的 RMSE 分别增加 {value('evaluated_cut_views', '6'):.2f}%、{value('evaluated_cut_views', '8'):.2f}%、{value('evaluated_cut_views', '9 (capped)'):.2f}%，同时三组的 cut SD 均降低；对应样本数仅为 9、9、21。这些不利结果与有利组一并保留，说明切割稳定性改善不等同于参考标签误差下降。

三个因素分别描述，不作交叉筛选。全部分组（包括空组与无法分类组）均保留；记录数少的组不能支撑化学机制结论。该分析用于说明现有 EGB 效应在不同结构描述符分组中的分布，不能证明芳香性或柔性导致性能变化。

## Definitions and aggregation

- Aromatic backbone: union of all simple paths between the two terminal attachment-neighbour atoms, obtained using the biconnected block-cut tree of the attachment-free graph. Any aromatic atom in this union marks presence. Pendant aromatic atoms are recorded separately. No unique-shortest-path shortcut is used.
- Rotors: RDKit CalcNumRotatableBonds with NumRotatableBondsOptions.Strict on the standardized starred reference repeat window, not a closed periodic graph. Terminal dummy bonds are not rotors. Categories are fixed at 0, 1–2 and ≥3. Exact counts are retained. The descriptor is representation-window dependent and is not intrinsic chain flexibility.
- Cuts: saved periodic_cut_views, matched to n_equivalent_views in every saved prediction. These are unique retained non-reference views, not exhaustive cut positions. The generator returns at most ten views including reference, leaving at most nine alternatives. No zero-cut records are added to the original bridge.
- For each subgroup, method, representation seed and head, pool held-out records across all five folds. Calculate reference RMSE from the mean squared error of those records, and each view-SD endpoint as its record-equal mean. Compute log(A_eqs/A_gcl), average over heads within representation then over representations, and report 100×(exp(mean log ratio)−1). Reported absolute endpoints are arithmetic means of the 15 fit-level endpoints. Subgroup percentage changes are not expected to average to the whole-cohort percentage.
- The reference input is never replaced with the mean prediction over transformed views. Saved within-record SD includes the reference once. No records are removed based on prediction values. Saved structure groups and folds are preserved.

## Files and reproduction

Run from the project root: `.conda/env/bin/python ChemComm/new/scripts/analyze_egb.py`.

`records.csv`: exact cohort, source rows/structures/labels, saved scope counts and chemical descriptors.
`paired_record_metrics.csv`: all 6,825 paired record×representation×head rows.
`per_seed_head_group_metrics.csv`: all fixed groups × 15 paired fits × three metrics, including NA rows for empty groups.
`group_means.csv`: complete subgroup point summaries with sample counts.
`global_reproduction.csv`: original-versus-recomputed whole-cohort endpoints and point estimates.
`prediction_sources.csv`: the 150 saved prediction inputs used.
`egb_subgroups.pdf/.svg/.png`: descriptive figure.
`si_fragment.tex`: integration-ready methods, numerical table and figure caption; the parent manuscript build should inline it and copy the figure to its final figure directory.

Primary descriptor documentation: https://rdkit.org/docs/source/rdkit.Chem.rdMolDescriptors.html
"""
    (OUTPUT / "interpretation.md").write_text(report, encoding="utf-8")
    table_rows = []
    for factor, categories in (("whole_cohort", ("All",)), *FACTORS.items()):
        for category in categories:
            display_factor = {"whole_cohort": "Whole cohort", "aromatic_backbone": "Aromatic backbone",
                              "reference_window_rotors": "Reference-window rotors", "evaluated_cut_views": "Evaluated cut views"}[factor]
            display_category = category.replace(">=", "$\\geq$").replace("1-2", "1--2")
            fields = [display_factor, display_category, str(count(factor, category))]
            fields += [signed(value(factor, category, metric)) if np.isfinite(value(factor, category, metric)) else "NA"
                       for metric in METRICS]
            table_rows.append(" & ".join(fields) + r" \\")
    fragment = r"""\subsection{Descriptive chemical partitions of the EGB subset}
\label{sec:egb-chemical-partitions}
The fixed EGB bridge contains 455 records and 455 saved structure groups.
We partitioned these records separately by aromatic-backbone presence, strict
reference-window rotatable-bond count, and number of saved non-reference cut
views. The backbone is the union of all simple paths between the two attachment
neighbours, recovered through the graph's biconnected block-cut tree; pendant
aromatic rings are excluded. Rotatable bonds were counted using RDKit
2023.09.6, \texttt{NumRotatableBondsOptions.Strict}, on the standardized starred
reference window. This is not an intrinsic chain-flexibility measurement.
The cut count describes unique evaluated views, not exhaustive chemical cut
positions; nine is the saved cap because the ten-view limit includes reference.

Each subgroup retains the original five representation seeds and three head
seeds, paired between A\textsubscript{eqs} and A\textsubscript{gcl}.
For each fit, records are pooled across held-out folds before calculating RMSE;
cut and traversal SD are record-equal means of saved within-record SDs, each of
which includes the reference prediction once. Paired log ratios are averaged
over heads within representation and then representations. The table reports
$100[\exp(\overline{\log(A_{\rm eqs}/A_{\rm gcl})})-1]$.
All predefined groups are retained, including empty/unclassified categories.
No new confidence intervals, resampling or hypothesis tests are introduced.
The whole-cohort point estimates reproduce the saved values, including the
$-3.97\%$ EGB reference-RMSE result; its existing interval is not replaced.
These one-factor descriptions do not identify a causal chemical mechanism:
the descriptors can covary, and sparse categories remain descriptive.

\begin{table}[htbp]
\centering\small
\caption{Descriptive EGB chemical partitions. Entries are paired relative
changes (\%); negative means lower error or variation. $n$ counts records
(equal to saved structure groups here). NA marks an empty category, not zero
effect. No subgroup interval or significance claim is made.}
\label{tab:egb-chemical-partitions}
\begin{tabular}{llrrrr}
\hline
Factor & Category & $n$ & Reference RMSE & Cut SD & Traversal SD \\
\hline
""" + "\n".join(table_rows) + r"""
\hline
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{figures/egb_subgroups.pdf}
\caption{Descriptive EGB partitions by (a) aromatic backbone, (b) strict
reference-window rotor count and (c) evaluated non-reference cut views.
All points use the same 455-record cohort, five representation seeds and three
head seeds; subgroup sizes are shown. Negative changes mean lower error or
variation. All groups are displayed, including NA for empty groups. Nine cuts
is a capped category. Points carry no newly calculated intervals or tests.}
\label{fig:egb-chemical-partitions}
\end{figure}
"""
    results_paragraph = rf"""The reference-RMSE point changes are {value('aromatic_backbone', 'Absent'):.2f}\%
without an aromatic backbone ($n=199$) and {value('aromatic_backbone', 'Present'):.2f}\%
with one ($n=256$); the local benefit is not restricted to aromatic backbones.
Cut-SD changes for 0, 1--2 and $\geq3$ reference-window rotors are
{value('reference_window_rotors', '0', 'periodic_cut_prediction_sd'):+.2f}\%,
{value('reference_window_rotors', '1-2', 'periodic_cut_prediction_sd'):+.2f}\% and
{value('reference_window_rotors', '>=3', 'periodic_cut_prediction_sd'):+.2f}\%, respectively;
the zero-rotor group has only 11 records. The cut-count partition has no uniform
or monotonic reference-error benefit. Six, eight and capped-nine views give
RMSE changes of {value('evaluated_cut_views', '6'):+.2f}\%,
{value('evaluated_cut_views', '8'):+.2f}\% and {value('evaluated_cut_views', '9 (capped)'):+.2f}\%
($n=9,9,21$), despite lower cut SD. These adverse categories are retained.
Reduced cut sensitivity therefore does not by itself ensure lower reference
error, and these small descriptive groups do not establish a mechanism.

"""
    fragment = fragment.replace(r"\begin{table}", results_paragraph + r"\begin{table}", 1)
    (OUTPUT / "si_fragment.tex").write_text(fragment, encoding="utf-8")
    summary = {"execution_path": "[CPU → local, no sbatch]", "status": "complete",
               "n_records": len(records), "n_structure_groups": int(records.group_id.nunique()),
               "representation_seeds": SEEDS, "head_seeds": HEADS,
               "rdkit_version": rdkit.__version__, "networkx_version": nx.__version__,
               "descriptor_failures": int(records.descriptor_status.ne("ok").sum()),
               "global_points_reproduced": bool(checks.reproduced.all()),
               "new_intervals": False, "new_tests": False, "model_inference": False,
               "cohort_source": str(SOURCE / "cohort.csv"),
               "scope": "Three separate descriptive partitions of the existing EGB bridge; no causal mechanism claim"}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    if rdkit.__version__ != "2023.09.6":
        raise RuntimeError(f"Use the project environment with RDKit 2023.09.6, found {rdkit.__version__}")
    self_checks()
    manifest = pd.read_csv(PROJECT / "runs/manifests/property_views/property_view_prediction_manifest.tsv", sep="\t")
    manifest = manifest.loc[manifest.arm.isin(METHODS) & manifest.representation_seed.isin(SEEDS)
                            & manifest.task.eq("EGB") & manifest.protocol.eq("group_ood")
                            & manifest.input_view.eq("structure_only") & manifest.label_fraction.eq(1.0)
                            & manifest.subsample_id.eq(0)].copy()
    assert len(manifest) == 50
    records = load_records(manifest)
    paired, sources = load_paired_predictions(manifest, records)
    groups, fits = summarize(records, paired)
    checks = verify_original(groups)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, frame in (("records.csv", records), ("paired_record_metrics.csv", paired),
                            ("prediction_sources.csv", sources), ("group_means.csv", groups),
                            ("per_seed_head_group_metrics.csv", fits), ("global_reproduction.csv", checks)):
        frame.to_csv(OUTPUT / filename, index=False, float_format="%.15g")
    make_figure(groups)
    text_outputs(records, groups, checks)
    print(groups[["factor", "category", "metric", "n_records", "percent_change"]].to_string(index=False))
    print(f"Completed: {len(records)} records; {len(paired)} paired fit-record rows; {len(sources)} prediction files.")
    print(f"Outputs: {OUTPUT}")


if __name__ == "__main__":
    main()
