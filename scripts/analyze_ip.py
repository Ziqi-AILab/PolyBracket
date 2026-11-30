#!/usr/bin/env python3
"""Describe existing IP fits and original monomer families; never fit a model."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[3]
NEW = HERE.parents[1]
OUT = NEW / "analysis/ip"
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

METHODS = ["A0", "B0", "A_eqs", "A_gcl"]
FRACTIONS = [0.05, 0.25, 1.0]
SEEDS = [42, 123, 777, 2025, 2026]
HEADS = [11, 22, 33]
LABELS = {"A0": "A0", "B0": "B0", "A_eqs": "A-eqs", "A_gcl": "A-gcl"}
COLORS = {"A0": "#527CA5", "B0": "#B59A62", "A_eqs": "#168A86", "A_gcl": "#8A86AA"}
MARKERS = {"A0": "^", "B0": "s", "A_eqs": "o", "A_gcl": "D"}


def save_csv(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(OUT / name, index=False, float_format="%.17g")


def nested_means(frame: pd.DataFrame, conditions: list[str], column: str = "value") -> pd.DataFrame:
    """Heads -> representation means -> fixed subset means, with equal weights."""
    by_rep = frame.groupby(conditions + ["subsample_id", "representation_seed"], as_index=False)[column].mean()
    by_subset = by_rep.groupby(conditions + ["subsample_id"], as_index=False)[column].mean()
    return by_subset.groupby(conditions, as_index=False)[column].mean()


def family_sources(shared: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    standardized = shared / "standardized/v1/aldeghi_vipea/vipea.parquet"
    raw_root = shared / "raw/aldeghi_vipea/datasets/vipea"
    records = pd.read_parquet(standardized)
    raw = pd.read_csv(raw_root / "dataset.csv").reset_index(names="source_row_index")
    joined = records.merge(raw, on="source_row_index", validate="one_to_one")
    original_family = joined.poly_id.str.split("_").str[0].astype(int)
    assert len(joined) == 42966
    assert np.array_equal(joined.cv9_test_fold.to_numpy(), original_family.to_numpy())
    assert np.array_equal(joined.ip_ev.to_numpy(), joined["IP vs SHE (eV)"].to_numpy())
    joined["family_id"] = "family_" + joined.cv9_test_fold.astype(str)
    joined["monoA_index"] = original_family
    joined["monoB_index"] = joined.poly_id.str.split("_").str[1].astype(int)
    roles = pd.read_parquet(PROJECT / "data/splits/aldeghi_family_ood.parquet")
    tests = roles.loc[roles.split.eq("test")]
    identities = []
    acids = pd.read_csv(raw_root / "acids.csv").iloc[:, 0]
    for family, group in joined.groupby("cv9_test_fold", sort=True):
        test = tests.loc[tests.fold.eq(family)]
        assert group.monoA.nunique() == 1 and group.monoA.iloc[0] == acids.iloc[int(family)]
        assert set(test.sample_id) == set(group.sample_id)
        components = {str(values[0]) for values in group.component_psmiles}
        assert len(components) == 1
        identities.append({
            "family_id": f"family_{family}", "fold": int(family),
            "original_monoA_index": int(family),
            "monoA_source_smiles": group.monoA.iloc[0],
            "monoA_component_psmiles": next(iter(components)),
            "test_records": len(test),
            "canonical_monomer_pair_groups": test.monomer_pair_group_id.nunique(),
            "original_poly_id_count": group.poly_id.nunique(),
            "original_monoB_count": group.monoB.nunique(),
            "target": "IP vs SHE (eV)",
        })
    save_csv(joined[["sample_id", "source_row_index", "family_id", "monoA_index", "monoB_index", "poly_id", "monomer_pair_group_id", "ip_ev"]], "ip_record_family_map.csv")
    identity = pd.DataFrame(identities)
    save_csv(identity, "ip_family_identity.csv")
    role_counts = roles.groupby(["fold", "split"], as_index=False).agg(
        records=("sample_id", "size"), canonical_monomer_pair_groups=("monomer_pair_group_id", "nunique"))
    save_csv(role_counts, "ip_original_split_counts.csv")
    return identity, joined, roles


def draw_structures(identity: pd.DataFrame, svg_python: str) -> None:
    molecules = []
    for row in identity.itertuples():
        mol = Chem.MolFromSmiles(row.monoA_component_psmiles)
        if mol is None:
            raise ValueError(f"Cannot parse {row.family_id}")
        # Atom-map numerals are bookkeeping; keep the real attachment stars.
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        rdDepictor.Compute2DCoords(mol)
        molecules.append(mol)
        for vector in [True, False]:
            drawer = rdMolDraw2D.MolDraw2DSVG(400, 310) if vector else rdMolDraw2D.MolDraw2DCairo(800, 620)
            drawer.drawOptions().legendFontSize = 20 if vector else 40
            drawer.drawOptions().padding = 0.12
            drawer.drawOptions().updateAtomPalette({9: (0.08, 0.46, 0.46), 16: (0.55, 0.40, 0.10)})
            drawer.DrawMolecule(mol, legend=f"Family {row.fold}")
            drawer.FinishDrawing()
            path = OUT / f"family_{row.fold}_monomer.{'svg' if vector else 'png'}"
            if vector:
                path.write_text(drawer.GetDrawingText(), encoding="utf-8")
            else:
                path.write_bytes(drawer.GetDrawingText())
    for vector in [True, False]:
        drawer = rdMolDraw2D.MolDraw2DSVG(1200, 930, 400, 310) if vector else rdMolDraw2D.MolDraw2DCairo(2400, 1860, 800, 620)
        drawer.drawOptions().legendFontSize = 20 if vector else 40
        drawer.drawOptions().padding = 0.12
        drawer.drawOptions().updateAtomPalette({9: (0.08, 0.46, 0.46), 16: (0.55, 0.40, 0.10)})
        drawer.DrawMolecules(molecules, legends=[f"Family {i}" for i in range(9)])
        drawer.FinishDrawing()
        path = OUT / f"ip_nine_monomers.{'svg' if vector else 'png'}"
        if vector:
            path.write_text(drawer.GetDrawingText(), encoding="utf-8")
        else:
            path.write_bytes(drawer.GetDrawingText())
    # PyMuPDF is supplied by the base interpreter, not the project ML environment.
    conversion = """import fitz,sys
source=fitz.open(sys.argv[1]); vector=fitz.open('pdf',source.convert_to_pdf())
output=fitz.open(); page=vector[0]
width=484.72; target=output.new_page(width=width,height=width*page.rect.height/page.rect.width)
target.show_pdf_page(target.rect,vector,0)
output.save(sys.argv[2])
"""
    for stem in ["ip_nine_monomers"] + [f"family_{i}_monomer" for i in range(9)]:
        subprocess.run([svg_python, "-c", conversion, str(OUT / f"{stem}.svg"), str(OUT / f"{stem}.pdf")], check=True)


def draw_curves(means: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 3, figsize=(6.73, 5.1), sharex=True, sharey=True)
    for family, ax in enumerate(axes.flat):
        for method in METHODS:
            cell = means.loc[means.fold.eq(family) & means.method.eq(method)].sort_values("label_fraction")
            ax.plot(cell.label_fraction * 100, cell.mae_ev, label=LABELS[method],
                    color=COLORS[method], marker=MARKERS[method], markersize=3.8,
                    linewidth=1.4, linestyle="--" if method in {"B0", "A_gcl"} else "-")
        ax.set_xscale("log")
        ax.set_xticks([5, 25, 100], ["5", "25", "100"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(0.13, 0.56)
        ax.set_yticks([0.2, 0.3, 0.4, 0.5])
        ax.set_title(f"Family {family}", loc="left", fontsize=9, pad=5)
        ax.grid(axis="y", color="#E0E4E7", linewidth=0.5)
        ax.tick_params(labelsize=7, length=3)
        if family % 3 == 0:
            ax.set_ylabel("IP MAE (eV)")
        if family >= 6:
            ax.set_xlabel("Training groups (%)")
    handles = [Line2D([0], [0], label=LABELS[m], color=COLORS[m], marker=MARKERS[m],
                      markersize=4, linewidth=1.4, linestyle="--" if m in {"B0", "A_gcl"} else "-") for m in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.52, 1.005))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.10, top=0.91, wspace=0.16, hspace=0.43)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(OUT / f"ip_family_learning_curves.{ext}", dpi=600, facecolor="white")
    plt.close(fig)


def tex_fragment(means: pd.DataFrame, comparisons: pd.DataFrame) -> str:
    lines = [r"\subsection{Original monomer families in the IP learning curves}",
        "This supplementary descriptive analysis reuses saved frozen-prediction results; no models, predictions, or confidence intervals were generated. The IP target is the original SHE-referenced value in eV. Family indices 0--8 identify the nine original monoA building blocks, not newly defined chemical classes. Each held-out family has 4,774 records and 681 canonical monomer-pair groups. Across families there are 6,101 distinct groups, including 28 groups represented in two original family buckets.",
        "At 5 and 25\\% labels, five fixed nested training-group subsets are retained; the complete training set occurs once. The three heads (11, 22, 33) are averaged within each of five representation seeds (42, 123, 777, 2025, 2026), followed by equal averaging across representations and the fixed subsets. MAE is calculated before these averages. No uncertainty interval is inferred from the resulting curves.",
        r"\begin{figure}[htbp]\centering",
        r"\includegraphics[width=\linewidth]{../analysis/ip/ip_nine_monomers.pdf}",
        r"\caption{The nine original monoA building blocks defining the IP held-out families. Attachment stars show the positions represented by the saved component pSMILES. The drawings do not redefine the family assignments.}\label{fig:ip-original-monomers}",
        r"\end{figure}",
        r"\begin{figure}[htbp]\centering",
        r"\includegraphics[width=\linewidth]{../analysis/ip/ip_family_learning_curves.pdf}",
        r"\caption{Complete descriptive IP learning curves for the nine original families, all four selected methods, and 5, 25 and 100\% of training groups. Panels share the same MAE scale and retain the original family order. Points are nested fit/subsample means, not ensemble-prediction errors; no new intervals are shown. Family 8 retains the higher A-eqs error relative to A-gcl at all three fractions.}\label{fig:ip-family-curves}",
        r"\end{figure}",
        "The response is not uniform across these fixed building blocks. A-eqs has lower mean MAE than A-gcl in five of nine families at 5\\%, five of nine at 25\\%, and seven of nine at 100\\%. Family 8 reverses this comparison at all three fractions. These patterns describe the existing fits and do not isolate a causal role of any particular chemical motif.",
        r"\begin{longtable}{llrrrr}",
        r"\caption{Complete IP family means (eV). Every original family and selected label fraction is retained; lower is better.}\label{tab:ip-family-complete}\\",
        r"\toprule Family & Labels (\%) & A0 & B0 & A-eqs & A-gcl \\ \midrule\endfirsthead",
        r"\toprule Family & Labels (\%) & A0 & B0 & A-eqs & A-gcl \\ \midrule\endhead",
        r"\bottomrule\endfoot"]
    wide = means.pivot(index=["fold", "label_fraction"], columns="method", values="mae_ev")
    for (family, fraction), row in wide.iterrows():
        lines.append(f"{family} & {fraction*100:g} & " + " & ".join(f"{row[m]:.5f}" for m in METHODS) + r" \\")
    lines += [r"\end{longtable}", r"\begin{longtable}{llrrr}",
        r"\caption{Signed differences in nested mean IP MAE (candidate minus reference, eV). These are descriptive differences, with no new significance tests.}\label{tab:ip-family-differences}\\",
        r"\toprule Family & Labels (\%) & A-eqs $-$ A-gcl & A0 $-$ B0 & A-eqs $-$ A0 \\ \midrule\endfirsthead",
        r"\toprule Family & Labels (\%) & A-eqs $-$ A-gcl & A0 $-$ B0 & A-eqs $-$ A0 \\ \midrule\endhead",
        r"\bottomrule\endfoot"]
    differences = comparisons.pivot(index=["fold", "label_fraction"], columns="comparison", values="mae_difference_ev")
    for (family, fraction), row in differences.iterrows():
        values = [row[c] for c in ["A_eqs_minus_A_gcl", "A0_minus_B0", "A_eqs_minus_A0"]]
        lines.append(f"{family} & {fraction*100:g} & " + " & ".join(f"{v:+.5f}" for v in values) + r" \\")
    lines += [r"\end{longtable}", "The original full-label IP intervals remain separate: A0/B0 changes by $-15.08\\%$ (95\\% CI, $-26.53$ to $-0.38\\%$), and A-eqs/A-gcl by $-6.88\\%$ ($-15.60$ to $+2.89\\%$). These are the previously saved task-specific secondary intervals, based on paired log-error ratios; they are not ratios of the arithmetic means above and do not replace the original twelve-task primary tests."]
    return "\n\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-data", type=Path, default=Path("/gpfs/work/che/ziqiwang21/Dataset/polymer_fidelity"))
    parser.add_argument("--svg-python", default=shutil.which("python"), help="Interpreter with PyMuPDF for SVG-to-vector-PDF conversion")
    args = parser.parse_args()
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    identity, joined, roles = family_sources(args.shared_data)
    metrics = pd.read_csv(PROJECT / "results/statistics/formal_frozen_probes/task_metrics.csv")
    fits = metrics.loc[metrics.task.eq("IP") & metrics.protocol.eq("family_ood") & metrics.split.eq("test") & metrics.input_view.eq("valid") & metrics.metric.eq("mae") & metrics.method.isin(METHODS) & metrics.label_fraction.isin(FRACTIONS)].copy()
    fits["family_id"] = "family_" + fits.fold.astype(str)
    key = ["method", "representation_seed", "head_seed", "fold", "label_fraction", "subsample_id"]
    assert len(fits) == 5940 and not fits.duplicated(key).any()
    assert set(fits.representation_seed) == set(SEEDS) and set(fits.head_seed) == set(HEADS)
    for fraction, cell in fits.groupby("label_fraction"):
        assert set(cell.subsample_id) == set(range(1 if fraction == 1 else 5))
        assert len(cell) == 4 * 5 * 3 * 9 * (1 if fraction == 1 else 5)
    save_csv(fits.sort_values(key), "ip_fit_metrics.csv")
    means = nested_means(fits, ["method", "fold", "family_id", "label_fraction"]).rename(columns={"value": "mae_ev"})
    means = means.merge(identity[["family_id", "test_records", "canonical_monomer_pair_groups"]], on="family_id", validate="many_to_one")
    means["n_representation_seeds"] = 5
    means["n_heads_per_representation"] = 3
    means["n_fixed_subsamples"] = np.where(means.label_fraction.eq(1), 1, 5)
    means["n_fit_metrics"] = means.n_fixed_subsamples * 15
    means = means.sort_values(["fold", "label_fraction", "method"])
    assert len(means) == 108
    save_csv(means, "ip_family_means.csv")
    comparison_rows = []
    for candidate, reference in [("A_eqs", "A_gcl"), ("A0", "B0"), ("A_eqs", "A0")]:
        keys = ["fold", "family_id", "label_fraction"]
        paired = means.loc[means.method.eq(candidate), keys + ["mae_ev"]].merge(
            means.loc[means.method.eq(reference), keys + ["mae_ev"]], on=keys, suffixes=("_candidate", "_reference"), validate="one_to_one")
        paired["comparison"] = candidate + "_minus_" + reference
        paired["candidate"] = candidate
        paired["reference"] = reference
        paired["mae_difference_ev"] = paired.mae_ev_candidate - paired.mae_ev_reference
        comparison_rows.append(paired)
    comparisons = pd.concat(comparison_rows, ignore_index=True)
    save_csv(comparisons.sort_values(["fold", "label_fraction", "comparison"]), "ip_family_comparisons.csv")
    # Pool held-out absolute errors before averaging heads/representations/subsets.
    pooled = fits.assign(error_sum=fits.value * fits.n_rows).groupby(
        ["method", "representation_seed", "head_seed", "label_fraction", "subsample_id"], as_index=False).agg(error_sum=("error_sum", "sum"), n_rows=("n_rows", "sum"))
    pooled["value"] = pooled.error_sum / pooled.n_rows
    overall = nested_means(pooled, ["method", "label_fraction"]).rename(columns={"value": "mae_ev"})
    save_csv(overall, "ip_all_family_means.csv")
    original = pd.read_csv(PROJECT / "results/statistics/completed_experiments/task_bootstrap.csv")
    original = original.loc[original.task.eq("IP") & original.analysis_family.eq("frozen_task_intervals")].copy()
    for source, dest in [("estimate", "change_percent"), ("ci_lower", "ci_lower_percent"), ("ci_upper", "ci_upper_percent")]:
        original[dest] = 100 * np.expm1(original[source])
    save_csv(original, "ip_existing_full_label_intervals.csv")
    draw_structures(identity, args.svg_python)
    draw_curves(means)
    (OUT / "ip_si_fragment.tex").write_text(tex_fragment(means, comparisons), encoding="utf-8")
    findings = """IP supplementary descriptive analysis / IP 补充描述性分析

English
All nine original held-out families, all four methods (A0, B0, A-eqs, A-gcl), and 5/25/100% training-group fractions are retained: 108 means from 5,940 original per-fit MAEs. The target is IP vs SHE (eV). Each family identifies one original monoA building block, not a new broad chemical class. Every family has 4,774 test records and 681 canonical pair groups; the union has 6,101 groups, with 28 groups appearing in two original family buckets.

At 5/25/100%, overall A-eqs MAEs are 0.261219/0.222962/0.214847 eV; A-gcl: 0.270294/0.242341/0.231212; A0: 0.261426/0.236065/0.231020; B0: 0.313139/0.286821/0.271923. A-eqs is lower than A-gcl in 5/5/7 of the nine families, respectively. Family 8 has higher A-eqs errors at every selected fraction. At 5%, A-eqs and A0 overall arithmetic means are nearly equal. These observations support heterogeneous responses across the original building blocks, not a universal chemical advantage or a causal motif explanation.

The three heads are averaged inside each representation seed, then the five representation seeds and fixed subsamples are averaged equally. Low-label fractions retain five original nested subsets; the complete training set occurs once. The curves have no new confidence intervals. Existing full-label intervals are copied separately and retain their original secondary status. No training, inference, new bootstrap, split change or family redefinition was performed.

中文
保留原九个留出家族、A0/B0/A-eqs/A-gcl 四种方法和 5%/25%/100% 训练组比例，共 108 个均值，来自 5,940 条已有拟合指标。预测目标为原始相对 SHE 的 IP（eV）。家族 0–8 对应九个原 monoA 构筑单元，不是新划分的化学大类。每族 4,774 条测试记录、681 个规范单体对组；所有家族合并后为 6,101 个不同组，28 个组在两个原家族中出现。

A-eqs 相对 A-gcl 在三个比例下分别有 5/5/7 个家族的平均 MAE 更低。家族 8 在三个比例下均更差，完整保留在图表中；5% 时 A-eqs 与 A0 的全体算术平均 MAE 几乎相同。因此只能说明原构筑单元之间响应不同，不能声称普遍化学优势，也不能将某种官能团解释为因果机制。

每个表示种子内先平均三个预测头，再等权平均五个表示种子和固定子样本。低比例保留五个原嵌套子样本，100% 完整集只计一次。不新增置信区间或显著性检验，已有全标签区间单独保留并维持原次级分析身份。未执行训练、推理或 bootstrap，未改变数据划分或家族定义。

Integration
ip_si_fragment.tex is ready to inline into manuscript/SI.tex. Figure paths are relative to manuscript/. The complete means, differences, original fit metrics, family definitions and record mapping are supplied as CSV files. Family order and common plot scales are fixed.
"""
    (OUT / "findings_en_zh.txt").write_text(findings, encoding="utf-8")
    report = {
        "execution_path": "[CPU → local, no sbatch]", "target": "IP vs SHE (eV)",
        "methods": METHODS, "fractions": FRACTIONS, "families": 9,
        "fit_metric_rows": len(fits), "family_mean_rows": len(means),
        "comparison_rows": len(comparisons), "record_rows": len(joined),
        "distinct_canonical_pair_groups": joined.monomer_pair_group_id.nunique(),
        "existing_interval_rows": len(original), "new_intervals": 0,
        "aggregation": "row MAE; heads within representation; equal representation means; equal fixed-subset means",
        "sources": {"metrics": str(PROJECT / "results/statistics/formal_frozen_probes/task_metrics.csv"),
                    "roles": str(PROJECT / "data/splits/aldeghi_family_ood.parquet"),
                    "structures": str(args.shared_data / "standardized/v1/aldeghi_vipea/vipea.parquet"),
                    "raw": str(args.shared_data / "raw/aldeghi_vipea/datasets/vipea"),
                    "original_intervals": str(PROJECT / "results/statistics/completed_experiments/task_bootstrap.csv")},
        "wall_seconds": time.monotonic() - started,
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
