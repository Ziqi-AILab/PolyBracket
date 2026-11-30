#!/usr/bin/env python3
"""RDKit structures and editable, planar conceptual figures for PECP."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import figure_v3_common as C
import build_figures_v2_2d as vector


def setup(output_dir=None, project_root=None):
    C.configure(output_dir, project_root)
    global OUT, CHEM, INK, MUTED, LIGHT, TEAL, CORAL, FONT
    OUT = C.OUT
    CHEM = OUT / "chemistry"
    CHEM.mkdir(parents=True, exist_ok=True)
    INK, MUTED, LIGHT = (C.STYLE[k] for k in ("ink", "muted", "light"))
    TEAL = C.COLORS["A_eqs"]
    CORAL = C.STYLE["responses"]["traversal_prediction_sd"]
    FONT = C.STYLE["font"]
    # Reuse the existing editable-object exporter without touching its sources.
    vector.CHEM, vector.OUT, vector.ROOT, vector.FONT = CHEM, OUT, C.ROOT, FONT


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def rgb(value):
    return tuple(int(value[i:i + 2], 16) / 255 for i in (1, 3, 5))


def chemistry():
    import pandas as pd
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    sys.path.insert(0, str(C.ROOT / "src"))
    from polyfid.chemistry.structure import canonical_periodic_identity
    from polyfid.chemistry.token_alignment import attachment_distances_in_text_order

    source = C.ROOT / "data/relations/train/pi1m_triplets.parquet"
    table = pd.read_parquet(source)
    row = table.loc[table.triplet_id.eq("triplet:5457")].iloc[0]
    keys = ("triplet_id", "anchor_sample_id", "positive_sample_id", "negative_sample_id",
            "anchor_psmiles", "positive_psmiles", "negative_psmiles", "positive_relation",
            "anchor_identity", "positive_identity", "negative_identity")
    record = {key: row[key] for key in keys}
    record.update(source_path=str(source.relative_to(C.ROOT)), split="train",
                  rdkit_version=rdBase.rdkitVersion, selection="Same observed example as v0.3; no new sampling.")
    identities = {role: canonical_periodic_identity(record[f"{role}_psmiles"])
                  for role in ("anchor", "positive", "negative")}
    assert identities["anchor"] == identities["positive"] != identities["negative"]
    record["drawings"] = {}
    for role in identities:
        assert identities[role] == record[f"{role}_identity"]
        mol = Chem.MolFromSmiles(record[f"{role}_psmiles"])
        rdDepictor.Compute2DCoords(mol)
        for variant, fontsize, width in (("overview", 28, 2.3), ("toc", 35, 3.0)):
            drawer = rdMolDraw2D.MolDraw2DSVG(400, 140)
            opts = drawer.drawOptions()
            opts.padding = .035
            opts.fixedFontSize = fontsize
            opts.bondLineWidth = width
            opts.fixedBondLength = 40
            opts.clearBackground = False
            opts.useBWAtomPalette()
            opts.updateAtomPalette({0: rgb(C.STYLE["chemistry"]["attachment"]),
                                    6: rgb(INK), 8: rgb(INK), 16: rgb(INK)})
            drawer.DrawMolecule(mol)
            points = [drawer.GetDrawCoords(a.GetIdx()) for a in mol.GetAtoms()]
            drawer.FinishDrawing()
            (CHEM / f"{role}_{variant}.svg").write_text(drawer.GetDrawingText())
            record["drawings"][f"{role}_{variant}"] = dict(
                width=400, height=140,
                atoms=[dict(index=a.GetIdx(), symbol=a.GetSymbol(),
                            x=points[a.GetIdx()].x, y=points[a.GetIdx()].y) for a in mol.GetAtoms()],
                bonds=[dict(begin=b.GetBeginAtomIdx(), end=b.GetEndAtomIdx(), order=b.GetBondTypeAsDouble())
                       for b in mol.GetBonds()])

    text = record["anchor_psmiles"]
    mol = Chem.MolFromSmiles(text)
    rdDepictor.Compute2DCoords(mol)
    distances = attachment_distances_in_text_order(text)
    drawer = rdMolDraw2D.MolDraw2DSVG(800, 170)
    opts = drawer.drawOptions()
    opts.padding = .065
    opts.fixedFontSize = 25
    opts.fixedBondLength = 65
    opts.bondLineWidth = 2.3
    opts.clearBackground = False
    opts.useBWAtomPalette()
    opts.updateAtomPalette({0: rgb(C.STYLE["chemistry"]["attachment"]), 6: rgb(INK), 8: rgb(INK), 16: rgb(INK)})
    levels = {0: C.COLORS["B0"], 1: C.COLORS["A0"], 2: TEAL}
    highlight = {i: tuple(.72 + .28 * v for v in rgb(levels[d]))
                 for i, d in enumerate(distances) if d in levels}
    drawer.DrawMolecule(mol, highlightAtoms=list(highlight), highlightAtomColors=highlight,
                        highlightAtomRadii={i: .27 for i in highlight})
    points = [drawer.GetDrawCoords(i) for i in range(mol.GetNumAtoms())]
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    annotations = []
    for idx, label, label_y in ((1, "d = 0", 27), (2, "d = 1", 154),
                                (3, "d = 2", 27), (5, "interior", 154)):
        point = points[idx]
        edge_y = label_y + 6 if label_y < point.y else label_y - 18
        end_y = point.y - 14 if label_y < point.y else point.y + 14
        annotations.append(f'<line x1="{point.x}" y1="{edge_y}" x2="{point.x}" y2="{end_y}" '
                           f'stroke="{MUTED}" stroke-width="1.0"/>')
        annotations.append(f'<text x="{point.x}" y="{label_y}" text-anchor="middle" '
                           f'font-family="{FONT},Helvetica,sans-serif" font-size="20" fill="{INK}">{label}</text>')
    svg = svg.replace("</svg>", "\n".join(annotations) + "</svg>")
    (CHEM / "boundary_neighborhood.svg").write_text(svg)
    record["boundary_schematic"] = dict(
        source_function="polyfid.chemistry.token_alignment.attachment_distances_in_text_order",
        definition="Minimum graph distance to either real attachment atom; wildcard markers are not targets.",
        distances_in_input_atom_order=distances, interior="distance > 2", dimensions_px=[800, 170])
    write_json(CHEM / "observed_triplet.json", record)
    print("Actual triplet and masking-distance diagram written.")


def text(c, x, y, label, size=8.5, bold=False, anchor="start", color=None):
    c.text(x, y, label, size, color or INK, bold, anchor)


def pair(c, x, y, method, meaning):
    color, marker = C.COLORS[method], C.MARKERS[method]
    xx, yy = x + 5, y - 3
    c.line(x, yy, x + 10, yy, color, 1.0,
           dash=C.STYLE["methods"][method]["line"] != "-")
    if marker == "o":
        c.circle(xx, yy, 2.5, color)
    elif marker == "s":
        c.rect(xx - 2.5, yy - 2.5, 5, 5, "white", color, .9)
    else:
        vertices = {"^": [(0, -3), (-3, 2.5), (3, 2.5)],
                    "v": [(0, 3), (-3, -2.5), (3, -2.5)],
                    "D": [(0, -3), (-3, 0), (0, 3), (3, 0)]}[marker]
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            c.line(xx + a[0], yy + a[1], xx + b[0], yy + b[1], color, 1.0)
    text(c, x + 15, y, C.LABELS[method], 9, True)
    text(c, x + 15, y + 13, meaning, 8.2)


def overview():
    c = vector.Canvas(468, 374)
    text(c, 12, 18, "a", 10, True)
    text(c, 27, 18, "Define structural relations", 10)
    text(c, 456, 18, "Two-cell operational definition", 8, anchor="end", color=MUTED)
    specs = [(12, "anchor", "Anchor repeat unit", "Reference repeat window", INK),
             (166, "positive", "Alternative periodic cut", "Same two-cell identity", TEAL),
             (320, "negative", "Matched real negative", "Distinct two-cell graph", CORAL)]
    for x, role, title, subtitle, tone in specs:
        text(c, x + 68, 42, title, 8.5, True, "middle")
        c.molecule(role, "overview", x, 50, 136)
        c.line(x + 11, 105, x + 125, 105, tone, 1.3)
        text(c, x + 68, 119, subtitle, 8.0, anchor="middle")
    c.line(12, 132, 456, 132, LIGHT, .7)

    text(c, 12, 151, "b", 10, True)
    text(c, 27, 151, "Three controlled questions", 10)
    text(c, 456, 151, "Same architecture · independent weights", 8, anchor="end", color=MUTED)
    for x, label in ((18, "Molecular initialization"), (171, "Mask location"), (324, "Positive families")):
        text(c, x, 171, label, 9, True)
    for x in (157, 310):
        c.line(x, 168, x, 230, LIGHT, .7)
    pair(c, 18, 189, "A0", "Molecular-pretrained start")
    pair(c, 18, 219, "B0", "Random initialization")
    pair(c, 171, 189, "A_att", "Boundary-directed MLM")
    pair(c, 171, 219, "A0", "Uniform MLM")
    pair(c, 324, 189, "A_eqs", "Cut / traversal / reversal")
    pair(c, 324, 219, "A_gcl", "Randomized traversal")
    text(c, 12, 250, "Relation pair: shared observed negatives, loss, projection, and anchor / step / view budget.", 8)
    text(c, 12, 263, "C: fixed molecular reference.  B-eqs: scratch relation control.  Total computation can differ.", 8, color=MUTED)
    c.line(12, 274, 456, 274, LIGHT, .7)

    text(c, 12, 292, "c", 10, True)
    text(c, 27, 292, "Keep four readouts separate", 10)
    modules = [(12, "Equivalent-view", "consistency"), (125, "Relative structure", "discrimination"),
               (238, "Prediction", "stability"), (351, "Reference-label", "error")]
    for x, l1, l2 in modules:
        text(c, x + 51, 311, l1, 8.5, True, "middle")
        text(c, x + 51, 322, l2, 8.5, True, "middle")
    for x in (121, 234, 347):
        c.line(x, 304, x, 362, LIGHT, .7)
    # Distinct readout icons, not a sequence of neural-network stages.
    c.circle(48, 338, 3.1, TEAL)
    c.circle(69, 338, 3.1, "white", TEAL, 1.0)
    c.line(52, 338, 65, 338, MUTED, .7)
    text(c, 63, 359, "cos(a, p)", 8.5, anchor="middle")
    c.line(146, 338, 207, 338, MUTED, .8)
    c.circle(157, 338, 3.1, "white", CORAL, 1.0)
    c.circle(197, 338, 3.1, TEAL)
    text(c, 176, 359, "cos(a, p) − cos(a, n)", 7.8, anchor="middle")
    for y, xs in ((333, (268, 282, 289)), (340, (274, 280, 284))):
        c.line(264, y, 294, y, LIGHT, .6)
        for xi in xs:
            c.circle(xi, y, 1.7, C.COLORS["A0"])
    text(c, 289, 359, "SD across equivalent views", 7.6, anchor="middle")
    text(c, 402, 341, "prediction  vs  y", 8.0, anchor="middle")
    text(c, 402, 359, "MAE / RMSE", 8.5, anchor="middle")
    return c


def toc():
    c = vector.Canvas(234, 126)
    text(c, 8, 13, "Polymer transfer: distinct structural tests", 9.0, True)
    text(c, 8, 25, "Controlled molecular-to-polymer learning", 7.6, color=MUTED)
    text(c, 49, 40, "Equivalent repeat windows", 7.3, anchor="middle")
    c.molecule("anchor", "toc", 8, 41, 83)
    c.molecule("positive", "toc", 8, 76, 83)
    text(c, 49, 77, "periodic cut", 7.0, anchor="middle")
    c.line(101, 38, 101, 107, LIGHT, .75)
    labels = [(48, "Equivalent-view consistency", TEAL),
              (66, "Relative topology margin", C.COLORS["A_gcl"]),
              (84, "Prediction stability", C.COLORS["A_att"]),
              (102, "True-label error", MUTED)]
    for y, label, color in labels:
        c.line(111, y - 2.5, 119, y - 2.5, color, 2)
        text(c, 125, y, label, 7.4)
    text(c, 117, 120, "Test structure and prediction separately", 8, True, "middle")
    return c


def effects():
    source = C.ROOT / "results/statistics/draft_closure/property_bridge/intervals.csv"
    with source.open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["task"] == "aggregate"]
    output = []
    for metric in ("periodic_cut_prediction_sd", "traversal_prediction_sd", "reference_rmse"):
        row = next(r for r in rows if r["metric"] == metric)
        assert row["candidate"] == "A_eqs" and row["baseline"] == "A_gcl"
        value = dict(metric=metric, candidate=row["candidate"], baseline=row["baseline"],
                     source=str(source.relative_to(C.ROOT)))
        for original, key in (("estimate", "estimate"), ("ci_lower", "lower"), ("ci_upper", "upper")):
            value[f"{key}_log"] = float(row[original])
            value[f"{key}_pct"] = 100 * math.expm1(float(row[original]))
        output.append(value)
    return output


def numerical_summary(rows):
    c = vector.Canvas(324, 166)
    text(c, 9, 15, "Cut stability improves; predictive gains remain uncertain.", 9.2, True)
    text(c, 9, 29, "A-eqs vs A-gcl", 8.3)
    text(c, 315, 29, "7 tasks · common records", 8, anchor="end", color=MUTED)
    c.molecule("anchor", "toc", 9, 49, 86)
    text(c, 52, 92, "periodic cut", 7.5, anchor="middle")
    c.molecule("positive", "toc", 9, 103, 86)
    text(c, 52, 149, "Same two-cell identity", 7.1, anchor="middle", color=MUTED)
    c.line(102, 40, 102, 152, LIGHT, .7)
    xmap = lambda v: 218 + (v + 20) / 35 * 92
    c.line(xmap(0), 44, xmap(0), 132, MUTED, .7)
    for row, label, y in zip(rows, ("Periodic-cut SD", "Traversal SD", "Reference RMSE"), (58, 91, 124)):
        color = C.STYLE["responses"][row["metric"]]
        text(c, 111, y - 7, label, 8.3, True)
        text(c, 111, y + 5, f'{row["estimate_pct"]:+.2f}%'.replace("-", "−"), 8.0, color=color)
        lo, mid, hi = (xmap(row[f"{key}_pct"]) for key in ("lower", "estimate", "upper"))
        c.line(lo, y, hi, y, color, 1.2)
        for xx in (lo, hi):
            c.line(xx, y - 2.5, xx, y + 2.5, color, .8)
        c.circle(mid, y, 2.6, color)
    c.line(218, 134, 310, 134, LIGHT, .7)
    for tick in (-20, 0, 15):
        xx = xmap(tick)
        c.line(xx, 134, xx, 138, MUTED, .7)
        text(c, xx, 149, str(tick).replace("-", "−"), 7.5, anchor="middle")
    text(c, 214, 162, "Relative change (%) · 95% CI", 8, anchor="middle")
    return c


def export(canvas, stem):
    import fitz
    source = canvas.svg()
    stem.with_suffix(".svg").write_text(source)
    with fitz.open(stream=source.encode(), filetype="svg") as svg:
        pdf = svg.convert_to_pdf()
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        doc.save(stem.with_suffix(".pdf"))
        doc[0].get_pixmap(dpi=600, alpha=False).save(stem.with_suffix(".png"))
        doc[0].get_pixmap(dpi=150, alpha=False).save(stem.with_name(stem.name + "_reading_size").with_suffix(".png"))
    write_json(stem.with_suffix(".layout.json"), dict(width_pt=canvas.width, height_pt=canvas.height, objects=canvas.objects))
    vector.powerpoint(canvas, stem.with_suffix(".pptx"))
    from pptx import Presentation
    deck = Presentation(stem.with_suffix(".pptx"))
    deck.slides[0].notes_slide.notes_text_frame.text = (
        "PECP v0.4 figure revision. Text, lines and data marks are native editable slide objects. "
        "Molecules are embedded RDKit SVG pictures with PNG fallback; atom/bond editing is done in the source script. "
        "See data/conceptual_sources.json and chemistry/observed_triplet.json. No scientific result was recomputed.")
    deck.save(stem.with_suffix(".pptx"))


def render():
    import fitz
    from PIL import Image
    for path in CHEM.glob("*.svg"):
        with fitz.open(path) as svg:
            svg[0].get_pixmap(dpi=180, alpha=True).save(path.with_suffix(".png"))
    rows = effects()
    for stem, canvas in (("figure1_overview", overview()), ("toc_graphic", toc()),
                         ("numerical_summary", numerical_summary(rows))):
        export(canvas, OUT / stem)
    Image.open(OUT / "toc_graphic.png").save(OUT / "toc_graphic.tiff", compression="tiff_lzw", dpi=(600, 600))
    with (OUT / "data/numerical_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(OUT / "data/conceptual_sources.json", {
        "script": "scripts/figure_v3_concepts.py",
        "layout_exporter": "scripts/build_figures_v2_2d.py (Canvas and native PPTX exporter reused; old files unchanged)",
        "chemistry": "data/relations/train/pi1m_triplets.parquet; triplet:5457",
        "chemistry_details": "chemistry/observed_triplet.json",
        "numerical_summary": rows,
        "scope": "Secondary same-record comparison: 4765 task-records, 2801 cross-task groups; 7 tasks, 5 representation seeds and 3 nested head seeds.",
        "interval_handling": "Saved log-ratio bounds converted by 100*expm1; no new resampling.",
        "dimensions_inches": {"figure1_overview": [6.5, 374 / 72], "toc_graphic": [3.25, 1.75], "numerical_summary": [4.5, 166 / 72]},
        "formal_toc": "Conceptual only; numerical summary is a separate non-numbered display asset.",
        "editability": "PPTX native text/lines/points. Molecules are RDKit SVG with PNG fallback; numerical figures remain vector.",
        "captions": {
            "figure1_overview": "Controlled study design. (a) The actual observed triplet illustrates the two-cell operational identity and a matched real distinct graph, not an asserted connection edit. (b) Independent same-architecture arms isolate initialization, mask placement, and positive-family composition. The relation arms share observed negatives, loss, projection and anchor/step/view counts; this does not impose equal total computation. (c) Equivalent-view cosine, relative topology margin, prediction variation and true-label error are distinct outcomes; labels enter only the last readout.",
            "toc_graphic": "Conceptual TOC: equivalent repeat windows and four separately evaluated structural/predictive responses. The chemical drawings reuse the actual overview pair. No numerical findings are represented in the formal TOC.",
            "numerical_summary": "Secondary A-eqs/A-gcl same-record responses across seven task-specific cohorts: 4765 task-records and 2801 cross-task structure groups, five representation seeds and three nested head seeds. Points and 95% intervals are transformed from saved paired log-ratio estimates. These cohorts do not imply seven labels for every structure. Cut variability decreases, traversal variability increases, and the aggregate reference-error interval crosses zero.",
        },
    })
    print("Three conceptual figures rendered: SVG, vector PDF, 600 dpi PNG, native editable PPTX; TOC TIFF.")


def office():
    import fitz
    preview = OUT / "pptx_preview"
    preview.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(C.ROOT / ".tools/libreoffice/lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    binary = C.ROOT / ".tools/libreoffice/opt/libreoffice24.8/program/soffice"
    with tempfile.TemporaryDirectory(prefix="office_", dir=preview) as temporary:
        command = [str(binary), "-env:UserInstallation=" + Path(temporary).as_uri(), "--headless", "--convert-to",
                   "pdf:impress_pdf_Export", "--outdir", str(preview)]
        command += [str(OUT / f"{name}.pptx") for name in ("figure1_overview", "toc_graphic", "numerical_summary")]
        run = subprocess.run(command, cwd=C.ROOT, env=env, text=True, capture_output=True, timeout=120)
    (preview / "libreoffice.log").write_text(run.stdout + run.stderr)
    run.check_returncode()
    for name in ("figure1_overview", "toc_graphic", "numerical_summary"):
        with fitz.open(preview / f"{name}.pdf") as doc:
            doc[0].get_pixmap(dpi=200).save(preview / f"{name}.png")
    print("Editable slides exported through local LibreOffice for visual inspection.")


def check():
    import fitz
    from pptx import Presentation
    for stem, canvas in (("figure1_overview", overview()), ("toc_graphic", toc()),
                         ("numerical_summary", numerical_summary(effects()))):
        with fitz.open(OUT / f"{stem}.pdf") as doc:
            assert len(doc) == 1 and not doc[0].get_images()
            assert abs(doc[0].rect.width - canvas.width) < .1
            assert abs(doc[0].rect.height - canvas.height) < .1
            for block in doc[0].get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        bbox = span["bbox"]
                        assert bbox[0] >= -.2 and bbox[1] >= -.2 and bbox[2] <= canvas.width + .2 and bbox[3] <= canvas.height + .2, (stem, span["text"], bbox)
        deck = Presentation(OUT / f"{stem}.pptx")
        actual = [s.text for s in deck.slides[0].shapes if s.has_text_frame and s.text]
        assert actual == [o["text"] for o in canvas.objects if o["kind"] == "text"]
    saved = list(csv.DictReader((OUT / "data/numerical_summary.csv").open()))
    for row, record in zip(effects(), saved):
        for key in ("estimate_log", "lower_log", "upper_log", "estimate_pct", "lower_pct", "upper_pct"):
            assert row[key] == float(record[key])
    print("Concept checks: all vector PDFs within bounds, native labels preserved, source effects unchanged.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("chemistry", "render", "office", "check"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--output-dir")
    parser.add_argument("--project-root")
    args = parser.parse_args()
    setup(args.output_dir, args.project_root)
    for flag, action in (("chemistry", chemistry), ("render", render), ("office", office), ("check", check)):
        if getattr(args, flag):
            action()


if __name__ == "__main__":
    main()
