#!/usr/bin/env python3
"""Two self-contained 2D figure candidates; never modifies the manuscript.

Use the project Python for --chemistry and the existing publishing Python for
--render/--office. The source triplet and intervals are existing scientific
results. This script neither trains a model nor recomputes an interval.
"""
from __future__ import annotations

import argparse
import csv
from html import escape
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures_v2_2d"
CHEM = OUT / "chemistry"
NAVY = "#193C50"
TEAL = "#187D80"
CORAL = "#BC5849"
GOLD = "#926719"
GRAY = "#55616B"
LIGHT = "#D8E0E5"
PALE = "#F5F8FA"
FONT = "Arial"
INTERVALS = ROOT / "results/statistics/draft_closure/property_bridge/intervals.csv"
TRIPLETS = ROOT / "data/relations/train/pi1m_triplets.parquet"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def chemistry():
    import pandas as pd
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    sys.path.insert(0, str(ROOT / "src"))
    from polyfid.chemistry.structure import canonical_periodic_identity

    CHEM.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(TRIPLETS)
    row = table.loc[table.triplet_id.eq("triplet:5457")].iloc[0]
    record = {key: row[key] for key in (
        "triplet_id", "anchor_sample_id", "positive_sample_id", "negative_sample_id",
        "anchor_psmiles", "positive_psmiles", "negative_psmiles", "positive_relation",
        "anchor_identity", "positive_identity", "negative_identity")}
    record.update(source_path=str(TRIPLETS.relative_to(ROOT)), split="train",
                  rdkit_version=rdBase.rdkitVersion,
                  selection="Reuse the actual observed triplet already shown in v0.3; no new sample selection.")
    identities = {role: canonical_periodic_identity(record[f"{role}_psmiles"])
                  for role in ("anchor", "positive", "negative")}
    assert identities["anchor"] == identities["positive"]
    assert identities["anchor"] != identities["negative"]
    for role in identities:
        assert identities[role] == record[f"{role}_identity"]
    record["drawing"] = {}
    palette = {0: (0.098, 0.235, 0.314), 6: (0.098, 0.235, 0.314),
               8: (0.75, 0.22, 0.18), 16: (0.57, 0.40, 0.10)}
    for role in identities:
        mol = Chem.MolFromSmiles(record[f"{role}_psmiles"])
        rdDepictor.Compute2DCoords(mol)
        for variant, font_size, line_width in (("overview", 27, 2.4), ("toc", 40, 3.8)):
            drawer = rdMolDraw2D.MolDraw2DSVG(400, 140)
            opts = drawer.drawOptions()
            opts.padding = 0.035
            opts.fixedFontSize = font_size
            opts.bondLineWidth = line_width
            opts.updateAtomPalette(palette)
            opts.clearBackground = False
            drawer.DrawMolecule(mol)
            points = [drawer.GetDrawCoords(i) for i in range(mol.GetNumAtoms())]
            drawer.FinishDrawing()
            (CHEM / f"{role}_{variant}.svg").write_text(drawer.GetDrawingText(), encoding="utf-8")
            record["drawing"][f"{role}_{variant}"] = {
                "width": 400, "height": 140,
                "atoms": [{"index": a.GetIdx(), "symbol": a.GetSymbol(),
                           "x": points[a.GetIdx()].x, "y": points[a.GetIdx()].y}
                          for a in mol.GetAtoms()],
                "bonds": [{"begin": b.GetBeginAtomIdx(), "end": b.GetEndAtomIdx(),
                           "order": b.GetBondTypeAsDouble()} for b in mol.GetBonds()]}
    write_json(CHEM / "observed_triplet.json", record)
    print("CHEMISTRY: actual triplet:5457; same positive identity, distinct negative identity; RDKit SVGs written")


def effects():
    with INTERVALS.open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["task"] == "aggregate"]
    result = []
    metrics = ("periodic_cut_prediction_sd", "traversal_prediction_sd", "reference_rmse")
    for metric in metrics:
        r = next(r for r in rows if r["metric"] == metric)
        assert r["candidate"] == "A_eqs" and r["baseline"] == "A_gcl"
        result.append({"metric": metric, "candidate": r["candidate"], "baseline": r["baseline"],
                       "estimate_log": float(r["estimate"]), "lower_log": float(r["ci_lower"]),
                       "upper_log": float(r["ci_upper"]),
                       "estimate_pct": 100 * math.expm1(float(r["estimate"])),
                       "lower_pct": 100 * math.expm1(float(r["ci_lower"])),
                       "upper_pct": 100 * math.expm1(float(r["ci_upper"])),
                       "source": str(INTERVALS.relative_to(ROOT))})
    return result


class Canvas:
    """Physical point coordinates shared by SVG and native PowerPoint objects."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.objects = []

    def rect(self, x, y, w, h, fill="white", stroke=None, width=.7, radius=0):
        self.objects.append(dict(kind="rect", x=x, y=y, w=w, h=h, fill=fill,
                                 stroke=stroke, width=width, radius=radius))

    def text(self, x, y, value, size=9, color=NAVY, bold=False, anchor="start"):
        for i, line in enumerate(value.split("\n")):
            self.objects.append(dict(kind="text", x=x, y=y + i * size * 1.22,
                                     text=line, size=size, color=color, bold=bold, anchor=anchor))

    def line(self, x1, y1, x2, y2, color=GRAY, width=.75, dash=False):
        self.objects.append(dict(kind="line", x1=x1, y1=y1, x2=x2, y2=y2,
                                 color=color, width=width, dash=dash))

    def arrow(self, x1, y1, x2, y2, color=GRAY, width=.75, head=3):
        self.line(x1, y1, x2, y2, color, width)
        angle = math.atan2(y2 - y1, x2 - x1)
        for turn in (-.50, .50):
            self.line(x2, y2, x2 - head * math.cos(angle + turn),
                      y2 - head * math.sin(angle + turn), color, width)

    def circle(self, x, y, r, fill, stroke=None, width=.7):
        self.objects.append(dict(kind="circle", x=x, y=y, r=r, fill=fill, stroke=stroke, width=width))

    def molecule(self, role, variant, x, y, w):
        self.objects.append(dict(kind="molecule", role=role, variant=variant,
                                 x=x, y=y, w=w, h=w * 140 / 400))

    def svg(self):
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width/72}in" '
                 f'height="{self.height/72}in" viewBox="0 0 {self.width} {self.height}">',
                 f'<rect width="{self.width}" height="{self.height}" fill="white"/>']
        for o in self.objects:
            kind = o["kind"]
            if kind == "rect":
                parts.append(f'<rect x="{o["x"]}" y="{o["y"]}" width="{o["w"]}" height="{o["h"]}" '
                             f'rx="{o["radius"]}" fill="{o["fill"]}" stroke="{o["stroke"] or "none"}" stroke-width="{o["width"]}"/>')
            elif kind == "text":
                parts.append(f'<text x="{o["x"]}" y="{o["y"]}" font-family="{FONT},Helvetica,sans-serif" '
                             f'font-size="{o["size"]}" fill="{o["color"]}" font-weight="{700 if o["bold"] else 400}" '
                             f'text-anchor="{o["anchor"]}">{escape(o["text"])}</text>')
            elif kind == "line":
                dash = ' stroke-dasharray="2.5,2.5"' if o["dash"] else ""
                parts.append(f'<line x1="{o["x1"]}" y1="{o["y1"]}" x2="{o["x2"]}" y2="{o["y2"]}" '
                             f'stroke="{o["color"]}" stroke-width="{o["width"]}"{dash}/>')
            elif kind == "circle":
                parts.append(f'<circle cx="{o["x"]}" cy="{o["y"]}" r="{o["r"]}" fill="{o["fill"]}" '
                             f'stroke="{o["stroke"] or "none"}" stroke-width="{o["width"]}"/>')
            elif kind == "molecule":
                content = (CHEM / f'{o["role"]}_{o["variant"]}.svg').read_text()
                content = re.sub(r"<\?xml[^>]*\?>", "", content)
                content = re.sub(r"<svg\b[^>]*>|</svg>", "", content)
                parts.append(f'<g transform="translate({o["x"]},{o["y"]}) scale({o["w"]/400})">{content}</g>')
        return "\n".join(parts + ["</svg>"])


def badge(canvas, x, y, w, label, tone=NAVY):
    canvas.rect(x, y, w, 17, fill="white", stroke=LIGHT, radius=3)
    canvas.text(x + w / 2, y + 11.6, label, 8.1, tone, True, "middle")


def overview():
    c = Canvas(468, 446)
    c.text(14, 19, "Controlled transfer, separate outcomes", 14, bold=True)
    c.text(14, 32, "Molecular-to-polymer continued pretraining within one ChemBERTa architecture", 8.6, GRAY)

    c.text(14, 53, "a   Define what is the same—and what is not", 10.3, bold=True)
    c.text(454, 53, "Two-cell definition", 7.8, GRAY, anchor="end")
    specs = [(14, 138, "anchor", "Anchor repeat unit", "Reference repeat window", NAVY),
             (160, 138, "positive", "Alternative periodic cut", "Same identity as anchor", TEAL),
             (306, 148, "negative", "Matched real negative", "Different graph from anchor", CORAL)]
    for x, w, role, title, subtitle, tone in specs:
        c.rect(x, 64, w, 83, fill="white", stroke=LIGHT, radius=4)
        c.line(x + 9, 64, x + w - 9, 64, tone, 1.8)
        c.text(x + w / 2, 81, title, 8.7, tone, True, "middle")
        c.molecule(role, "overview", x + (w - 132) / 2, 88, 132)
        c.text(x + w / 2, 138, subtitle, 7.8, tone, anchor="middle")
    c.text(14, 159, "Linear · single component · two attachment sites (*)", 7.8, GRAY)

    c.text(14, 180, "b   Change one factor in each comparison", 10.3, bold=True)
    c.text(454, 180, "Parallel training arms", 7.8, GRAY, anchor="end")
    for x, w, title, tone in ((14, 138, "Initialization", NAVY),
                              (160, 138, "Mask location", NAVY),
                              (306, 148, "Positive families", TEAL)):
        c.rect(x, 190, w, 97, fill=PALE if tone == NAVY else "#EFF7F6", stroke=LIGHT, radius=4)
        c.text(x + 10, 205, title, 9.5, tone, True)
    badge(c, 23, 216, 29, "A0")
    c.text(59, 228, "Molecular start", 8.5)
    badge(c, 23, 244, 29, "B0")
    c.text(59, 256, "Random start", 8.5)
    c.text(83, 278, "Uniform MLM in both", 7.6, GRAY, anchor="middle")

    badge(c, 169, 216, 36, "A_att")
    c.text(211, 228, "Boundary MLM", 8.1)
    badge(c, 169, 244, 36, "A0")
    c.text(211, 256, "Uniform MLM", 8.1)
    c.text(229, 278, "Same masked-atom budget", 7.6, GRAY, anchor="middle")

    badge(c, 315, 216, 37, "A_eqs", TEAL)
    c.text(359, 222, "Cut / traversal", 7.9, TEAL)
    c.text(359, 232, "/ reversal", 7.9, TEAL)
    badge(c, 315, 244, 37, "A_gcl", TEAL)
    c.text(359, 250, "Randomized", 7.9)
    c.text(359, 260, "traversal", 7.9)
    c.text(380, 278, "Same observed negatives", 7.6, TEAL, anchor="middle")
    c.text(14, 300, "Relation pair: same loss, projection, anchors, steps and view counts—not necessarily total FLOPs.", 7.5, GRAY)
    c.text(14, 312, "Independent trained weights.  C: fixed molecular reference.  B_eqs: scratch relation control.", 7.5, GRAY)

    c.text(14, 334, "c   Measure four responses separately", 10.3, bold=True)
    c.text(454, 334, "No single fidelity score", 7.8, GRAY, anchor="end")
    modules = [(14, "Equivalent-view\nconsistency", "cos(a, p)", "Aligned representations", TEAL),
               (126, "Relative structure\ndiscrimination", "cos(a, p) − cos(a, n)", "Relative margin", CORAL),
               (238, "Prediction\nstability", "SD across views", "Fixed model + head", TEAL),
               (350, "Reference-label\nerror", "Reference prediction ↔ y", "MAE / RMSE", NAVY)]
    for x, title, metric, note, tone in modules:
        c.rect(x, 345, 104, 71, fill="white", stroke=LIGHT, radius=4)
        c.line(x + 9, 345, x + 95, 345, tone, 1.8)
        c.text(x + 52, 361, title, 8.7, NAVY, True, "middle")
        c.text(x + 52, 392, metric, 7.8 if x != 350 else 7.4, tone, anchor="middle")
        c.text(x + 52, 407, note, 7.2, GRAY, anchor="middle")
    c.text(234, 436, "Consistency, discrimination and predictive utility are different questions.", 9.1,
           NAVY, True, "middle")
    return c


def graphical_abstract(rows):
    c = Canvas(234, 126)
    c.text(8, 12, "Cut stability improves;", 9.2, bold=True)
    c.text(8, 24, "predictive gains remain uncertain.", 9.2, bold=True)
    c.text(8, 37, "Polymer relation supervision: A_eqs vs A_gcl", 7.1, TEAL, True)
    c.text(226, 45, "7 tasks · common records", 7.0, GRAY, anchor="end")
    c.line(84, 45, 84, 105, LIGHT, .7)
    c.text(43, 47, "Equivalent repeats", 7.0, GRAY, anchor="middle")
    c.molecule("anchor", "toc", 6, 49, 73)
    c.text(43, 78, "Periodic cut", 7.0, TEAL, anchor="middle")
    c.molecule("positive", "toc", 6, 82, 73)
    c.text(43, 115, "Same two-cell identity", 7.0, GRAY, anchor="middle")

    plot_x, plot_w, low, high = 152, 72, -20, 15
    xmap = lambda value: plot_x + (value - low) / (high - low) * plot_w
    c.line(xmap(0), 49, xmap(0), 104, GRAY, .7)
    for row, label, y, tone in zip(rows, ("Cut SD", "Traversal SD", "Reference RMSE"),
                                  (55, 77, 99), (TEAL, CORAL, GRAY)):
        c.text(91, y - 4, label, 7.2, tone, True)
        signed = f'{row["estimate_pct"]:+.2f}%'.replace("-", "−")
        c.text(91, y + 5, signed, 7.1, tone)
        left, center, right = (xmap(row[key]) for key in ("lower_pct", "estimate_pct", "upper_pct"))
        c.line(left, y, right, y, tone, 1.15)
        c.line(left, y - 2.2, left, y + 2.2, tone, .85)
        c.line(right, y - 2.2, right, y + 2.2, tone, .85)
        c.circle(center, y, 2.1, tone)
    c.line(plot_x, 104, plot_x + plot_w, 104, LIGHT, .65)
    for tick in (-20, 0, 15):
        c.line(xmap(tick), 104, xmap(tick), 107, GRAY, .65)
        c.text(xmap(tick), 113, str(tick).replace("-", "−"), 7.0, GRAY, anchor="middle")
    c.text(159, 123, "Relative change (%) · 95% CI", 7.0, GRAY, anchor="middle")
    return c


def powerpoint(canvas, path):
    import fitz
    from lxml import etree
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    from pptx.opc.package import Part
    from pptx.opc.packuri import PackURI
    from pptx.oxml.xmlchemy import OxmlElement
    from pptx.util import Pt

    rgb = lambda value: RGBColor.from_string(("#FFFFFF" if value == "white" else value).lstrip("#"))
    deck = Presentation()
    deck.slide_width, deck.slide_height = Pt(canvas.width), Pt(canvas.height)
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb("#FFFFFF")
    molecule_no = 0
    for o in canvas.objects:
        kind = o["kind"]
        if kind in ("rect", "circle"):
            if kind == "rect":
                shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if o["radius"] else MSO_SHAPE.RECTANGLE,
                                              Pt(o["x"]), Pt(o["y"]), Pt(o["w"]), Pt(o["h"]))
                if o["radius"]:
                    shape.adjustments[0] = o["radius"] / min(o["w"], o["h"])
            else:
                shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, Pt(o["x"] - o["r"]), Pt(o["y"] - o["r"]),
                                              Pt(2 * o["r"]), Pt(2 * o["r"]))
            shape.fill.solid()
            shape.fill.fore_color.rgb = rgb(o["fill"])
            if o["stroke"]:
                shape.line.color.rgb = rgb(o["stroke"])
                shape.line.width = Pt(o["width"])
            else:
                shape.line.fill.background()
        elif kind == "line":
            shape = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(o["x1"]), Pt(o["y1"]), Pt(o["x2"]), Pt(o["y2"]))
            shape.line.color.rgb = rgb(o["color"])
            shape.line.width = Pt(o["width"])
            if o["dash"]:
                shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        elif kind == "text":
            font = fitz.Font("hebo" if o["bold"] else "helv")
            width = font.text_length(o["text"], fontsize=o["size"]) + 2
            left = o["x"] - (width / 2 if o["anchor"] == "middle" else width if o["anchor"] == "end" else 0)
            shape = slide.shapes.add_textbox(Pt(left), Pt(o["y"] - o["size"] * .93), Pt(width), Pt(o["size"] * 1.5))
            tf = shape.text_frame
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.vertical_anchor = MSO_ANCHOR.TOP
            tf.auto_size = MSO_AUTO_SIZE.NONE
            tf.word_wrap = False
            p = tf.paragraphs[0]
            p.alignment = {"start": PP_ALIGN.LEFT, "middle": PP_ALIGN.CENTER, "end": PP_ALIGN.RIGHT}[o["anchor"]]
            p.space_before = p.space_after = Pt(0)
            p.text = o["text"]
            p.font.name, p.font.size, p.font.bold = FONT, Pt(o["size"]), o["bold"]
            p.font.color.rgb = rgb(o["color"])
        elif kind == "molecule":
            molecule_no += 1
            svg_path = CHEM / f'{o["role"]}_{o["variant"]}.svg'
            png_path = svg_path.with_suffix(".png")
            pic = slide.shapes.add_picture(str(png_path), Pt(o["x"]), Pt(o["y"]), Pt(o["w"]), Pt(o["h"]))
            # Native Office SVG with a RDKit-generated PNG fallback for older viewers.
            svg_part = Part(PackURI(f"/ppt/media/chemical_{molecule_no}.svg"), "image/svg+xml",
                            deck.part.package, svg_path.read_bytes())
            rel = slide.part.relate_to(svg_part, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
            ext_list = OxmlElement("a:extLst")
            ext = OxmlElement("a:ext")
            ext.set("uri", "{96DAC541-7B7A-43D3-8B79-37D633B846F1}")
            svg = etree.SubElement(ext, "{http://schemas.microsoft.com/office/drawing/2016/SVG/main}svgBlip",
                                   nsmap={"asvg": "http://schemas.microsoft.com/office/drawing/2016/SVG/main"})
            svg.set("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed", rel)
            ext_list.append(ext)
            pic._pic.blipFill.blip.append(ext_list)
    # PowerPoint's default theme adds drop shadows even to plain connectors.
    # Explicitly keep every object flat, matching the SVG/PDF appearance.
    for shape in slide.shapes:
        for ref in shape._element.xpath("./p:style/a:effectRef"):
            ref.set("idx", "0")
        shape._element.spPr.append(OxmlElement("a:effectLst"))
    slide.notes_slide.notes_text_frame.text = (
        "PECP 2D candidate. Labels, boxes, lines and data marks are native editable PowerPoint objects. "
        "Molecules are RDKit SVG pictures (PNG fallback), not native editable atom/bond objects. "
        "See CAPTIONS_AND_DESIGN.md and sources.json for actual chemistry, source intervals and claim limits. "
        "No new experiment or statistical interval is represented."
    )
    deck.save(path)


def export(canvas, stem):
    import fitz
    svg = canvas.svg()
    stem.with_suffix(".svg").write_text(svg, encoding="utf-8")
    with fitz.open(stream=svg.encode(), filetype="svg") as source:
        pdf_bytes = source.convert_to_pdf()
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        doc.save(stem.with_suffix(".pdf"))
        doc[0].get_pixmap(dpi=450, alpha=False).save(stem.with_suffix(".png"))
        doc[0].get_pixmap(dpi=150, alpha=False).save(stem.with_name(stem.name + "_reading_size").with_suffix(".png"))
    write_json(stem.with_suffix(".layout.json"), dict(width_pt=canvas.width, height_pt=canvas.height, objects=canvas.objects))
    powerpoint(canvas, stem.with_suffix(".pptx"))


def old_new_preview():
    import fitz
    sheets = fitz.open()
    for name, title in (("figure1_overview", "Overview"), ("toc_graphic", "Graphical abstract")):
        page = sheets.new_page(width=1036, height=555 if name.startswith("figure1") else 340)
        page.insert_text((24, 24), title + " | existing v0.3 and new 2D candidate", fontsize=16, fontname="hebo")
        page.insert_text((24, 51), "Existing v0.3 (unchanged)", fontsize=12)
        page.insert_text((536, 51), "New: RDKit + editable vector layout", fontsize=12)
        for x, path in ((24, ROOT / f"paper/revisions/v0.3_p4/figures/{name}.pdf"),
                        (536, OUT / f"{name}.pdf")):
            with fitz.open(path) as source:
                page.show_pdf_page(fitz.Rect(x, 65, x + 476, page.rect.height - 16), source, 0, keep_proportion=True)
        page.get_pixmap(dpi=130).save(OUT / f"{name}_old_vs_new.png")
    sheets.save(OUT / "old_vs_new.pdf")
    sheets.close()


def render():
    import fitz
    OUT.mkdir(parents=True, exist_ok=True)
    for path in CHEM.glob("*.svg"):
        with fitz.open(path) as svg:
            svg[0].get_pixmap(dpi=150).save(path.with_suffix(".png"))
    rows = effects()
    with (OUT / "graphical_abstract_data.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, canvas in (("figure1_overview", overview()), ("toc_graphic", graphical_abstract(rows))):
        export(canvas, OUT / name)
    old_new_preview()
    write_json(OUT / "sources.json", {
        "manuscript_basis": "paper/revisions/v0.3_p4/main.tex",
        "chemical_source": str(TRIPLETS.relative_to(ROOT)), "triplet_id": "triplet:5457",
        "statistical_source": str(INTERVALS.relative_to(ROOT)),
        "analysis_scope": "Secondary same-record analysis; 7 task cohorts, 4765 task-records, 2801 cross-task groups; five representation seeds and three nested head seeds.",
        "display_transform": "100 * expm1(saved paired log ratio), applied also to saved confidence limits",
        "script": "scripts/build_figures_v2_2d.py",
        "output_sizes_in": {"overview": [468 / 72, 446 / 72], "toc": [3.25, 1.75]},
        "output_resolution_dpi": 450,
        "execution": "CPU local; no sbatch, training, inference or interval resampling",
        "old_assets": "All previous figure files, manuscript sources and release ZIPs are unchanged.",
        "pptx_editability": "Native text, boxes, lines, points and interval bars; molecules are embedded RDKit SVGs with PNG fallback.",
    })
    print("RENDER: SVG/PDF/450-dpi PNG/PPTX plus old-new comparison and exact source table written")


def office_preview():
    import fitz
    preview = OUT / "pptx_preview"
    preview.mkdir(exist_ok=True)
    office = ROOT / ".tools/libreoffice/opt/libreoffice24.8/program/soffice"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(ROOT / ".tools/libreoffice/lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    with tempfile.TemporaryDirectory(prefix="office_", dir=preview) as temporary:
        command = [str(office), "-env:UserInstallation=" + Path(temporary).as_uri(), "--headless",
                   "--convert-to", "pdf:impress_pdf_Export", "--outdir", str(preview),
                   str(OUT / "figure1_overview.pptx"), str(OUT / "toc_graphic.pptx")]
        run = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=120)
    (preview / "libreoffice.log").write_text(run.stdout + run.stderr, encoding="utf-8")
    write_json(preview / "command.json", dict(command=command, returncode=run.returncode))
    run.check_returncode()
    for path in preview.glob("*.pdf"):
        with fitz.open(path) as doc:
            doc[0].get_pixmap(dpi=200).save(path.with_suffix(".png"))
    print("OFFICE: native editable slides rendered with existing local LibreOffice; see pptx_preview/")


def check():
    """Small figure-specific checks, using direct values and file comparisons."""
    import fitz
    from pptx import Presentation
    from zipfile import ZipFile

    results = {"scientific_inputs": "Existing triplet and saved intervals only", "figures": {}}
    for name, canvas, expected_molecules in (("figure1_overview", overview(), 3),
                                            ("toc_graphic", graphical_abstract(effects()), 2)):
        stem = OUT / name
        deck = Presentation(stem.with_suffix(".pptx"))
        expected_text = [o["text"] for o in canvas.objects if o["kind"] == "text"]
        actual_text = [s.text for s in deck.slides[0].shapes if s.has_text_frame and s.text]
        assert expected_text == actual_text, name
        with ZipFile(stem.with_suffix(".pptx")) as zipped:
            assert len([n for n in zipped.namelist() if n.startswith("ppt/media/") and n.endswith(".svg")]) == expected_molecules
        with fitz.open(stem.with_suffix(".pdf")) as doc:
            assert len(doc) == 1
            page = doc[0]
            assert abs(page.rect.width - canvas.width) < .05
            assert abs(page.rect.height - canvas.height) < .05
            assert not page.get_images(), "The candidate PDF should remain vector, including chemistry"
            outside = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        r = fitz.Rect(span["bbox"])
                        if r.x0 < -.2 or r.y0 < -.2 or r.x1 > canvas.width + .2 or r.y1 > canvas.height + .2:
                            outside.append(span["text"])
            assert not outside, (name, outside)
        with fitz.open(OUT / f"pptx_preview/{name}.pdf") as doc:
            assert len(doc) == 1
        results["figures"][name] = {
            "pdf_size_pt": [canvas.width, canvas.height], "pdf_embedded_raster_images": 0,
            "editable_text_objects": len(expected_text), "embedded_rdkit_svgs": expected_molecules,
            "smallest_label_pt": min(o["size"] for o in canvas.objects if o["kind"] == "text"),
            "text_outside_pdf_page": [], "office_render": "one page; inspect supplied preview",
        }
    with (OUT / "graphical_abstract_data.csv").open() as handle:
        saved = list(csv.DictReader(handle))
    for original, displayed in zip(effects(), saved):
        assert original["metric"] == displayed["metric"]
        for key in ("estimate_pct", "lower_pct", "upper_pct", "estimate_log", "lower_log", "upper_log"):
            assert original[key] == float(displayed[key])
    assert float(saved[2]["lower_pct"]) < 0 < float(saved[2]["upper_pct"])
    results["plotted_effects"] = "All three estimates and confidence limits match the saved source transform; RMSE CI crosses zero."
    with ZipFile(ROOT / "release/pecp_v0.3.zip") as original:
        for member in ("main.tex", "SI.tex", "figures/figure1_overview.pdf", "figures/toc_graphic.pdf"):
            assert original.read(member) == (ROOT / "paper/revisions/v0.3_p4" / member).read_bytes()
    results["prior_v03"] = "main.tex, SI.tex and both original figure PDFs remain byte-for-byte equal to the existing v0.3 archive."
    write_json(OUT / "delivery_check.json", results)
    print("CHECK: source effects, vector PDFs, page bounds, editable labels and original v0.3 files verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chemistry", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--office", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.chemistry:
        chemistry()
    if args.render:
        render()
    if args.office:
        office_preview()
    if args.check:
        check()


if __name__ == "__main__":
    main()
