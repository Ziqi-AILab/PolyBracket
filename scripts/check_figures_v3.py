#!/usr/bin/env python3
"""Check figure exports and source-value preservation, without new statistics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import fitz
from PIL import Image
from pptx import Presentation

from build_figures_v3 import NAMES


def check(root: Path, output: Path):
    report = {"scope": "Figure-only export checks; no scientific resampling or model execution.",
              "figures": [], "slides": []}
    for name in NAMES + ["numerical_summary"]:
        for suffix in ("svg", "pdf", "png"):
            assert (output / f"{name}.{suffix}").is_file(), (name, suffix)
        with fitz.open(output / f"{name}.pdf") as document:
            assert len(document) == 1, name
            page = document[0]
            width, height = page.rect.width / 72, page.rect.height / 72
            expected_width = 3.25 if name == "toc_graphic" else 4.5 if name == "numerical_summary" else 6.5
            assert abs(width - expected_width) < .015, (name, width)
            assert not page.get_images(), (name, "unexpected raster in vector PDF")
            outside = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        rect = fitz.Rect(span["bbox"])
                        if not (page.rect + (-.5, -.5, .5, .5)).contains(rect):
                            outside.append(span["text"])
            assert not outside, (name, outside)
        with Image.open(output / f"{name}.png") as im:
            assert abs(im.width - width * 600) <= 2 and abs(im.height - height * 600) <= 2, (name, im.size)
            dimensions = list(im.size)
        report["figures"].append({"name": name, "inches": [width, height],
                                  "png_pixels": dimensions, "vector_pdf": True,
                                  "text_inside_page": True})
    for name in ("figure1_overview", "toc_graphic", "numerical_summary"):
        presentation = Presentation(output / f"{name}.pptx")
        assert len(presentation.slides) == 1
        texts = [shape.text for shape in presentation.slides[0].shapes
                 if shape.has_text_frame and shape.text]
        layout = json.loads((output / f"{name}.layout.json").read_text())
        objects = layout["objects"] if isinstance(layout, dict) else layout
        expected = [obj["text"] for obj in objects if obj["kind"] == "text"]
        assert texts == expected, name
        report["slides"].append({"name": name, "editable_text_objects": len(texts),
                                 "native_text_matches_vector_source": True})
    with Image.open(output / "toc_graphic.tiff") as im:
        assert im.size == (1950, 1050), im.size
    numerical = output / "data/numerical_source_check.json"
    report["numerical_source_check"] = json.loads(numerical.read_text()) if numerical.exists() else "pending"
    (output / "figure_checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    check(args.project_root, args.output_dir or args.project_root / "paper/figures_v3")
