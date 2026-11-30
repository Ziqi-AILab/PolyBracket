#!/usr/bin/env python3
"""Build only the independent v3 artwork, without training or statistical resampling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["figure1_overview", "figure2_structural_response", "figure3_same_record_bridge",
         "figure4_predictive_utility", "figure5_initialization_boundary", "figure6_cost_error",
         "supp_low_data_curves", "supp_retention_and_drift", "supp_cost_error_batch32", "toc_graphic"]


def previews(project, output):
    import fitz
    from PIL import Image, ImageOps

    comparison = fitz.open()
    preview_dir = output / "previews"
    preview_dir.mkdir(exist_ok=True)
    for name in NAMES:
        before = project / "paper/revisions/v0.3_p4/figures" / f"{name}.pdf"
        after = output / f"{name}.pdf"
        with fitz.open(before) as old, fitz.open(after) as new:
            page = comparison.new_page(width=1000, height=640)
            page.insert_text((24, 25), name.replace("_", " "), fontsize=14)
            page.insert_text((24, 48), "v0.3 (unchanged)", fontsize=10)
            page.insert_text((514, 48), "v0.4 | 2D / unified style", fontsize=10)
            page.show_pdf_page(fitz.Rect(24, 65, 486, 622), old, 0, keep_proportion=True)
            page.show_pdf_page(fitz.Rect(514, 65, 976, 622), new, 0, keep_proportion=True)
            page.get_pixmap(dpi=120, alpha=False).save(preview_dir / f"{name}_comparison.png")
            new[0].get_pixmap(dpi=150, alpha=False).save(preview_dir / f"{name}_reading.png")
        with Image.open(preview_dir / f"{name}_reading.png") as im:
            ImageOps.grayscale(im).save(preview_dir / f"{name}_grayscale.png")
    comparison.save(output / "old_vs_new.pdf")
    comparison.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "chemistry", "numerical", "concepts", "office", "previews"], default="all")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--science-python", type=Path)
    parser.add_argument("--publishing-python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output_dir.resolve() if args.output_dir else project / "paper/figures_v3"
    science = args.science_python or project / ".conda/env/bin/python"
    publishing = args.publishing_python
    output.mkdir(parents=True, exist_ok=True)
    records = []
    common_args = ["--project-root", str(project), "--output-dir", str(output)]
    stages = {
        "chemistry": [(science, "figure_v3_concepts.py", ["--chemistry"])],
        "numerical": [(science, "figure_v3_effects.py", []), (science, "figure_v3_context.py", [])],
        "concepts": [(publishing, "figure_v3_concepts.py", ["--render"])],
        "office": [(publishing, "figure_v3_concepts.py", ["--office"])],
    }
    selected = list(stages) + ["previews"] if args.stage == "all" else [args.stage]
    for stage in selected:
        if stage == "previews":
            previews(project, output)
            continue
        for interpreter, script, options in stages[stage]:
            command = [str(interpreter), "-B", str(project / "scripts" / script), *options, *common_args]
            print("RUN:", " ".join(command), flush=True)
            result = subprocess.run(command, cwd=project, text=True, capture_output=True)
            print(result.stdout, end="", flush=True)
            if result.stderr:
                print(result.stderr, end="", file=sys.stderr, flush=True)
            records.append({"stage": stage, "command": command, "returncode": result.returncode,
                            "stdout": result.stdout, "stderr": result.stderr})
            (output / f"commands_{args.stage}.json").write_text(json.dumps(records, indent=2) + "\n")
            result.check_returncode()


if __name__ == "__main__":
    main()
