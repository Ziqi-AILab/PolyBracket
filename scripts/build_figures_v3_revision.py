#!/usr/bin/env python3
"""Integrate finished v3 figures into a separate v0.4 manuscript; no experiment runs."""
from __future__ import annotations

import argparse
from collections import Counter
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "paper/revisions/v0.3_p4"
ART = ROOT / "paper/figures_v3"
NEW = ROOT / "paper/revisions/v0.4_figures"
ARCHIVE = ROOT / "release/pecp_v0.4.zip"

CAPTIONS = {
"fig:overview": r"""Structural relations, controlled comparisons, and separate readouts.
(a) A recorded PI1M triplet illustrates an anchor, an alternative periodic cut,
and a matched real distinct structure. The first two share the operational
two-cell identity; the negative is an observed record, not a known single-edge
edit. Attachment markers denote repeat boundaries.
(b) Three parallel comparisons vary initialization, mask location, and
positive-relation source within one architecture and tokenizer, with independently
trained weights. A\textsubscript{eqs} and A\textsubscript{gcl} share observed
negatives, projection and relation loss, and anchor/step/view budgets, not
necessarily total FLOPs.
(c) Equivalent-view consistency, relative discrimination, prediction stability,
and reference-label error are distinct measurements. Only the last compares a
reference prediction with a retained property label. RDKit draws the recorded
structures; the surrounding two-dimensional layout is explanatory.
Table~\ref{tab:arms} gives all seven conditions.""",
"fig:structure": r"""Equivalent-view response and relative structural discrimination.
Panel (a) shows descriptive positive and negative cosine means as paired points.
Five-seed A\textsubscript{eqs}--A\textsubscript{gcl} effects are separated
(b--d) by positive-relation family and (e) by explicit connection-edit control.
Intervals use the existing 10,000 paired representation-seed/anchor resamples.
Accuracy and retrieval changes are percentage points, not relative percentages.
A larger margin does not imply a lower negative cosine. Panel (f) compares the
full and equivalence-only objectives on periodic cuts using three shared seeds;
cosine, margin, and accuracy are shown on separate axes, with descriptive means
and no new intervals. This component control is distinct from the five-seed
comparison. Complete metrics and intervals appear in
Tables~\siref{tab:si-geometry} and \siref{tab:si-relation-controls}.""",
"fig:bridge": r"""Stability and true error on the same eligible records.
A\textsubscript{eqs}/A\textsubscript{gcl} effects are shown separately for
periodic-cut prediction SD, traversal prediction SD, and original-reference
RMSE. Colors identify these three responses, not significance. Negative
percentages indicate lower SD or RMSE for A\textsubscript{eqs}. The two SD
panels share a scale; RMSE has a separate scale. Diamonds show task-equal
aggregates. Each task has its own common-record subset; totals are 4,765
task-records and 2,801 cross-task structure groups, not a seven-label panel for
every polymer. Intervals use the existing 10,000 paired hierarchical resamples
with shared structure-group draws across tasks and three heads nested within
each of five representation seeds. The aggregate RMSE interval crossing zero
and the Egb subset improvement are both retained. These are secondary analyses.""",
"fig:utility": r"""Task-level frozen effects (a--c), LoRA outcomes (d--e), and
full-versus-LoRA sensitivity (f). The upper and lower sections distinguish
frozen representations from secondary adaptation results. Negative changes
indicate lower error. Nominal 95\% intervals use the completed hierarchical
analyses, with five representation seeds and three nested head/adaptation runs.
For (d--f), new trainable modules were constructed before setting the adaptation
seed, so their random initialization is not matched across conditions.
Diamonds identify the existing task-equal LoRA aggregates; no new aggregate
tests are introduced. SI Table~\siref{tab:si-original} gives all completed intervals.""",
"fig:origins": r"""Origins of the observed responses. Molecular and random
initialization are compared at six observed anchor-token checkpoints, separating
early learning from the training endpoint. The RDKit inset illustrates attachment
neighborhoods on the same recorded repeat unit used in Figure~\ref{fig:overview};
distance zero denotes the real atom adjacent to an attachment marker.
Boundary-local effects compare A\textsubscript{att} with A0 at distances 0, 1,
2, and interior positions. Paired NLL intervals are distinguished from
descriptive trajectory summaries. The primary conditions have five representation
seeds; matched-random and permuted-boundary controls use the three shared seeds.
Observed anchor tokens exclude the extra clean relation views and do not
measure total FLOPs.""",
"fig:cost": r"""Measured workflow latency and error on seven task-specific
slices at batch size 1. All 77 model--task measurements retain their coordinates;
leader labels do not shift points. Measurements use one A800 but retain
workflow-specific precision and inputs (PECP FP32/256; TransPolymer FP64/512).
The horizontal axis is median prepared-input end-to-end time per record,
including transfer and prediction, excluding offline preprocessing, loading,
and writing. Restored-baseline errors describe this timing slice and do not
replace Tables~\ref{tab:performance} and \ref{tab:external}. Timing passes are
not independent models. Batch-32 and detailed resource measurements are in
the Supporting Information.""",
"fig:lowdata": r"""Complete declared low-data curves for EA/IP family OOD and
Egc/Xc group OOD. All seven conditions use fixed colors and line/marker styles.
Lower fractions summarize five fixed nested group subsamples, with heads nested
within representations; the full training set is used once. Lines connect
descriptive means and carry no newly computed intervals. Fixed C is not cloned
into five independently pretrained references.""",
"fig:retention": r"""Retention and layerwise response. Token-weighted and
atom-group-equal ZINC NLL are shown as separate dot plots. Molecular-property
log error ratios relative to C use a zero-centered color scale, distinct from
the method-color legend. Layerwise cosine is measured on 1,880 polymer test
anchors; layer 0 is the embedding output. These are descriptive seed summaries,
not new significance tests. A scratch model does not share C's initial coordinate
system, so low cross-model cosine is not a quantitative measure of forgetting.
Polymer-anchor drift is not a ZINC retention measurement.""",
"fig:batch32": r"""Cost--error comparison at batch size 32 for the same task
slices as main Figure 6, with matching method styles and per-task error scales.
Horizontal values are median prepared-input end-to-end batch times divided by
each batch's actual record count, not single-request latencies. All eleven
measured workflows are retained on all seven tasks at their original coordinates.
Prediction errors are those of the measured models, including the separate
recovered baseline fits.""",
}

OLD_ARTWORK = """The overview and TOC artwork were generated using an OpenAI image-generation
interface whose model version was not exposed. Exact structure inserts use
the recorded PSMILES and RDKit, and numerical panels use the completed result
tables. Generated art does not create relation labels, property values or
experimental evidence. Text and figures remain subject to author review and
the target journal's final submission policies."""
NEW_ARTWORK = """The figures in this revision use deterministic RDKit two-dimensional drawings
of recorded structures and editable vector layouts. Numerical panels are drawn
from the existing completed result tables; no new experimental values or
confidence intervals were generated for this figure revision. The previous
image-generated overview/TOC backgrounds are not used in the current manuscript.
The formal TOC is a conceptual graphic; a separate numerical summary is provided
as presentation artwork, not an additional main-text figure. Coding and editorial
assistance does not constitute independent experimental or chemical validation.
Text and figures remain subject to author review and the target journal's final
submission policies."""

OLD_MAIN_ARTWORK = """results, and generate conceptual artwork. Chemical structure inserts and
numerical plots were produced from the recorded data using deterministic
chemical drawing and plotting code. The image-generation interface did not
expose a model version. This development manuscript requires author review;
no expert relation adjudication is claimed."""
NEW_MAIN_ARTWORK = """results, and assist figure-layout and plotting code. The current figures use
recorded structures drawn with RDKit and deterministic vector layouts and
numerical plots. Earlier image-generated conceptual backgrounds are not used
in this revision. This development manuscript requires author review;
no expert relation adjudication is claimed."""


def replace_caption(text, label, body):
    matches = 0
    def update(match):
        nonlocal matches
        block = match.group()
        if rf"\label{{{label}}}" not in block:
            return block
        start = block.index(r"\caption{") + len(r"\caption{")
        label_start = block.index(rf"\label{{{label}}}")
        end = block.rfind("}", start, label_start)
        matches += 1
        return block[:start] + body + block[end:]
    result = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", update, text, flags=re.S)
    if matches != 1:
        raise ValueError(f"Expected one figure caption: {label}; found {matches}")
    return result


def table_blocks(text):
    return re.findall(r"\\begin\{(table|longtable)\}(.*?)\\end\{\1\}", text, flags=re.S)


def prepare():
    NEW.mkdir(parents=True, exist_ok=True)
    # Preserve inherited scientific supplementary materials and historical issue notes.
    for directory in ("reproducibility", "review"):
        shutil.copytree(OLD / directory, NEW / directory, dirs_exist_ok=True)
    for name in ("references.bib", "build.sh"):
        shutil.copy2(OLD / name, NEW / name)
    (NEW / "figures").mkdir(exist_ok=True)
    for path in (OLD / "figures").glob("*.pdf"):
        replacement = ART / path.name
        if not replacement.is_file():
            raise FileNotFoundError(replacement)
        shutil.copy2(replacement, NEW / "figures" / path.name)
    notes = NEW / "figure_revision"
    notes.mkdir(exist_ok=True)
    checks = {}
    for name in ("main.tex", "SI.tex"):
        before = (OLD / name).read_text()
        after = before
        for label, body in CAPTIONS.items():
            if rf"\label{{{label}}}" in after:
                after = replace_caption(after, label, body)
        if name == "main.tex":
            cost_figure = r"\includegraphics[width=\linewidth]{figures/figure6_cost_error.pdf}"
            after = after.replace(cost_figure, cost_figure + "\n" + r"\captionsetup{font=small,skip=4pt}")
            if OLD_MAIN_ARTWORK not in after:
                raise ValueError("Review the original Main artwork disclosure before replacement")
            after = after.replace(OLD_MAIN_ARTWORK, NEW_MAIN_ARTWORK)
        if name == "SI.tex":
            if OLD_ARTWORK not in after:
                raise ValueError("The original SI artwork paragraph has changed; review it before replacement")
            after = after.replace(OLD_ARTWORK, NEW_ARTWORK)
        if table_blocks(before) != table_blocks(after):
            raise ValueError(f"Unexpected table change: {name}")
        checks[name] = {"tables_unchanged": True, "table_count": len(table_blocks(before)),
                        "figure_references": re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", after)}
        (NEW / name).write_text(after)
        (notes / f"{name}.diff").write_text("".join(difflib.unified_diff(
            before.splitlines(keepends=True), after.splitlines(keepends=True),
            fromfile="v0.3/" + name, tofile="v0.4/" + name)))
    (notes / "source_consistency.json").write_text(json.dumps(checks, indent=2) + "\n")
    for name in ("CAPTIONS_AND_DESIGN.md", "README.md", "figure_checks.json"):
        if (ART / name).is_file():
            shutil.copy2(ART / name, notes / name)
    (NEW / "README_OVERLEAF.md").write_text(
        "# PECP v0.4 — figure revision\n\n"
        "The complete `main.tex` and `SI.tex` compile independently using `build.sh` (latexmk). "
        "This revision replaces all ten manuscript figures and updates their captions/artwork description. "
        "Original scientific tables, statistical comparisons, bibliography, and substantive text are unchanged.\n\n"
        "`figure_revision/` documents this change. `review/` contains inherited historical P4 notes; "
        "they describe v0.3, not new v0.4 checks. `artwork/` contains editable sources, candidate previews, "
        "and a separate numerical presentation summary. This is not scientific-freeze approval.\n")


def compile_sources():
    import fitz
    log_root = NEW / "figure_revision/build_logs"
    log_root.mkdir(parents=True, exist_ok=True)
    log_dir = log_root / f"attempt_{len(list(log_root.glob('attempt_*'))) + 1:02d}"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join((str(ROOT / ".tools/perl/bin"),
                                  str(ROOT / ".tools/texlive/bin/x86_64-linux"), env["PATH"]))
    env["TEXMFHOME"] = str(ROOT / ".tools/texlive-user/texmf")
    reports = []
    with tempfile.TemporaryDirectory(prefix="compile_", dir=log_dir) as temporary:
        clean = Path(temporary)
        for name in ("main.tex", "SI.tex", "references.bib"):
            shutil.copy2(NEW / name, clean / name)
        shutil.copytree(NEW / "figures", clean / "figures")
        for stem in ("main", "SI"):
            command = ["latexmk", "-pdf", "-bibtex", "-interaction=nonstopmode", "-halt-on-error", stem + ".tex"]
            result = subprocess.run(command, cwd=clean, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (log_dir / f"{stem}_command.log").write_text(result.stdout)
            result.check_returncode()
            log = (clean / f"{stem}.log").read_text(errors="replace")
            (log_dir / f"{stem}.log").write_text(log)
            issues = re.findall(r"^!.*$|(?:Reference|Citation)[^\n]*undefined|There were undefined[^\n]*|Overfull[^\n]*|Float too large[^\n]*", log, re.M)
            shutil.copy2(clean / f"{stem}.pdf", NEW / f"{stem}.pdf")
            with fitz.open(NEW / f"{stem}.pdf") as pdf:
                pages = len(pdf)
            reports.append({"document": stem, "command": command, "exit_code": result.returncode,
                            "log_directory": str(log_dir.relative_to(NEW)),
                            "pages": pages, "layout_or_reference_warnings": issues})
        si_aux = (clean / "SI.aux").read_text()
        labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}", si_aux))
        main_text = (NEW / "main.tex").read_text()
        embedded = dict(re.findall(r"\\@namedef\{siref@([^}]+)\}\{([^}]+)\}", main_text))
        mismatches = {key: [embedded.get(key), labels.get(key)]
                      for key in set(re.findall(r"\\siref\{([^}]+)\}", main_text))
                      if embedded.get(key) != labels.get(key)}
        if mismatches:
            raise ValueError(f"SI reference mismatch: {mismatches}")
    (NEW / "figure_revision/build_summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps(reports, indent=2))
    if any(row["layout_or_reference_warnings"] for row in reports):
        raise RuntimeError("Review the recorded LaTeX layout/reference warnings before packaging")


def package():
    source = NEW / "artwork/source"
    (source / "scripts").mkdir(parents=True, exist_ok=True)
    (source / "configs/figures").mkdir(parents=True, exist_ok=True)
    for name in ("figure_v3_common.py", "figure_v3_effects.py", "figure_v3_context.py", "figure_v3_concepts.py",
                 "build_figures_v3.py", "build_figures_v3_revision.py", "check_figures_v3.py",
                 "build_figures_v2_2d.py"):
        shutil.copy2(ROOT / "scripts" / name, source / "scripts" / name)
    shutil.copy2(ROOT / "configs/figures/style.yaml", source / "configs/figures/style.yaml")
    shutil.copytree(ART, NEW / "artwork", dirs_exist_ok=True)
    # Artifacts are preserved; only transient compiler and Python caches are omitted.
    with ZipFile(ARCHIVE, "w", ZIP_DEFLATED) as archive:
        for path in sorted(NEW.rglob("*")):
            rel = path.relative_to(NEW)
            if not path.is_file() or any(part in {"__pycache__", ".pytest_cache"} for part in rel.parts):
                continue
            if path.suffix in {".aux", ".pyc", ".fls", ".fdb_latexmk"}:
                continue
            archive.write(path, rel)
    print(f"Packaged {ARCHIVE} ({ARCHIVE.stat().st_size / 1024**2:.2f} MiB)")


def verify_package():
    """Compile the actual packaged sources in a new local temporary directory."""
    import fitz
    log_dir = NEW / "figure_revision/package_check"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join((str(ROOT / ".tools/perl/bin"),
                                  str(ROOT / ".tools/texlive/bin/x86_64-linux"), env["PATH"]))
    env["TEXMFHOME"] = str(ROOT / ".tools/texlive-user/texmf")
    records = []
    with ZipFile(ARCHIVE) as archive, tempfile.TemporaryDirectory(prefix="unpacked_", dir=log_dir) as temporary:
        clean = Path(temporary)
        names = ["main.tex", "SI.tex", "references.bib"] + ["figures/" + p.name for p in (NEW / "figures").glob("*.pdf")]
        for name in names:
            assert archive.read(name) == (NEW / name).read_bytes(), name
            archive.extract(name, clean)
        for stem in ("main", "SI"):
            assert archive.read(stem + ".pdf") == (NEW / (stem + ".pdf")).read_bytes()
            command = ["latexmk", "-pdf", "-bibtex", "-interaction=nonstopmode", "-halt-on-error", stem + ".tex"]
            result = subprocess.run(command, cwd=clean, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (log_dir / f"{stem}_command.log").write_text(result.stdout)
            result.check_returncode()
            log = (clean / f"{stem}.log").read_text(errors="replace")
            issues = re.findall(r"^!.*$|(?:Reference|Citation)[^\n]*undefined|There were undefined[^\n]*|Overfull[^\n]*|Float too large[^\n]*", log, re.M)
            assert not issues, (stem, issues)
            with fitz.open(clean / f"{stem}.pdf") as rebuilt, fitz.open(NEW / f"{stem}.pdf") as delivered:
                assert len(rebuilt) == len(delivered)
                assert [p.get_text() for p in rebuilt] == [p.get_text() for p in delivered]
                records.append({"document": stem, "pages": len(rebuilt), "exit_code": result.returncode,
                                "text_matches_delivered_pdf": True, "layout_or_reference_warnings": issues})
                for i, page in enumerate(delivered):
                    captions = re.findall(r"Figure\s+(?:S)?\d+:", page.get_text())
                    if captions or (stem == "main" and "For Table of Contents Only" in page.get_text()):
                        page.get_pixmap(dpi=110, alpha=False).save(log_dir / f"{stem}_page_{i+1:02d}.png")
    (log_dir / "summary.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "compile", "package", "verify", "all"), default="all")
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        prepare()
    if args.stage in ("compile", "all"):
        compile_sources()
    if args.stage in ("package", "all"):
        package()
    if args.stage in ("verify", "all"):
        verify_package()
        package()


if __name__ == "__main__":
    main()
