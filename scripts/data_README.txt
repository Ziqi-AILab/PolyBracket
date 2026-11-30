Figure 2 and Figure 3 source data
=================================

Both figures are drawn only from these six CSV files. They are copied verbatim
from the archived 2026-11-07 / 2026-11-24 result export; nothing is edited here.

| file                            | original location (relative to pecp_结果与投稿_20261124/data) | used by |
|---------------------------------|------------------------------------------------------------------|---------|
| per_seed_metrics.csv            | results/statistics/draft_closure/geometry/per_seed_metrics.csv    | plot_figure2.py |
| equivalence_summary_by_seed.csv | transcribed_metrics/equivalence_summary_by_seed.csv               | plot_figure2.py |
| relation_control_comparisons.csv| ChemComm/sources/statistics/mechanism_controls/relation_control_comparisons.csv | plot_figure2.py |
| recognition_by_bond.csv         | ChemComm/new/analysis/structure/recognition_by_bond.csv           | plot_figure2.py |
| per_seed_head_task_metrics.csv  | results/statistics/draft_closure/property_bridge/per_seed_head_task_metrics.csv | plot_figure3.py |
| property_bridge_intervals.csv   | results/statistics/draft_closure/property_bridge/intervals.csv    | plot_figure3.py |

Reproduce
---------
    # matplotlib is installed outside the system interpreter:
    #   pip install --target <repo>/.tools/pylib matplotlib
    export PYTHONPATH=<repo>/.tools/pylib
    cd scripts
    python plot_figure2.py     # writes figure2.pdf / figure2.png here
    python plot_figure3.py     # writes figure3.pdf / figure3.png here; prints "ok 8.83 -1.15"

The printed pair `8.83 -1.15` must match the body text (+8.80% and -1.18%); it is
the aggregate atom-order prediction-SD change and the aggregate input-string
error change, both macro-averaged over the seven tasks.

Figure conventions
------------------
* Physical width is 3.27 in = 8.30 cm for both figures, the RSC single-column
  measure. The scale factor is therefore 1.00, so a source font size is also its
  effective printed size. The minimum used is 8.0 pt (tick labels 8.0 pt).
* Colours: TEAL #0f8b8d (the boundary-shift / PECP side), CORAL #d1495b (the
  ASC side and the atom-order axis), GREY #7d8a97 (neutral guides), INK #22282b.
* Panel letters are placed with `annotate(... offset points)` so they cannot fall
  off the canvas when a panel spans the full width.
* No number in either figure is typed by hand; every value is read from the CSVs
  above and every aggregate is recomputed inside the script.
