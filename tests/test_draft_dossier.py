"""Check the two descriptive additions, not a new scientific test matrix."""
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/update_draft_result_dossier.py"
HELPERS = runpy.run_path(str(SCRIPT))


def test_decomposition_reads_negative_cosine_directly(tmp_path):
    for method in ["A_gcl", "A_eqs"]:
        for seed in HELPERS["REPRESENTATION_SEEDS"]:
            path = tmp_path / f"results/metrics/fidelity/relations/{method}_seed-{seed}/triplet_metrics.parquet"
            path.parent.mkdir(parents=True)
            pd.DataFrame({"anchor_positive_cosine": [.8, .9], "anchor_negative_cosine": [.7, .8],
                          "topology_margin": [.1, .1]}).to_parquet(path)
    result = HELPERS["relation_cosine_decomposition"](tmp_path)
    assert len(result) == 10
    assert result.n_anchors.eq(2).all()
    np.testing.assert_allclose(result.anchor_negative_cosine, .75)
    np.testing.assert_allclose(result.anchor_positive_cosine - result.anchor_negative_cosine, result.topology_margin)
    assert all((tmp_path / source).is_file() for source in result.source)


def test_non_ip_description_averages_log_ratios_without_new_intervals(tmp_path):
    path = tmp_path / "results/statistics/completed_experiments/task_bootstrap.csv"
    path.parent.mkdir(parents=True)
    rows = []
    for candidate, baseline in [("A0_lora", "B0_lora"), ("A_eqs_lora", "B_eqs_lora")]:
        for task, estimate in [("EA", -.1), ("EGC", 0), ("XC", .04), ("IP", -.9)]:
            rows.append(dict(analysis_family="lora", candidate=candidate, baseline=baseline, task=task, estimate=estimate))
    pd.DataFrame(rows).to_csv(path, index=False)
    result = HELPERS["lora_non_ip_description"](tmp_path)
    assert result.n_tasks.tolist() == [3, 3]
    assert result.tasks.tolist() == ["EA,EGC,XC", "EA,EGC,XC"]
    assert result.mean_log_error_ratio.iloc[0] == pytest.approx(-.02)
    assert result.relative_error_percent.iloc[0] == pytest.approx(100 * np.expm1(-.02))
    assert not any(column.startswith("ci_") for column in result.columns)
