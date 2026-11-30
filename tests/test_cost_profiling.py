import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from polyfid.evaluation.cost_profiling import CostBackend, batch_indices, generate_timing_jobs, measure_backend, method_order, prediction_agreement, refresh_amortized_percentiles, summarize_measurements


def test_method_shuffle_is_fixed_and_complete() -> None:
    first = method_order("EGC")
    assert first == method_order("EGC")
    assert len(first) == len(set(first)) == 11
    assert first != method_order("EEA")
    assert len(method_order("EGC", cached_head=True)) == 7


@pytest.mark.parametrize("regime", ["compute_only", "prepared_input_end_to_end"])
def test_full_test_passes_and_warmup_are_separate(regime: str) -> None:
    calls = []
    backend = CostBackend("fake", [str(index) for index in range(5)], lambda ids: ids, lambda value: value,
        lambda value: calls.append(len(value)) or value.astype(float), lambda value: value + 10, {})
    ticks = iter(np.arange(10000, dtype=float) * 0.01)
    rows, prediction = measure_backend(backend, batch_size=2, regime=regime, warmup_batches=20, passes=10,
        synchronize=lambda: None, clock=lambda: next(ticks), to_numpy=lambda value: value)
    assert len(calls) == 20 + 10 * 3
    assert len(rows) == 30
    assert sum(row["batch_records"] for row in rows) == 50
    np.testing.assert_array_equal(prediction, np.arange(5) + 10)
    summary = summarize_measurements(rows)
    assert summary["measured_record_instances"] == 50
    assert summary["batch_latency_median_ms"] == pytest.approx(10)
    assert summary["throughput_records_per_second"] == pytest.approx(50 / 0.3)


def test_timing_windows_exclude_preparation_only_for_compute() -> None:
    events = []
    def event(name, value):
        events.append(name)
        return value
    backend = CostBackend("fake", ["a"], lambda _: event("collate", np.array([1.])), lambda value: event("transfer", value), lambda value: event("forward", value), lambda value: event("inverse", value), {})
    ticks = iter([0., 1.])
    measure_backend(backend, batch_size=1, regime="compute_only", warmup_batches=0, passes=1,
        synchronize=lambda: events.append("sync"), clock=lambda: event("clock", next(ticks)), to_numpy=lambda value: event("return", value))
    assert events == ["collate", "transfer", "sync", "clock", "forward", "sync", "clock", "return", "inverse"]


def test_prediction_agreement_does_not_accept_wrong_weights() -> None:
    assert prediction_agreement(np.array([1.0000001]), np.array([1.]))["matches"]
    with pytest.raises(ValueError, match="selected-state reference"):
        prediction_agreement(np.array([2.]), np.array([1.]))


def test_p95_is_amortized_by_actual_batch_records() -> None:
    summary = summarize_measurements([
        {"seconds": 0.032, "batch_records": 32},
        {"seconds": 0.016, "batch_records": 4},
    ])
    assert summary["batch_latency_p95_ms"] == pytest.approx(31.2)
    assert summary["amortized_latency_p95_ms_per_record"] == pytest.approx(3.85)
    single = summarize_measurements([{"seconds": value, "batch_records": 1} for value in (0.001, 0.004)])
    assert single["batch_latency_p95_ms"] == single["amortized_latency_p95_ms_per_record"]


def test_refresh_enriches_summaries_without_rewriting_measurements(tmp_path: Path) -> None:
    method_root = tmp_path / "cached-head/egc/A0"
    method_root.mkdir(parents=True)
    timing_path = method_root / "batch_timings.csv"
    pd.DataFrame([
        {"seconds": 0.032, "batch_records": 32, "batch_size": 32, "regime": "compute_only"},
        {"seconds": 0.016, "batch_records": 4, "batch_size": 32, "regime": "compute_only"},
    ]).to_csv(timing_path, index=False)
    original = timing_path.read_bytes()
    measurement = {"batch_size": 32, "regime": "compute_only", "batch_latency_p95_ms": 31.2}
    report = {"status": "complete", "method": "A0", "measurements": [measurement]}
    (method_root / "summary.json").write_text(json.dumps(report))
    (method_root.parent / "summary.json").write_text(json.dumps({"methods": [report]}))
    assert refresh_amortized_percentiles(tmp_path) == {"method_summaries": 1, "measurements": 1}
    assert timing_path.read_bytes() == original
    updated = pd.read_csv(method_root / "timing_summary.csv").iloc[0]
    assert updated["amortized_latency_p95_ms_per_record"] == pytest.approx(3.85)
    assert updated["batch_latency_p95_ms"] == 31.2
    nested = json.loads((method_root.parent / "summary.json").read_text())["methods"][0]
    assert nested["measurements"][0]["amortized_latency_p95_ms_per_record"] == pytest.approx(3.85)


def test_generate_seven_gpu_jobs_and_no_cpu_sbatch(tmp_path: Path) -> None:
    result = generate_timing_jobs(tmp_path, tmp_path / "recovery.tsv", tmp_path / "results")
    scripts = Path(result["job_list"]).read_text().splitlines()
    assert len(scripts) == 7
    for path in scripts:
        script = Path(path).read_text()
        assert "--gres=gpu:a800:1" in script
        assert "--time=01:00:00" in script
        assert "--mode gpu" in script
        assert "cached-head" not in script
        assert "#SBATCH --qos" not in script
