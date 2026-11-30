import pandas as pd
import json
import numpy as np

from polyfid.analysis.cost_accounting import (
    allocation_table, gpu_count, resource_family, pretraining_allocations,
    nondominated_mask, research_cpu_records, recipe_components, profiling_tables,
    stage_name, TASKS,
)


def test_gpu_count_does_not_double_count_typed_and_total_gpu():
    assert gpu_count("cpu=8,gres/gpu=1,gres/gpu:a800=1") == 1
    assert gpu_count("gres/gpu:4090=2") == 2
    assert gpu_count("cpu=8") == 0
    assert resource_family("gpua800", "gres/gpu=1") == "A800"


def test_cancelled_unstarted_and_resumed_allocations_remain_distinct():
    sources = pd.DataFrame([
        {"job_id": "1", "script": "formal_A0_seed42.sbatch", "log": ""},
        {"job_id": "2", "script": "formal_A0_seed42.sbatch", "log": ""},
        {"job_id": "3", "script": "formal_A0_seed42.sbatch", "log": ""},
    ])
    accounting = pd.DataFrame([
        {"JobIDRaw": "1", "JobName": "formal", "Partition": "gpu4090", "AllocTRES": "gres/gpu=1", "State": "FAILED", "ElapsedRaw": "3600", "Submit": "2026-10-01T00:00:00", "Start": "2026-10-01T00:10:00"},
        {"JobIDRaw": "2", "JobName": "formal", "Partition": "gpu4090", "AllocTRES": "gres/gpu=1", "State": "COMPLETED", "ElapsedRaw": "1800", "Submit": "2026-10-01T02:00:00", "Start": "2026-10-01T02:10:00"},
        {"JobIDRaw": "3", "JobName": "formal", "Partition": "gpu4090", "AllocTRES": "", "State": "CANCELLED", "ElapsedRaw": "0", "Submit": "2026-10-01T03:00:00", "Start": "Unknown"},
    ])
    result = allocation_table(sources, accounting)
    assert result.allocated_gpu_hours.tolist() == [1.0, 0.5, 0.0]
    assert result.queue_wait_seconds.iloc[0] == 600
    assert pd.isna(result.queue_wait_seconds.iloc[2])
    allocations = pretraining_allocations(None, result)
    selected = allocations.loc[allocations.method.eq("A0") & allocations.representation_seed.eq(42)].iloc[0]
    assert selected.allocated_4090_hours == 1.5
    assert selected.other_state_hours == 1.0
    assert selected.failed_or_interrupted_hours == 1.0
    assert "not separable" in selected.history_class


def test_scheduler_outcomes_separate_terminated_from_live_queue():
    states = ["COMPLETED", "FAILED", "CANCELLED by 2652", "TIMEOUT", "RUNNING", "PENDING"]
    sources = pd.DataFrame([{"job_id": str(i), "script": "formal_A0_seed42.sbatch", "log": ""}
                            for i in range(len(states))])
    accounting = pd.DataFrame([
        {"JobIDRaw": str(i), "JobName": "formal", "Partition": "gpu4090", "AllocTRES": "gres/gpu=1" if state != "PENDING" else "",
         "State": state, "ElapsedRaw": "0" if state == "PENDING" else "3600", "Submit": "2026-10-01T00:00:00",
         "Start": "Unknown" if state == "PENDING" else "2026-10-01T00:10:00"}
        for i, state in enumerate(states)])
    table = allocation_table(sources, accounting)
    assert table.State.tolist() == states
    assert table.allocation_outcome.tolist() == ["completed", "failed_or_interrupted", "failed_or_interrupted",
                                                "failed_or_interrupted", "running", "pending"]
    row = pretraining_allocations(None, table).query("method == 'A0' and representation_seed == 42").iloc[0]
    assert row.failed_or_interrupted_hours == 3.0
    assert row.running_hours == 1.0
    assert row.pending_hours == 0.0
    assert row.other_state_hours == 4.0  # Legacy aggregate, not all terminated time.


def test_pareto_scope_keeps_unknown_cost_unknown():
    table = pd.DataFrame({"cost": [1, 2, 3, np.nan], "error": [2, 1, 3, .1]})
    frontier = nondominated_mask(table, "cost", "error")
    assert frontier.iloc[:3].tolist() == [True, True, False]
    assert pd.isna(frontier.iloc[3])
    assert stage_name("slurm/generated/workflow_cost/egc.sbatch") == "cost_extension"


def test_cpu_account_sums_saved_timers_without_imputing_missing(tmp_path):
    manifest = tmp_path / "runs/manifests/frozen_probes/frozen_probe_manifest.tsv"
    manifest.parent.mkdir(parents=True)
    output = tmp_path / "cost"
    output.mkdir()
    prediction = tmp_path / "prediction.parquet"
    record = prediction.with_suffix(".run_record.json")
    record.write_text(json.dumps({"method": "A0", "resources": {"device": "cpu", "wall_seconds": 9}}))
    pd.DataFrame([
        {"arm": "A0", "task": "EGC", "representation_seed": 42, "head_seeds": "11,22,33", "output": str(prediction)},
        {"arm": "A0", "task": "EGC", "representation_seed": 42, "head_seeds": "11,22,33", "output": str(prediction)},
        {"arm": "A0", "task": "EGB", "representation_seed": 42, "head_seeds": "11,22,33", "output": str(tmp_path / "missing.parquet")},
    ]).to_csv(manifest, sep="\t", index=False)
    records = research_cpu_records(tmp_path, output, workers=1)
    selected = records.loc[records.role.eq("frozen_probe")]
    assert len(selected) == 2  # A repeated manifest pointer is not a second execution.
    assert selected.timer_available.sum() == 1
    assert selected.wall_seconds.sum() == 9
    assert pd.isna(selected.loc[selected.task.eq("EGB"), "wall_seconds"].iloc[0])
    totals = pd.read_csv(output / "research_cpu_cost.csv")
    assert totals.loc[totals.role.eq("frozen_probe"), "missing_timers"].iloc[0] == 1


def test_reuse_charges_shared_model_once_and_preserves_three_head_bundle(tmp_path):
    recipes = [{"role": "shared_encoder_cache", "method": "A0", "wall_seconds": 100}]
    recipes += [{"role": "frozen_head_fit", "method": "A0", "task": task.upper(), "record_path": "record.json",
                 "coverage": "three-head bundle", "wall_seconds": 9} for task in TASKS]
    pretraining = pd.DataFrame([{"method": "A0", "representation_seed": 42, "allocated_4090_hours": 1.5}])
    components, reuse = recipe_components(tmp_path, pd.DataFrame(recipes), pretraining, pd.DataFrame())
    assert components.task_three_head_bundle_cpu_seconds.tolist() == [9] * 7
    assert components.single_head_training_seconds.isna().all()
    assert reuse.shared_pi1m_allocated_4090_hours.iloc[0] == 1.5
    assert reuse.shared_embedding_superset_observed_a800_seconds.iloc[0] == 100
    assert reuse.seven_task_three_head_bundle_cpu_seconds.iloc[0] == 63
    assert reuse.amortized_pi1m_4090_hours_per_task.iloc[0] == 1.5 / 7
    assert reuse.mean_three_head_bundle_cpu_seconds_per_task.iloc[0] == 9
    assert pd.isna(reuse.mean_task_fit_a800_hours_per_task.iloc[0])
    assert pd.isna(reuse.seven_task_only_embedding_a800_seconds.iloc[0])


def test_profile_performance_uses_actual_profile_state_and_matching_head(tmp_path):
    directory = tmp_path / "results/metrics/workflow_cost/gpu/egc/A0"
    directory.mkdir(parents=True)
    reference = tmp_path / "reference.parquet"
    pd.DataFrame({"sample_id": ["a", "b", "a", "b"], "split": ["test"] * 4,
                  "head_seed": [11, 11, 22, 22], "y_true": [0, 0, 100, 100]}).to_parquet(reference)
    pd.DataFrame({"sample_id": ["a", "b"], "batch_size": [1, 1],
                  "regime": ["compute_only"] * 2, "y_pred": [1., 1.]}).to_parquet(directory / "restored_predictions.parquet")
    summary = {"status": "complete", "method": "A0", "task": "EGC", "mode": "gpu", "device_name": "A800",
               "head_seed": 11, "test_records": 2, "reference_predictions": str(reference),
               "measurements": [{"batch_size": 1, "regime": "compute_only", "peak_allocated_bytes": 1024 ** 3,
                                 "amortized_latency_median_ms_per_record": 1.5}]}
    (directory / "summary.json").write_text(json.dumps(summary))
    measurements, setup = profiling_tables(tmp_path)
    assert len(measurements) == len(setup) == 1
    assert measurements.rmse.iloc[0] == 1.0
    assert measurements.latency_error_nondominated.iloc[0]
    assert measurements.peak_allocated_gib.iloc[0] == 1
