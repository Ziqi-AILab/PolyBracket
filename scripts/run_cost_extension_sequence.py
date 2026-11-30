#!/usr/bin/env python3
"""Continue approved recovery/profiling jobs in order using the project submitter."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import time

from polyfid.io import atomic_write_text


PROJECT = Path(__file__).resolve().parents[1]


def complete_json(path: Path) -> bool:
    return path.is_file() and json.loads(path.read_text()).get("status") == "complete"


def restored(row: dict) -> bool:
    return all(Path(row[name]).is_file() for name in ("prediction_path", "selected_model_path", "scaler_path", "reload_check_path"))


def accepted(path: Path) -> dict[str, str]:
    result = {}
    if path.exists():
        with path.open() as handle:
            for row in csv.reader(handle, delimiter="\t"):
                if len(row) > 1:
                    match = re.search(r"Submitted batch job (\d+)", row[1])
                    if match:
                        result[row[0]] = match.group(1)
    return result


def check_failed_jobs(jobs: dict[str, str]) -> None:
    if not jobs:
        return
    result = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(jobs.values()), "--format=JobIDRaw,State,ExitCode"],
                            check=True, capture_output=True, text=True)
    failures = []
    for line in result.stdout.splitlines():
        parts = line.split("|")
        if len(parts) >= 2 and parts[1].split()[0] in {"FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "NODE_FAIL", "BOOT_FAIL", "PREEMPTED"}:
            failures.append(line)
    if failures:
        raise RuntimeError("Cost extension job needs attention: " + "; ".join(failures))


def run(project: Path, preparation_service: str | None, poll_seconds: int) -> None:
    root = project / "runs/manifests/cost_recovery"
    with (root / "baseline_recovery_manifest.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    tasks = list(dict.fromkeys(row["task"] for row in rows))
    ledger = root / "cost_extension.accepted.tsv"
    status_path = project / "runs/cost_recovery/sequence_status.json"
    sequence_log = project / "logs/cost_extension_submissions.log"
    qos = os.environ["TARGET_QOS"]
    if qos != "16gpus":
        raise ValueError("This approved extension uses TARGET_QOS=16gpus")
    while True:
        submitted = accepted(ledger)
        check_failed_jobs(submitted)
        if preparation_service:
            state = subprocess.run(["systemctl", "--user", "show", preparation_service, "--property=ActiveState", "--value"],
                                   check=True, text=True, capture_output=True).stdout.strip()
            if state == "failed":
                raise RuntimeError(f"Local preparation failed: {preparation_service}")
        egc_profile = complete_json(project / "results/metrics/workflow_cost/gpu/egc/summary.json")
        allowed = rows if egc_profile else [row for row in rows if row["task"] == "EGC"]
        ready = []
        for row in allowed:
            if row["script"] in submitted or restored(row):
                continue
            if row["method"] == "periogt" and not complete_json(Path(row["cache_dir"]) / "run.json"):
                continue
            ready.append(row["script"])
        for task in tasks:
            if task != "EGC" and not egc_profile:
                continue
            task_rows = [row for row in rows if row["task"] == task]
            script = str(project / f"slurm/generated/workflow_cost/workflow_cost_{task.lower()}.sbatch")
            if all(restored(row) for row in task_rows) and script not in submitted and not complete_json(project / f"results/metrics/workflow_cost/gpu/{task.lower()}/summary.json"):
                ready.append(script)
        if ready:
            selected = root / "ready_jobs.txt"
            atomic_write_text("\n".join(ready) + "\n", selected)
            environment = {**os.environ, "TARGET_QOS": qos, "SUBMIT_LOG": str(sequence_log), "ACCEPTED_LIST": str(ledger)}
            subprocess.run(["bash", str(project / "scripts/submit_slurms_limited.sh"), str(selected)],
                           cwd=project, env=environment, check=True)
            submitted = accepted(ledger)
        profile_count = sum(complete_json(project / f"results/metrics/workflow_cost/gpu/{task.lower()}/summary.json") for task in tasks)
        report = {"updated_at": datetime.now().astimezone().isoformat(), "status": "complete" if profile_count == len(tasks) else "running",
                  "phase": "all_tasks" if egc_profile else "egc_integration", "qos": qos,
                  "restored": sum(restored(row) for row in rows), "recovery_total": len(rows),
                  "profiled_tasks": profile_count, "profiling_total": len(tasks), "submitted_jobs": submitted,
                  "accepted_ledger": str(ledger), "submission_log": str(sequence_log)}
        atomic_write_text(json.dumps(report, indent=2) + "\n", status_path)
        print(json.dumps({key: report[key] for key in ("updated_at", "status", "phase", "restored", "profiled_tasks")}), flush=True)
        if report["status"] == "complete":
            subprocess.run([str(project / ".conda/env/bin/python"), "scripts/analyze_workflow_costs.py"], cwd=project, check=True)
            subprocess.run([str(project / ".conda/env/bin/python"), "scripts/update_draft_result_dossier.py"], cwd=project, check=True)
            return
        time.sleep(poll_seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--preparation-service")
    parser.add_argument("--poll-seconds", type=int, default=300)
    args = parser.parse_args()
    try:
        run(args.project_root, args.preparation_service, args.poll_seconds)
    except Exception as error:
        path = args.project_root / "runs/cost_recovery/sequence_status.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        record.update(status="failed", error=str(error), updated_at=datetime.now().astimezone().isoformat())
        atomic_write_text(json.dumps(record, indent=2) + "\n", path)
        raise
