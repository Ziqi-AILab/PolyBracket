#!/usr/bin/env python3
"""Run a real ChemBERTa optimizer/checkpoint/resume smoke on one RTX 4090.

This is an engineering check only.  It deliberately uses the formal model,
sequence length, effective batch size, optimizer, and training runner, but only
256 PI1M anchors per epoch.  Its metrics are not PECP scientific results.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from polyfid.models import arm_spec
from polyfid.paths import load_paths


def _cuda_device(expected: str) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("the continued-pretraining smoke requires a CUDA device")
    name = torch.cuda.get_device_name(0)
    if expected.lower() not in name.lower():
        raise RuntimeError(f"expected an {expected} node, but CUDA reports {name}")
    properties = torch.cuda.get_device_properties(0)
    return {
        "name": name,
        "capability": list(torch.cuda.get_device_capability(0)),
        "total_memory_bytes": int(properties.total_memory),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
    }


def _checkpoint_progress(path: Path) -> dict[str, Any]:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["training_state"]
    scheduler = payload.get("scheduler", {})
    return {
        "arm": str(state["arm"]),
        "seed": int(state["seed"]),
        "epoch": int(state["epoch"]),
        "optimizer_steps": int(state["global_step"]),
        "non_padding_tokens": int(state["non_padding_tokens"]),
        "optimizer_state_entries": int(len(payload["optimizer"].get("state", {}))),
        "scheduler_last_epoch": int(scheduler.get("last_epoch", -1)),
        "relation_projection_present": "projection" in payload,
    }


def _load_parameter_states(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = {
        str(name): value.detach().clone()
        for name, value in payload["model"].items()
        if torch.is_floating_point(value)
    }
    projection = {
        str(name): value.detach().clone()
        for name, value in payload.get("projection", {}).items()
        if torch.is_floating_point(value)
    }
    del payload
    gc.collect()
    return model, projection


def _first_changed_parameter(
    before: dict[str, Any], after: dict[str, Any]
) -> dict[str, Any] | None:
    import torch

    for name, before_value in before.items():
        after_value = after[name]
        if not torch.equal(before_value, after_value):
            maximum_change = float(
                (after_value.float() - before_value.float()).abs().max().item()
            )
            return {"name": name, "maximum_absolute_change": maximum_change}
    return None


def _training_command(
    *,
    project_root: Path,
    arm: str,
    seed: int,
    learning_rate: float,
    pi1m_path: Path,
    model_checkpoint: Path,
    relation_path: Path,
    run_id: str,
    output_dir: Path,
    micro_batch_size: int,
    gradient_accumulation: int,
    resume: Path | None = None,
    stop_after_optimizer_steps: int | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(project_root / "scripts/run_pretraining.py"),
        "--arm",
        arm,
        "--seed",
        str(seed),
        "--learning-rate",
        str(learning_rate),
        "--pi1m-path",
        str(pi1m_path),
        "--model-checkpoint",
        str(model_checkpoint),
        "--epochs",
        "3",
        "--max-length",
        "256",
        "--micro-batch-size",
        str(micro_batch_size),
        "--gradient-accumulation",
        str(gradient_accumulation),
        "--max-train-rows",
        "256",
        "--max-validation-rows",
        "32",
        "--run-id",
        run_id,
        "--stage",
        "pilot",
        "--output-dir",
        str(output_dir),
    ]
    if arm_spec(arm).needs_relation_views:
        command.extend(("--relation-path", str(relation_path)))
    if resume is not None:
        command.extend(("--resume", str(resume)))
    if stop_after_optimizer_steps is not None:
        command.extend(
            ("--stop-after-optimizer-steps", str(stop_after_optimizer_steps))
        )
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("A0", "A_eqs"), required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--pi1m-path", type=Path)
    parser.add_argument("--model-checkpoint", type=Path)
    parser.add_argument("--relation-path", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = load_paths()
    project_root = paths.project_root
    pi1m_path = args.pi1m_path or (
        paths.project_root / "data/derived/pi1m_periodic_identity.parquet"
    )
    model_checkpoint = args.model_checkpoint or (
        paths.shared_model_root / "chemberta_100m_mlm"
    )
    relation_path = args.relation_path or (
        project_root / "data/relations/train/smoke_20000/pi1m_triplets.parquet"
    )
    job_label = os.environ.get("SLURM_JOB_ID", "manual")
    run_label = args.run_id or f"gpu_smoke_{args.arm}_seed-{args.seed}_{job_label}"
    run_id = f"smoke/4090/{run_label}"
    output = args.output or project_root / "runs/smoke/4090" / run_label
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = paths.checkpoint_root / "dev" / run_id

    device = _cuda_device("4090")
    micro_batch_size = 8 if args.arm == "A_eqs" else 16
    gradient_accumulation = 256 // micro_batch_size
    started = time.time()

    first_command = _training_command(
        project_root=project_root,
        arm=args.arm,
        seed=args.seed,
        learning_rate=args.learning_rate,
        pi1m_path=pi1m_path,
        model_checkpoint=model_checkpoint,
        relation_path=relation_path,
        run_id=run_id,
        output_dir=output / "before_resume",
        micro_batch_size=micro_batch_size,
        gradient_accumulation=gradient_accumulation,
        stop_after_optimizer_steps=2,
    )
    subprocess.run(first_command, cwd=project_root, check=True)
    last_checkpoint = checkpoint_dir / "last.pt"
    before = _checkpoint_progress(last_checkpoint)
    if before["optimizer_steps"] != 2:
        raise RuntimeError(
            f"expected two optimizer steps before resume, observed {before['optimizer_steps']}"
        )
    resume_source = checkpoint_dir / "resume_source_step_002.pt"
    if resume_source.exists():
        raise FileExistsError(
            f"smoke run ID already contains a resume source: {resume_source}"
        )
    last_checkpoint.rename(resume_source)

    resumed_command = _training_command(
        project_root=project_root,
        arm=args.arm,
        seed=args.seed,
        learning_rate=args.learning_rate,
        pi1m_path=pi1m_path,
        model_checkpoint=model_checkpoint,
        relation_path=relation_path,
        run_id=run_id,
        output_dir=output / "after_resume",
        micro_batch_size=micro_batch_size,
        gradient_accumulation=gradient_accumulation,
        resume=resume_source,
    )
    subprocess.run(resumed_command, cwd=project_root, check=True)
    after = _checkpoint_progress(last_checkpoint)
    if after["optimizer_steps"] != before["optimizer_steps"] + 1:
        raise RuntimeError("resumed run did not advance by one optimizer step")
    if after["non_padding_tokens"] <= before["non_padding_tokens"]:
        raise RuntimeError("resumed run did not advance the non-padding token count")

    before_model, before_projection = _load_parameter_states(resume_source)
    after_model, after_projection = _load_parameter_states(last_checkpoint)
    model_change = _first_changed_parameter(before_model, after_model)
    if model_change is None:
        raise RuntimeError("the resumed optimizer step did not change a model parameter")
    projection_change = _first_changed_parameter(before_projection, after_projection)
    if args.arm == "A_eqs" and projection_change is None:
        raise RuntimeError("the resumed A_eqs step did not change the projection head")

    report = {
        "engineering_smoke_only": True,
        "paper_evidence": False,
        "arm": args.arm,
        "seed": args.seed,
        "runner_run_id": run_id,
        "device": device,
        "effective_anchor_batch_size": micro_batch_size * gradient_accumulation,
        "max_length": 256,
        "train_rows_per_epoch": 256,
        "validation_rows": 32,
        "before_resume": before,
        "after_resume": after,
        "changed_model_parameter": model_change,
        "changed_projection_parameter": projection_change,
        "resume_source": str(resume_source),
        "completed_checkpoint": str(last_checkpoint),
        "final_model": str(checkpoint_dir / "final_model"),
        "output": str(output),
        "wall_seconds": time.time() - started,
    }
    report_path = output / "smoke_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
