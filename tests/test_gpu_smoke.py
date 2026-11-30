from __future__ import annotations

import runpy
import subprocess
from pathlib import Path

import pytest


PROJECT = Path(__file__).resolve().parents[1]
SMOKE_ROOT = PROJECT / "slurm/smoke"


def test_smoke_slurm_scripts_use_stage_specific_single_gpu_resources() -> None:
    expected = {
        "continued_pretraining_A0.sbatch": ("gpu4090", "run_4090_pretraining_smoke.py"),
        "continued_pretraining_A_eqs.sbatch": (
            "gpu4090",
            "run_4090_pretraining_smoke.py",
        ),
        "a800_evaluation_forward.sbatch": ("gpua800", "run_a800_evaluation_smoke.py"),
        "a800_adaptation_lora.sbatch": ("gpua800", "--method lora"),
        "a800_adaptation_full.sbatch": ("gpua800", "--method full"),
        "a800_periogt_external.sbatch": ("gpua800", "external-prepare"),
        "a800_grin_external.sbatch": ("gpua800", "--baseline grin"),
        "a800_chemprop_baseline.sbatch": ("gpua800", "downstream baseline"),
        "a800_transpolymer_external.sbatch": (
            "gpua800",
            "--baseline transpolymer",
        ),
    }
    assert {path.name for path in SMOKE_ROOT.glob("*.sbatch")} == set(expected)
    for name, (partition, entrypoint) in expected.items():
        path = SMOKE_ROOT / name
        text = path.read_text(encoding="utf-8")
        assert f"#SBATCH --partition={partition}" in text
        assert text.count("#SBATCH --gpus=1") == 1
        assert "#SBATCH --qos=" not in text
        assert "sbatch " not in text
        assert 'PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"' in text
        assert entrypoint in text
        subprocess.run(["bash", "-n", str(path)], check=True, capture_output=True)


def test_4090_controller_uses_formal_runner_and_resume_checkpoint() -> None:
    namespace = runpy.run_path(str(PROJECT / "scripts/run_4090_pretraining_smoke.py"))
    command = namespace["_training_command"](
        project_root=PROJECT,
        arm="A_eqs",
        seed=13,
        learning_rate=3e-5,
        pi1m_path=Path("pi1m.parquet"),
        model_checkpoint=Path("chemberta"),
        relation_path=Path("relations.parquet"),
        run_id="smoke",
        output_dir=Path("output"),
        micro_batch_size=8,
        gradient_accumulation=32,
        resume=Path("resume_source.pt"),
        stop_after_optimizer_steps=2,
    )
    rendered = " ".join(command)
    assert "scripts/run_pretraining.py" in rendered
    assert "--max-length 256" in rendered
    assert "--micro-batch-size 8" in rendered
    assert "--gradient-accumulation 32" in rendered
    assert "--relation-path relations.parquet" in rendered
    assert "--resume resume_source.pt" in rendered
    assert "--stop-after-optimizer-steps 2" in rendered


def test_checkpoint_progress_reads_optimizer_scheduler_and_token_state(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    namespace = runpy.run_path(str(PROJECT / "scripts/run_4090_pretraining_smoke.py"))
    checkpoint = tmp_path / "state.pt"
    torch.save(
        {
            "model": {"weight": torch.tensor([1.0])},
            "optimizer": {"state": {0: {"step": torch.tensor(2)}}},
            "scheduler": {"last_epoch": 2},
            "training_state": {
                "arm": "A_eqs",
                "seed": 13,
                "epoch": 1,
                "global_step": 2,
                "non_padding_tokens": 456,
            },
            "projection": {"weight": torch.tensor([1.0])},
        },
        checkpoint,
    )
    progress = namespace["_checkpoint_progress"](checkpoint)
    assert progress == {
        "arm": "A_eqs",
        "seed": 13,
        "epoch": 1,
        "optimizer_steps": 2,
        "non_padding_tokens": 456,
        "optimizer_state_entries": 1,
        "scheduler_last_epoch": 2,
        "relation_projection_present": True,
    }


@pytest.mark.parametrize(
    "script",
    ("run_4090_pretraining_smoke.py", "run_a800_evaluation_smoke.py"),
)
def test_smoke_entrypoints_expose_help_without_requiring_a_gpu(script: str) -> None:
    result = subprocess.run(
        [str(PROJECT / ".conda/env/bin/python"), str(PROJECT / "scripts" / script), "--help"],
        cwd=PROJECT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "engineering" in result.stdout.lower() or "one-batch" in result.stdout.lower()
