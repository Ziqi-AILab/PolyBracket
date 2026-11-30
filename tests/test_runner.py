from __future__ import annotations

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")

from polyfid.data.mlm import MLMExample
from polyfid.masking import AtomTokenGroup
from polyfid.paths import ProjectPaths
from polyfid.training.runner import PretrainingRunConfig, run_pretraining


class FakeTokenizer:
    mask_token_id = 9

    def pad(self, rows, *, padding, return_tensors):
        width = max(len(row["input_ids"]) for row in rows)
        values = {}
        for field, pad_value in (
            ("input_ids", 0),
            ("attention_mask", 0),
            ("special_tokens_mask", 1),
        ):
            values[field] = torch.tensor(
                [list(row[field]) + [pad_value] * (width - len(row[field])) for row in rows]
            )
        return values


class FakeMLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = torch.nn.Embedding(12, 8)
        self.output = torch.nn.Linear(8, 12)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        return {"logits": self.output(self.embedding(input_ids))}


def _example(sample_id: str) -> MLMExample:
    return MLMExample(
        sample_id=sample_id,
        text="*CC*",
        input_ids=(1, 3, 4, 2),
        attention_mask=(1, 1, 1, 1),
        special_tokens_mask=(1, 0, 0, 1),
        groups=(
            AtomTokenGroup(0, (1,), 0),
            AtomTokenGroup(1, (2,), 1),
        ),
    )


def test_fake_training_step_writes_resumable_state(tmp_path, monkeypatch):
    import polyfid.training.runner as runner

    rows = [
        {"sample_id": "a", "canonical_psmiles": "*CC*", "split": "train"},
        {"sample_id": "b", "canonical_psmiles": "*CC*", "split": "train"},
    ]
    examples = {"a": _example("a"), "b": _example("b")}
    monkeypatch.setattr(runner, "_count_tokens_and_rows", lambda *args: (2, 8, 0))
    monkeypatch.setattr(
        runner,
        "iter_encoded_mlm_examples",
        lambda values, tokenizer, max_length, skipped: (
            examples[row["sample_id"]] for row in values
        ),
    )
    monkeypatch.setattr(
        runner,
        "_validation_mlm",
        lambda *args, **kwargs: {"validation_mlm_loss": 1.0, "validation_supervised_tokens": 2.0},
    )
    paths = ProjectPaths(tmp_path, tmp_path / "data", tmp_path / "models", tmp_path / "checkpoints")
    build = SimpleNamespace(model=FakeMLM(), tokenizer=FakeTokenizer())
    config = PretrainingRunConfig(
        arm="A0",
        seed=42,
        learning_rate=1e-4,
        pi1m_path=rows,
        model_checkpoint="fake",
        paths=paths,
        epochs=1,
        micro_batch_size=32,
        gradient_accumulation=8,
        shuffle_buffer=8,
        boundary_fraction=0.65,
        interior_fraction=0.25,
        checkpoint_dir=tmp_path / "explicit-checkpoint",
    )
    result = run_pretraining(config, model_build=build)
    assert result.status == "complete"
    assert result.optimizer_steps == 1
    assert result.non_padding_tokens == 8
    assert Path(result.checkpoint_dir) == tmp_path / "explicit-checkpoint"
    last = Path(result.checkpoint_dir) / "last.pt"
    assert last.exists()
    assert Path(result.metrics_path).exists()
    assert Path(result.run_record_path).exists()
    resources = json.loads(Path(result.run_record_path).read_text())["resources"]
    assert resources["total_parameters"] == 204
    assert resources["trainable_parameters"] == 204
    assert resources["tokens_per_second"] > 0
    assert resources["peak_cuda_memory_mb"] >= 0
    assert resources["gpu_hours"] >= 0
    assert resources["optimizer"] == "adamw"
    assert resources["scheduler"] == "linear"
    assert resources["precision"] == "bf16"

    resumed_build = SimpleNamespace(model=FakeMLM(), tokenizer=FakeTokenizer())
    resumed = run_pretraining(
        PretrainingRunConfig(**{**config.__dict__, "resume_path": last, "run_id": "resume"}),
        model_build=resumed_build,
    )
    assert resumed.optimizer_steps == 1
    assert resumed.non_padding_tokens == 8


def test_optimizer_boundary_stop_and_resume_keeps_planned_schedule(
    tmp_path, monkeypatch
):
    import polyfid.training.runner as runner

    rows = [
        {"sample_id": "a", "canonical_psmiles": "*CC*", "split": "train"},
        {"sample_id": "b", "canonical_psmiles": "*CC*", "split": "train"},
    ]
    examples = {"a": _example("a"), "b": _example("b")}
    monkeypatch.setattr(runner, "_count_tokens_and_rows", lambda *args: (2, 8, 0))
    monkeypatch.setattr(
        runner,
        "iter_encoded_mlm_examples",
        lambda values, tokenizer, max_length, skipped: (
            examples[row["sample_id"]] for row in values
        ),
    )
    monkeypatch.setattr(
        runner,
        "_validation_mlm",
        lambda *args, **kwargs: {
            "validation_mlm_loss": 1.0,
            "validation_supervised_tokens": 2.0,
        },
    )
    paths = ProjectPaths(
        tmp_path,
        tmp_path / "data",
        tmp_path / "models",
        tmp_path / "checkpoints",
    )
    checkpoint_dir = tmp_path / "resume-checkpoint"
    common = dict(
        arm="A0",
        seed=42,
        learning_rate=1e-4,
        pi1m_path=rows,
        model_checkpoint="fake",
        paths=paths,
        epochs=3,
        micro_batch_size=32,
        gradient_accumulation=8,
        shuffle_buffer=8,
        checkpoint_dir=checkpoint_dir,
        run_id="optimizer-boundary-resume",
    )
    partial = run_pretraining(
        PretrainingRunConfig(**common, stop_after_optimizer_steps=2),
        model_build=SimpleNamespace(model=FakeMLM(), tokenizer=FakeTokenizer()),
    )
    assert partial.status == "partial"
    assert partial.optimizer_steps == 2
    assert partial.non_padding_tokens == 16

    metrics_path = Path(partial.metrics_path)
    with metrics_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"epoch": 1, "optimizer_step": 99}) + "\n")
        stream.write(json.dumps({"epoch": 1, "validation_mlm_loss": 99.0}) + "\n")

    resume_source = checkpoint_dir / "resume_source.pt"
    (checkpoint_dir / "last.pt").rename(resume_source)
    completed = run_pretraining(
        PretrainingRunConfig(**common, resume_path=resume_source),
        model_build=SimpleNamespace(model=FakeMLM(), tokenizer=FakeTokenizer()),
    )
    assert completed.status == "complete"
    assert completed.optimizer_steps == 3
    assert completed.non_padding_tokens == 24
    payload = torch.load(checkpoint_dir / "last.pt", weights_only=False)
    assert payload["training_state"]["epoch"] == 3
    assert payload["scheduler"]["last_epoch"] == 3
    metric_rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [
        row["optimizer_step"] for row in metric_rows if "optimizer_step" in row
    ] == [1, 2, 3]
    assert [
        row["epoch"] for row in metric_rows if "validation_mlm_loss" in row
    ] == [0, 1, 2]


def test_final_model_directory_is_not_published_after_interrupted_copy(
    tmp_path, monkeypatch
):
    import polyfid.training.runner as runner

    staging_dir = tmp_path / "node-local"
    staging_dir.mkdir()
    destination = tmp_path / "shared" / "final_model"

    class Saveable:
        def __init__(self, filename):
            self.filename = filename

        def save_pretrained(self, path):
            (Path(path) / self.filename).write_text("complete", encoding="utf-8")

    def interrupted_copy(source, target):
        Path(target).mkdir(parents=True)
        (Path(target) / "partial").write_text("partial", encoding="utf-8")
        raise OSError("simulated final-model copy failure")

    monkeypatch.setenv("SLURM_TMPDIR", str(staging_dir))
    monkeypatch.setattr(runner.shutil, "copytree", interrupted_copy)
    with pytest.raises(OSError, match="simulated final-model copy failure"):
        runner._save_hf_model(
            Saveable("model.safetensors"),
            Saveable("tokenizer.json"),
            None,
            destination,
            write_lock_path=destination.parent / ".checkpoint-write.lock",
        )

    assert not destination.exists()
    assert not destination.with_name(f".{destination.name}.tmp").exists()
    assert list(staging_dir.iterdir()) == []


def test_pretraining_entry_reads_arm_declarations(tmp_path):
    namespace = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/run_pretraining.py")
    )
    arms_path = tmp_path / "arms.yaml"
    arms_path.write_text(
        "reference_arm:\n"
        "  id: C\n"
        "trained_arms:\n"
        "  - id: A0\n"
        "controls:\n"
        "  recipes: [matched_random_masking]\n",
        encoding="utf-8",
    )
    loaded = namespace["_load_and_validate_arm_config"](arms_path, "A0")
    assert namespace["_declared_arm_ids"](loaded) == {
        "C",
        "A0",
        "matched_random_masking",
    }
    with pytest.raises(ValueError, match="not declared"):
        namespace["_load_and_validate_arm_config"](arms_path, "A_eqs")
