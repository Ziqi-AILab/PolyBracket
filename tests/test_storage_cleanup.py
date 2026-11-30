from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/cleanup_approved_storage_20261002.py"
SPEC = importlib.util.spec_from_file_location("storage_cleanup", SCRIPT)
cleanup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cleanup)


def test_compaction_preserves_all_non_optimizer_payload(tmp_path: Path) -> None:
    path = tmp_path / "token-050.pt"
    payload = {
        "model": {"weight": torch.arange(12, dtype=torch.float32).reshape(3, 4)},
        "projection": {"weight": torch.ones(2, 3)},
        "optimizer": {"state": {0: {"exp_avg": torch.ones(3, 4)}}},
        "training_state": {"arm": "A_eqs", "seed": 42, "non_padding_tokens": 1234},
        "torch_random_state": torch.get_rng_state(),
        "scheduler": {"last_epoch": 7, "_last_lr": [0.00003]},
    }
    torch.save(payload, path)
    result = cleanup.compact_checkpoint(path)
    restored = torch.load(path, map_location="cpu", weights_only=False)
    del payload["optimizer"]
    cleanup.assert_preserved(payload, restored)
    assert result["retained_payload_equal"]
    assert cleanup.compact_checkpoint(path)["action"] == "already_compact"


def test_final_checkpoint_not_a_compaction_target(tmp_path: Path) -> None:
    path = tmp_path / "token-100.pt"
    torch.save({"model": {}, "optimizer": {"state": {}}}, path)
    with pytest.raises(ValueError, match="Not an approved early checkpoint"):
        cleanup.compact_checkpoint(path)
    assert "optimizer" in torch.load(path, weights_only=False)
