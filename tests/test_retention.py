from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")

from polyfid.evaluation.retention import evaluate_molecular_mlm_retention


class _Tokenizer:
    is_fast = True
    mask_token_id = 9

    def __call__(self, text, **kwargs):
        if text != "CCO":
            raise AssertionError(text)
        return {
            "input_ids": [1, 3, 4, 5, 2],
            "attention_mask": [1, 1, 1, 1, 1],
            "special_tokens_mask": [1, 0, 0, 0, 1],
            "offset_mapping": [(0, 0), (0, 1), (1, 2), (2, 3), (0, 0)],
        }

    def pad(self, rows, *, padding, return_tensors):
        return {
            key: torch.tensor([row[key] for row in rows])
            for key in ("input_ids", "attention_mask")
        }


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=12)

    def forward(self, input_ids, attention_mask=None, return_dict=True):
        logits = torch.zeros((*input_ids.shape, 12), device=input_ids.device)
        logits[..., 3] = 1.0
        return {"logits": logits}


def test_fixed_uniform_retention_masks_whole_atom_groups() -> None:
    details, summary = evaluate_molecular_mlm_retention(
        _Model(),
        _Tokenizer(),
        ["z1", "z2"],
        ["CCO", "CCO"],
        seed=7,
        mask_probability=0.34,
        batch_size=2,
        device="cpu",
    )
    assert summary["records_scored"] == 2
    assert summary["masked_atom_groups"] == 4
    assert summary["supervised_tokens"] == 4
    assert details.groupby("sample_id")["atom_group_id"].nunique().eq(2).all()
    second_details, second_summary = evaluate_molecular_mlm_retention(
        _Model(),
        _Tokenizer(),
        ["z1", "z2"],
        ["CCO", "CCO"],
        seed=7,
        mask_probability=0.34,
        batch_size=1,
        device="cpu",
    )
    assert details[["sample_id", "token_position"]].equals(
        second_details[["sample_id", "token_position"]]
    )
    assert summary["token_mean_nll"] == second_summary["token_mean_nll"]


def test_uniform_mlm_reads_actual_token_progress_from_checkpoint(tmp_path: Path) -> None:
    namespace = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/evaluate_uniform_mlm.py")
    )
    checkpoint = tmp_path / "token-025.pt"
    torch.save(
        {"training_state": {"non_padding_tokens": 123_456}}, checkpoint
    )
    assert namespace["_checkpoint_token_progress"](checkpoint) == 123_456
