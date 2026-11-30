from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import argparse

import numpy as np
import pandas as pd
import pytest

from polyfid.baselines.chemprop import (
    apply_pandas_rdkit_compat,
    apply_sklearn_metrics_compat,
    chemprop_torch_load_compat,
    chemprop_train_arguments,
    prepare_chemprop_files,
    read_chemprop_predictions,
)
from polyfid.baselines.classical import (
    ecfp_features,
    metadata_features,
    nearest_neighbor_predictions,
    normalize_structure_text,
    rdkit_2d_features,
    train_classical,
)
from polyfid.evaluation.adaptation import (
    AdaptationConfig,
    build_adaptation_model,
    inject_attention_lora,
    prediction_records,
    prepare_downstream_frame,
    train_adaptation,
    validate_adaptation_scope,
)


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    records = pd.DataFrame(
        {
            "sample_id": [f"s{index}" for index in range(10)],
            "task": ["Egc"] * 10,
            "canonical_text": ["CC", "CCC", "CO", "CCO", "CN", "CCN", "C=C", "C#N", "COC", "CCCl"],
            "label": np.linspace(0.0, 1.0, 10),
            "group_id": [f"source-{index}" for index in range(10)],
            "split": ["test"] * 10,
        }
    )
    roles = pd.DataFrame(
        {
            "sample_id": records["sample_id"],
            "task": records["task"],
            "group_id": [f"g{index}" for index in range(10)],
            "evaluation_fold": [0] * 10,
            "split": ["train"] * 6 + ["validation"] * 2 + ["test"] * 2,
        }
    )
    return records, roles


def test_manifest_roles_take_precedence_and_groups_are_disjoint() -> None:
    records, roles = _tables()
    frame = prepare_downstream_frame(
        records,
        roles,
        task="Egc",
        protocol="group_ood",
        fold=0,
        label_column="label",
        text_column="canonical_text",
    )
    assert frame["split"].value_counts().to_dict() == {
        "train": 6,
        "validation": 2,
        "test": 2,
    }
    assert frame.loc[frame["sample_id"].eq("s0"), "group_id"].item() == "g0"


def test_prediction_rows_carry_structural_scope_and_checkpoint_progress() -> None:
    records, roles = _tables()
    records["repeat_eligible"] = [True] * 9 + [False]
    records["scope_class"] = ["linear_repeat"] * 9 + ["outside_repeat_scope"]
    frame = prepare_downstream_frame(
        records,
        roles,
        task="Egc",
        protocol="group_ood",
        fold=0,
        label_column="label",
        text_column="canonical_text",
    )
    held_out = frame.loc[frame["split"].eq("test")]
    output = prediction_records(
        held_out,
        np.asarray([0.1, 0.2]),
        task="Egc",
        method="lora",
        arm="A_eqs",
        protocol="group_ood",
        fold=0,
        representation_seed=42,
        adaptation_seed=11,
        representation_path="checkpoint.pt",
        checkpoint_fraction=0.25,
        checkpoint_tokens=12_345,
    )
    assert [row.structural_fidelity_eligible for row in output] == [True, False]
    assert [row.scope_class for row in output] == [
        "linear_repeat",
        "outside_repeat_scope",
    ]
    assert {row.checkpoint_fraction for row in output} == {0.25}
    assert {row.checkpoint_tokens for row in output} == {12_345}


def test_group_overlap_is_rejected() -> None:
    records, roles = _tables()
    roles.loc[6, "group_id"] = "g0"
    with pytest.raises(ValueError, match="groups cross"):
        prepare_downstream_frame(
            records,
            roles,
            task="Egc",
            protocol="group_ood",
            fold=0,
            label_column="label",
            text_column="canonical_text",
        )


def test_tanimoto_nearest_neighbor_and_classical_features() -> None:
    train = np.asarray([[1, 1, 0, 0], [1, 0, 1, 1]], dtype=np.float32)
    test = np.asarray([[1, 1, 1, 0]], dtype=np.float32)
    predictions, similarities = nearest_neighbor_predictions(train, np.asarray([2.0, 7.0]), test)
    assert predictions.tolist() == [2.0]
    assert similarities.tolist() == pytest.approx([2 / 3])

    smiles = ["CCO", "CCN", "c1ccccc1", "*CC*"]
    ecfp = ecfp_features(smiles, n_bits=64)
    descriptors = rdkit_2d_features(smiles)
    assert ecfp.shape == (4, 64)
    assert descriptors.shape[0] == 4
    assert np.isfinite(descriptors).all()
    fitted = train_classical(ecfp[:3], np.asarray([1.0, 2.0, 3.0]), ecfp[3:], seed=11)
    assert fitted.shape == (1,)
    assert np.isfinite(fitted).all()


def test_component_text_and_metadata_features_are_train_fitted() -> None:
    assert normalize_structure_text("*CC*|O$1$S_1|19.5$ratio") == "*CC*.O"
    train = [
        [["1.0", "S_1"], ["NAN_ratio"]],
        [["2.0", "S_2"], ["weight_ratio"]],
    ]
    held_out = [[["3.0", "S_unseen"], ["weight_ratio"]]]
    encoder, (train_features, held_out_features) = metadata_features(train, held_out)
    assert encoder.feature_count == train_features.shape[1]
    assert train_features.shape[0] == 2
    assert held_out_features.shape == (1, encoder.feature_count)
    assert np.isfinite(held_out_features).all()


def test_chemprop_split_and_prediction_conversion(tmp_path: Path) -> None:
    records, roles = _tables()
    frame = prepare_downstream_frame(
        records,
        roles,
        task="Egc",
        protocol="group_ood",
        fold=0,
        label_column="label",
        text_column="canonical_text",
    )
    files = prepare_chemprop_files(frame, tmp_path / "chemprop")
    assert len(pd.read_csv(files.train)) == 6
    arguments = chemprop_train_arguments(
        files, save_dir=tmp_path / "model", seed=11, cuda=False
    )
    assert "--separate_val_path" in arguments
    assert "--separate_test_path" in arguments
    assert "--no_cuda" in arguments
    fake = tmp_path / "predictions.csv"
    pd.DataFrame({"smiles": ["COC", "CCCl"], "target": [0.8, 0.9]}).to_csv(fake, index=False)
    assert read_chemprop_predictions(fake, expected_rows=2).tolist() == [0.8, 0.9]
    assert isinstance(apply_pandas_rdkit_compat(), bool)


def test_chemprop_rmse_works_with_the_installed_sklearn() -> None:
    apply_pandas_rdkit_compat()
    apply_sklearn_metrics_compat()
    from chemprop.train.metrics import rmse

    assert rmse([0.0, 2.0], [0.0, 0.0]) == pytest.approx(np.sqrt(2.0))


def test_chemprop_checkpoint_load_uses_legacy_default_only_inside_context(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "chemprop_style.pt"
    torch.save({"args": argparse.Namespace(seed=11)}, checkpoint)
    original_load = torch.load

    with chemprop_torch_load_compat():
        assert torch.load is not original_load
        restored = torch.load(checkpoint)
        assert restored["args"].seed == 11

    assert torch.load is original_load


def test_chemprop_accepts_train_fitted_metadata_features(tmp_path: Path) -> None:
    records, roles = _tables()
    frame = prepare_downstream_frame(
        records,
        roles,
        task="Egc",
        protocol="group_ood",
        fold=0,
        label_column="label",
        text_column="canonical_text",
    )
    features = np.arange(len(frame) * 3, dtype=np.float32).reshape(len(frame), 3)
    files = prepare_chemprop_files(
        frame, tmp_path / "chemprop_metadata", additional_features=features
    )
    arguments = chemprop_train_arguments(
        files, save_dir=tmp_path / "model", seed=11, cuda=False
    )
    assert "--features_path" in arguments
    assert "--separate_val_features_path" in arguments
    assert "--separate_test_features_path" in arguments
    assert np.load(files.train_features)["features"].shape == (6, 3)


def test_predeclared_adaptation_scope() -> None:
    validate_adaptation_scope(arm="B0", task="IP", protocol="family_ood", method="lora")
    validate_adaptation_scope(arm="A_eqs", task="Egc", protocol="group_ood", method="full")
    with pytest.raises(ValueError, match="limited"):
        validate_adaptation_scope(arm="B0", task="Xc", protocol="group_ood", method="full")


def test_file_style_runner_checkpoint_loads_on_base_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    class TinyEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projection = torch.nn.Linear(3, 3)

        def forward(self, input_ids, attention_mask, return_dict=True):
            hidden = torch.nn.functional.one_hot(input_ids % 3, num_classes=3).float()
            return SimpleNamespace(last_hidden_state=self.projection(hidden))

    class TinyMLM(torch.nn.Module):
        base_model_prefix = "roberta"

        def __init__(self) -> None:
            super().__init__()
            self.roberta = TinyEncoder()
            self.lm_head = torch.nn.Linear(3, 5)
            self.config = SimpleNamespace(hidden_size=3)

    expected = TinyMLM()
    with torch.no_grad():
        expected.roberta.projection.weight.fill_(0.37)
    checkpoint = tmp_path / "last.pt"
    torch.save({"model": expected.state_dict()}, checkpoint)
    loaded_mlm = TinyMLM()
    calls: dict[str, str] = {}

    def model_from_pretrained(source, **kwargs):
        calls["model"] = str(source)
        return loaded_mlm

    def tokenizer_from_pretrained(source, **kwargs):
        calls["tokenizer"] = str(source)
        return object()

    monkeypatch.setattr(
        transformers.AutoModelForMaskedLM, "from_pretrained", model_from_pretrained
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", tokenizer_from_pretrained
    )
    base = tmp_path / "chemberta_base"
    model, _, replaced = build_adaptation_model(
        checkpoint,
        base_checkpoint=base,
        method="full",
        task_type="regression",
    )
    assert calls == {"model": str(base), "tokenizer": str(base)}
    assert replaced == ()
    assert torch.allclose(
        model.encoder.projection.weight,
        expected.roberta.projection.weight,
    )


def test_lora_freezing_and_cpu_fake_optimization() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class FakeEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(32, 8)
            self.attention = nn.Module()
            self.attention.query = nn.Linear(8, 8)
            self.attention.value = nn.Linear(8, 8)

        def forward(self, input_ids, attention_mask, return_dict=True):
            hidden = self.embedding(input_ids)
            hidden = self.attention.query(hidden) + self.attention.value(hidden)
            return SimpleNamespace(last_hidden_state=hidden)

    class PropertyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = FakeEncoder()
            self.head = nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 1))

        def forward(self, input_ids, attention_mask, special_tokens_mask=None):
            hidden = self.encoder(input_ids, attention_mask).last_hidden_state
            valid = attention_mask.bool().unsqueeze(-1)
            pooled = (hidden * valid).sum(1) / valid.sum(1).clamp_min(1)
            return self.head(pooled).squeeze(-1)

    class FakeTokenizer:
        def __call__(self, texts, **kwargs):
            width = max(len(text) for text in texts) + 2
            input_ids = torch.zeros((len(texts), width), dtype=torch.long)
            attention = torch.zeros_like(input_ids)
            special = torch.zeros_like(input_ids)
            for row, text in enumerate(texts):
                values = [1] + [2 + (ord(char) % 20) for char in text] + [2]
                input_ids[row, : len(values)] = torch.tensor(values)
                attention[row, : len(values)] = 1
                special[row, 0] = 1
                special[row, len(values) - 1] = 1
            return {
                "input_ids": input_ids,
                "attention_mask": attention,
                "special_tokens_mask": special,
            }

    model = PropertyModel()
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    replaced = inject_attention_lora(model.encoder, rank=2, alpha=4.0, dropout=0.0)
    assert replaced == ("attention.query", "attention.value")
    assert all(not parameter.requires_grad for parameter in model.encoder.embedding.parameters())
    assert any("lora_a" in name and parameter.requires_grad for name, parameter in model.named_parameters())

    records, roles = _tables()
    frame = prepare_downstream_frame(
        records,
        roles,
        task="Egc",
        protocol="group_ood",
        fold=0,
        label_column="label",
        text_column="canonical_text",
    )
    result = train_adaptation(
        frame,
        model,
        FakeTokenizer(),
        AdaptationConfig(
            method="lora",
            seed=11,
            learning_rate=1e-2,
            batch_size=3,
            max_epochs=2,
            patience=2,
            device="cpu",
        ),
    )
    assert result.predictions.shape == (2,)
    assert np.isfinite(result.predictions).all()
    assert result.trainable_parameters < sum(parameter.numel() for parameter in model.parameters())
    assert result.peak_cuda_memory_bytes is None
