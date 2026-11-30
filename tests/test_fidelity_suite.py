from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("rdkit")

from polyfid.chemistry import atom_lexemes
from polyfid.evaluation.boundary_mlm import (
    evaluate_atom_group_mlm,
    summarise_boundary_tokens,
)
from polyfid.evaluation.encoder import extract_embeddings, extract_hidden_layer_embeddings
from polyfid.evaluation.fidelity import (
    evaluate_relation_embeddings,
    evaluate_topology_controls,
)
from polyfid.evaluation.invariance import build_invariance_views


class TinyFastTokenizer:
    is_fast = True
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    mask_token_id = 3
    vocab_size = 128

    @staticmethod
    def _token_id(character: str) -> int:
        return 4 + ord(character) % 120

    def _encode(self, text: str, max_length: int | None = None):
        characters = list(str(text))
        ids = [self.bos_token_id, *[self._token_id(value) for value in characters], self.eos_token_id]
        offsets = [(0, 0), *[(index, index + 1) for index in range(len(characters))], (0, 0)]
        special = [1, *([0] * len(characters)), 1]
        if max_length is not None:
            ids = ids[:max_length]
            offsets = offsets[:max_length]
            special = special[:max_length]
        return ids, offsets, special

    def __call__(
        self,
        texts,
        *,
        padding=False,
        truncation=False,
        max_length=None,
        return_tensors=None,
        return_offsets_mapping=False,
        return_special_tokens_mask=False,
        **kwargs,
    ):
        single = isinstance(texts, str)
        values = [texts] if single else list(texts)
        encoded = [
            self._encode(value, max_length if truncation else None) for value in values
        ]
        features = []
        for ids, offsets, special in encoded:
            row = {"input_ids": ids, "attention_mask": [1] * len(ids)}
            if return_offsets_mapping:
                row["offset_mapping"] = offsets
            if return_special_tokens_mask:
                row["special_tokens_mask"] = special
            features.append(row)
        if padding or return_tensors:
            result = self.pad(features, padding=True, return_tensors=return_tensors)
            if return_special_tokens_mask:
                width = result["input_ids"].shape[1] if return_tensors else len(result["input_ids"][0])
                masks = [
                    row.get("special_tokens_mask", [])
                    + [1] * (width - len(row.get("special_tokens_mask", [])))
                    for row in features
                ]
                result["special_tokens_mask"] = (
                    torch.tensor(masks, dtype=torch.long) if return_tensors == "pt" else masks
                )
            return result
        row = features[0]
        return row if single else {key: [value[key] for value in features] for key in features[0]}

    def pad(self, features, *, padding=True, return_tensors=None):
        width = max(len(row["input_ids"]) for row in features)
        output = {"input_ids": [], "attention_mask": []}
        for row in features:
            missing = width - len(row["input_ids"])
            output["input_ids"].append(row["input_ids"] + [self.pad_token_id] * missing)
            output["attention_mask"].append(row.get("attention_mask", [1] * len(row["input_ids"])) + [0] * missing)
        if return_tensors == "pt":
            return {name: torch.tensor(values, dtype=torch.long) for name, values in output.items()}
        return output


class TinyMaskedLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.seen_inputs: list[torch.Tensor] = []

    def forward(
        self,
        input_ids,
        attention_mask=None,
        output_hidden_states=False,
        return_dict=True,
        **kwargs,
    ):
        self.seen_inputs.append(input_ids.detach().cpu().clone())
        base = input_ids.float().unsqueeze(-1)
        hidden_states = tuple(
            torch.cat(
                (
                    base + layer,
                    base * 0.5 + layer,
                    torch.ones_like(base) * (layer + 1),
                    (base % 7) + layer,
                ),
                dim=-1,
            )
            for layer in range(4)
        )
        logits = torch.zeros(
            (*input_ids.shape, TinyFastTokenizer.vocab_size),
            dtype=torch.float32,
            device=input_ids.device,
        )
        predictions = (input_ids + 1) % TinyFastTokenizer.vocab_size
        logits.scatter_(2, predictions.unsqueeze(-1), 4.0)
        return SimpleNamespace(logits=logits, hidden_states=hidden_states)


def _relations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "triplet_id": ["t0", "t1", "t2"],
            "retrieval_decoy_bank_indices": [[1], [0], [1]],
            "negative_relation": ["matched_real_periodic_topology"] * 3,
        }
    )


def test_fidelity_uses_stored_decoys_and_writes_one_row_per_triplet() -> None:
    relations = _relations()
    anchors = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    positives = anchors.copy()
    negatives = np.asarray([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    decoy_bank = np.asarray([[1.0, 0.0], [-1.0, 0.0]])
    details, metrics = evaluate_relation_embeddings(
        relations, anchors, positives, negatives, decoy_bank
    )
    assert details["triplet_id"].tolist() == ["t0", "t1", "t2"]
    assert details["retrieval_rank"].tolist() == [1, 2, 1]
    assert metrics["decoys_per_anchor"] == 1
    assert metrics["decoy_bank_size"] == 2
    assert metrics["triplets"] == 3


def test_fidelity_rejects_relation_table_without_fixed_decoys() -> None:
    relations = _relations().drop(columns="retrieval_decoy_bank_indices")
    values = np.ones((3, 2))
    with pytest.raises(ValueError, match="retrieval_decoy_bank_indices"):
        evaluate_relation_embeddings(relations, values, values, values, values)


def test_topology_control_families_remain_separate() -> None:
    controls = pd.DataFrame(
        {
            "negative_relation": [
                "endpoint_relocation",
                "closure_rewiring",
                "endpoint_relocation",
            ]
        }
    )
    anchors = np.asarray([[1.0, 0.0]] * 3)
    positives = np.asarray([[1.0, 0.0]] * 3)
    negatives = np.asarray([[0.0, 1.0], [-1.0, 0.0], [0.5, 0.5]])
    details, summaries = evaluate_topology_controls(
        controls, anchors, positives, negatives
    )
    assert len(details) == 3
    assert set(summaries) == {"endpoint_relocation", "closure_rewiring"}
    assert summaries["endpoint_relocation"]["n"] == 2
    assert summaries["closure_rewiring"]["n"] == 1


def test_invariance_views_and_semantic_controls_have_distinct_roles() -> None:
    records = pd.DataFrame(
        {
            "sample_id": ["polymer", "molecule"],
            "canonical_psmiles": ["*CC(c1ccccc1)CCO*", "CCO"],
        }
    )
    views, controls, scope = build_invariance_views(
        records,
        randomized_count=4,
        periodic_count=10,
        atom_permutation_count=4,
        seed=19,
    )
    assert set(views["view_family"]) == {
        "randomized_smiles",
        "alternative_periodic_cut",
        "atom_order_permutation",
    }
    assert set(views["analysis_role"]) == {"equivalence_consistency"}
    assert set(controls["control_family"]) == {
        "valid",
        "h_capped",
        "marker_substituted",
    }
    assert set(controls["analysis_role"]) == {"applicability_only"}
    assert controls["control_id"].str.contains("randomized|periodic|permutation").sum() == 0
    assert scope.set_index("sample_id").loc["polymer", "repeat_eligible"]
    assert not scope.set_index("sample_id").loc["molecule", "repeat_eligible"]


def test_boundary_mlm_masks_whole_atom_groups_and_never_markers() -> None:
    tokenizer = TinyFastTokenizer()
    model = TinyMaskedLM()
    texts = ["*C[NH2+]C*", "*CCCCCCC*"]
    details, summary, metadata = evaluate_atom_group_mlm(
        model,
        tokenizer,
        ["charged", "long"],
        texts,
        scope="repeat",
        batch_size=64,
        device="cpu",
    )
    assert np.isfinite(details["nll"]).all()
    assert details["group_token_count"].max() == len("[NH2+]")
    bracket = details.loc[details["group_token_count"].eq(len("[NH2+]"))]
    assert bracket["group_id"].nunique() == 1
    assert len(bracket) == len("[NH2+]")
    assert set(summary["stratum"]) == {
        "distance_0",
        "distance_1",
        "distance_2",
        "distance_3_plus",
        "interior",
    }
    counts = summary.set_index("stratum")["n_tokens"]
    assert counts["distance_3_plus"] == counts["interior"] > 0
    indexed = summary.set_index("stratum")
    assert indexed.loc["distance_3_plus", "alias_of"] == "interior"
    assert not indexed.loc["distance_3_plus", "independent_evidence"]
    assert indexed.loc["interior", "independent_evidence"]
    assert np.isfinite(indexed["atom_group_mean_nll"].dropna()).all()
    assert np.isfinite(indexed["atom_group_accuracy"].dropna()).all()
    assert metadata["stratum_aliases"] == {"distance_3_plus": "interior"}
    assert not metadata["marker_is_prediction_target"]

    offset = 0
    for text in texts:
        markers = [atom for atom in atom_lexemes(text) if atom.is_marker]
        assert markers
        offset += 1
    all_inputs = torch.cat(model.seen_inputs, dim=0)
    first_marker_positions = (1, len(texts[0]))
    assert torch.all(all_inputs[:, list(first_marker_positions)] != tokenizer.mask_token_id)
    bracket_positions = list(range(1 + texts[0].index("["), 1 + texts[0].index("]") + 1))
    assert any(
        torch.all(row[bracket_positions] == tokenizer.mask_token_id).item()
        for row in all_inputs
    )


def test_boundary_summary_weights_multitoken_atoms_as_one_group() -> None:
    details = pd.DataFrame(
        {
            "sample_id": ["s1", "s1", "s2"],
            "group_id": ["g1", "g1", "g2"],
            "boundary_stratum": ["distance_0"] * 3,
            "interior_region": [False] * 3,
            "nll": [1.0, 3.0, 8.0],
            "correct": [True, True, False],
        }
    )
    row = summarise_boundary_tokens(details).set_index("stratum").loc["distance_0"]
    assert row["mean_nll"] == pytest.approx(4.0)
    assert row["atom_group_mean_nll"] == pytest.approx(5.0)
    assert row["accuracy"] == pytest.approx(2 / 3)
    assert row["atom_group_accuracy"] == pytest.approx(0.5)


def test_selected_hidden_layers_are_extracted_in_one_model_interface() -> None:
    tokenizer = TinyFastTokenizer()
    model = TinyMaskedLM()
    tables = extract_hidden_layer_embeddings(
        model,
        tokenizer,
        ["a", "b"],
        ["CC", "CO"],
        layers=(0, 2, -1),
        method="tiny",
        representation_seed=42,
        batch_size=2,
        device="cpu",
    )
    assert set(tables) == {0, 2, -1}
    assert all(table.embeddings.shape == (2, 4) for table in tables.values())
    assert tables[-1].input_view.endswith("layer=-1")

    final = extract_embeddings(
        model,
        tokenizer,
        ["a"],
        ["CC"],
        method="tiny",
        representation_seed=42,
        input_view="valid",
        batch_size=1,
        device="cpu",
    )
    assert final.input_view == "valid"
