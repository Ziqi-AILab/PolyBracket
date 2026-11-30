from __future__ import annotations

import pytest

from polyfid.chemistry.token_alignment import (
    align_atom_lexemes_to_offsets,
    atom_lexemes,
)
from polyfid.data.mlm import (
    MLMExample,
    OnlineMLMCollator,
    RelationCycle,
    iter_pi1m_rows,
    make_relation_example,
    row_seed,
    validate_relation_training_rows,
)
from polyfid.masking import AtomTokenGroup
from polyfid.models import arm_spec
from polyfid.paths import load_paths
from polyfid.training.batching import merge_relation_inputs


def test_bracket_and_multichar_atoms_are_complete_lexemes():
    values = atom_lexemes("[13CH2+:7]ClC[*:2]")
    assert tuple(value.text for value in values) == (
        "[13CH2+:7]",
        "Cl",
        "C",
        "[*:2]",
    )
    assert tuple(value.span for value in values) == ((0, 10), (10, 12), (12, 13), (13, 18))
    assert tuple(value.is_marker for value in values) == (False, False, False, True)


def test_alignment_merges_atoms_covered_by_one_token_and_excludes_marker():
    text = "CC[*:1]"
    alignment = align_atom_lexemes_to_offsets(
        text,
        ((0, 0), (0, 2), (2, 7), (0, 0)),
        special_tokens_mask=(1, 0, 0, 1),
    )
    assert alignment.atom_groups == ((0, 1), (2,))
    groups = alignment.masking_groups((0, 1, None))
    assert groups[0].token_indices == (1,)
    assert groups[0].eligible
    assert not groups[1].eligible


def test_bracket_atom_split_across_tokens_remains_one_masking_group():
    text = "[NH3+]C"
    alignment = align_atom_lexemes_to_offsets(
        text,
        ((0, 0), (0, 2), (2, 5), (5, 6), (6, 7), (0, 0)),
        special_tokens_mask=(1, 0, 0, 0, 0, 1),
    )
    groups = alignment.masking_groups((0, 1))
    assert groups[0].token_indices == (1, 2, 3)
    assert groups[1].token_indices == (4,)


def test_train_stream_filters_split_and_protected_groups_deterministically():
    rows = [
        {"sample_id": "a", "split": "train", "repeat_equivalence_id": "g1"},
        {"sample_id": "b", "split": "validation", "repeat_equivalence_id": "g2"},
        {"sample_id": "c", "split": "train", "repeat_equivalence_id": "held"},
        {"sample_id": "d", "split": "train", "repeat_equivalence_id": "g4"},
    ]
    first = list(
        iter_pi1m_rows(
            rows,
            split="train",
            seed=42,
            protected_repeat_groups={"held"},
            shuffle_buffer=8,
        )
    )
    second = list(
        iter_pi1m_rows(
            rows,
            split="train",
            seed=42,
            protected_repeat_groups={"held"},
            shuffle_buffer=8,
        )
    )
    assert first == second
    assert {row["sample_id"] for row in first} == {"a", "d"}
    assert row_seed(42, 1, "a") == row_seed(42, 1, "a")
    assert row_seed(42, 1, "a") != row_seed(42, 2, "a")


def test_equivalence_relation_requires_verified_positive_and_observed_negative():
    row = {
        "anchor_psmiles": "*CC*",
        "positive_psmiles": "C(*)C*",
        "negative_psmiles": "*CO*",
        "negative_source": "observed",
        "eligible": True,
    }
    example = make_relation_example(row, objective="equivalence_topology", seed=7)
    assert example.positive == "C(*)C*"
    with pytest.raises(ValueError, match="observed"):
        make_relation_example(
            {**row, "negative_source": "synthetic_control"},
            objective="equivalence_topology",
            seed=7,
        )


def test_generic_control_uses_relation_builder_matched_real_negative(monkeypatch):
    import polyfid.data.mlm as mlm

    monkeypatch.setattr(
        mlm,
        "generate_randomized_smiles",
        lambda text, count, seed: (f"randomized:{text}",),
    )
    relations = [
        {
            "anchor_psmiles": "*CCCC*",
            "anchor_identity": "first",
            "positive_psmiles": "verified-first",
            "negative_psmiles": "topology-first",
            "generic_negative_psmiles": "generic-first",
            "generic_negative_source": "observed",
        },
        {
            "anchor_psmiles": "*CCCO*",
            "anchor_identity": "second",
            "positive_psmiles": "verified-second",
            "negative_psmiles": "topology-second",
            "generic_negative_psmiles": "generic-second",
            "generic_negative_source": "observed",
        },
    ]
    example = RelationCycle(relations, objective="generic", seed=42).next(1, epoch=0)[0]
    assert example.positive == "randomized:*CCCC*"
    assert example.negative == "generic-first"
    assert example.negative != "topology-first"


def test_generic_control_skips_noop_randomization_and_fails_when_none(monkeypatch):
    import polyfid.data.mlm as mlm

    row = {
        "anchor_psmiles": "*CCCC*",
        "negative_psmiles": "topology",
        "generic_negative_psmiles": "generic",
        "generic_negative_source": "observed",
    }
    monkeypatch.setattr(
        mlm,
        "generate_randomized_smiles",
        lambda text, count, seed: (text, "C(*)CCC*"),
    )
    example = make_relation_example(row, objective="generic", seed=42)
    assert example.positive == "C(*)CCC*"

    monkeypatch.setattr(
        mlm,
        "generate_randomized_smiles",
        lambda text, count, seed: (text,) * count,
    )
    with pytest.raises(ValueError, match="non-noop randomized"):
        make_relation_example(row, objective="generic", seed=42)


def test_generic_control_rejects_old_length_only_relation_rows() -> None:
    relations = [
        {
            "anchor_psmiles": "*CCCC*",
            "negative_psmiles": "topology-first",
        }
    ]
    with pytest.raises(ValueError, match="generic_negative_psmiles"):
        RelationCycle(relations, objective="generic", seed=42)


def test_relation_training_requires_the_repaired_v43_contract() -> None:
    valid = {
        "anchor_identity": "two-cell-a",
        "positive_identity": "two-cell-a",
        "anchor_stereo_agnostic_identity": "graph-a",
        "negative_stereo_agnostic_identity": "graph-b",
        "negative_sample_id": "negative-1",
        "generic_negative_sample_id": "negative-1",
    }
    validate_relation_training_rows([valid])

    with pytest.raises(ValueError, match="predates the repaired v4.3 table"):
        validate_relation_training_rows(
            [{key: value for key, value in valid.items() if key != "anchor_stereo_agnostic_identity"}]
        )
    with pytest.raises(ValueError, match="stereochemistry-only negative"):
        validate_relation_training_rows(
            [{**valid, "negative_stereo_agnostic_identity": "graph-a"}]
        )
    with pytest.raises(ValueError, match="share the paired negative"):
        validate_relation_training_rows(
            [{**valid, "generic_negative_sample_id": "negative-2"}]
        )


def test_mask_for_sample_is_independent_of_microbatch_position():
    torch = pytest.importorskip("torch")

    class Tokenizer:
        mask_token_id = 99

        @staticmethod
        def pad(rows, *, padding, return_tensors):
            width = max(len(row["input_ids"]) for row in rows)
            output = {}
            for name, pad in (
                ("input_ids", 0),
                ("attention_mask", 0),
                ("special_tokens_mask", 1),
            ):
                output[name] = torch.tensor(
                    [list(row[name]) + [pad] * (width - len(row[name])) for row in rows]
                )
            return output

    groups = tuple(
        AtomTokenGroup(index, (index + 1,), boundary_distance=index)
        for index in range(8)
    )

    def example(sample_id: str) -> MLMExample:
        return MLMExample(
            sample_id=sample_id,
            text="*CCCCCCCC*",
            input_ids=tuple(range(10, 20)),
            attention_mask=(1,) * 10,
            special_tokens_mask=(1, *([0] * 8), 1),
            groups=groups,
        )

    collator = OnlineMLMCollator(
        Tokenizer(), arm_spec("A_att"), seed=42, epoch=1, mask_probability=0.5
    )
    alone = collator([example("target")])
    shifted = collator([example("other"), example("target")])
    assert torch.equal(alone.mlm_inputs["input_ids"][0], shifted.mlm_inputs["input_ids"][1])
    assert torch.equal(alone.labels[0], shifted.labels[1])


def test_real_tokenizer_relation_views_share_one_padded_width():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    paths = load_paths()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        paths.shared_model_root / "chemberta_100m_mlm",
        local_files_only=True,
        use_fast=True,
    )
    relations = [
        {
            "anchor_psmiles": "*CC*",
            "positive_psmiles": "C(*)C*",
            "negative_psmiles": "*CCCCCCCCCCO*",
            "negative_source": "observed",
        },
        {
            "anchor_psmiles": "*C(=O)Oc1ccccc1*",
            "positive_psmiles": "O=C(*)Oc1ccccc1*",
            "negative_psmiles": "*CO*",
            "negative_source": "observed",
        },
    ]
    collator = OnlineMLMCollator(
        tokenizer,
        arm_spec("A_eqs"),
        seed=42,
        epoch=0,
        relation_cycle=RelationCycle(
            relations, objective="equivalence_topology", seed=42
        ),
    )

    views = collator._relation_views(len(relations))
    assert views is not None and views.hard_negatives is not None
    widths = {
        int(values["input_ids"].shape[1])
        for values in (views.anchors, views.positives, views.hard_negatives)
    }
    assert len(widths) == 1
    merged, slices = merge_relation_inputs(views)
    assert merged["input_ids"].shape == (6, widths.pop())
    assert slices == (slice(0, 2), slice(2, 4), slice(4, 6))
