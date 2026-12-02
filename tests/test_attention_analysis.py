"""Attention scores, OV circuits, ablations, and animation-frame checks."""

from dataclasses import replace
from typing import cast

import pytest
import torch

from spbunn.attention.analysis import (
    AttentionScores,
    HeadId,
    build_induction_example,
    calculate_copying_scores,
    evaluate_ablations,
    measure_attention_scores,
    measure_metrics,
    next_token_loss,
    select_heads,
)
from spbunn.attention.data import make_two_copy_batch
from spbunn.attention.model import (
    AttentionOnlyTransformer,
    CausalAttention,
    ModelOutput,
)


def test_attention_scores_use_expected_two_copy_sources() -> None:
    batch = make_two_copy_batch(
        batch_size=1,
        ordinary_vocab_size=4,
        minimum_prefix_length=3,
        maximum_prefix_length=3,
        generator=torch.Generator().manual_seed(1),
    )
    attention = torch.zeros(1, 1, 7, 7)
    for query in range(1, 7):
        attention[0, 0, query, query - 1] = 0.01 * query
    for offset in range(2):
        attention[0, 0, 4 + offset, 2 + offset] = 0.5 + 0.1 * offset
    output = ModelOutput(
        logits=torch.zeros(1, 7, 6),
        attentions=[attention, attention.clone()],
        head_outputs=[],
    )

    scores = measure_attention_scores(output, batch)

    for head in (HeadId(0, 0), HeadId(1, 0)):
        assert scores.previous[head] == pytest.approx(0.035)
        assert scores.induction[head] == pytest.approx(0.55)


def test_four_copy_induction_score_sums_all_earlier_copies() -> None:
    batch = make_two_copy_batch(
        batch_size=1,
        ordinary_vocab_size=4,
        minimum_prefix_length=3,
        maximum_prefix_length=3,
        generator=torch.Generator().manual_seed(1),
    )
    batch = replace(
        batch,
        tokens=torch.tensor([[4, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]]),
        prefix_lengths=torch.tensor([3]),
        repeats=4,
    )
    attention = torch.zeros(1, 1, 13, 13)
    for repeat in range(1, 4):
        for offset in range(2):
            query = 1 + repeat * 3 + offset
            sources = [2 + earlier * 3 + offset for earlier in range(repeat)]
            attention[0, 0, query, sources] = 0.1
    output = ModelOutput(
        logits=torch.zeros(1, 13, 6),
        attentions=[attention],
        head_outputs=[],
    )

    scores = measure_attention_scores(output, batch)

    assert scores.induction[HeadId(0, 0)] == pytest.approx(0.2)


def test_metrics_separate_first_and_repeat_targets() -> None:
    tokens = torch.tensor([[4, 1, 2, 1, 2]])
    batch = make_two_copy_batch(
        batch_size=1,
        ordinary_vocab_size=4,
        minimum_prefix_length=2,
        maximum_prefix_length=2,
        generator=torch.Generator().manual_seed(1),
    )
    batch = replace(batch, tokens=tokens)
    logits = torch.zeros(1, 5, 6)
    for query in range(4):
        target_absolute = query + 1
        target = int(tokens[0, target_absolute])
        if target_absolute > 2:
            logits[0, query, target] = 4
        else:
            logits[0, query, (target + 1) % 4] = 4
    output = ModelOutput(logits=logits, attentions=[], head_outputs=[])

    metrics = measure_metrics(batch, output)

    assert metrics.first_accuracy == 0
    assert metrics.repeat_accuracy == 1
    assert metrics.accuracy == 0.5
    assert metrics.repeat_loss < metrics.first_loss


def test_padded_targets_do_not_change_loss_or_metrics() -> None:
    batch = make_two_copy_batch(
        batch_size=1,
        ordinary_vocab_size=4,
        minimum_prefix_length=2,
        maximum_prefix_length=4,
        generator=torch.Generator().manual_seed(2),
    )
    tokens = torch.tensor([[4, 1, 2, 1, 2, 5, 5, 5, 5]])
    absolute_target = torch.arange(1, 9)
    batch = replace(
        batch,
        tokens=tokens,
        prefix_lengths=torch.tensor([2]),
        first_mask=(absolute_target <= 2).unsqueeze(0),
        repeat_mask=((absolute_target > 2) & (absolute_target <= 4)).unsqueeze(0),
    )
    logits = torch.zeros(1, 9, 6)
    padded_logits = logits.clone()
    padded_logits[0, 4:, 0] = 1000
    baseline = ModelOutput(logits=logits, attentions=[], head_outputs=[])
    padded = ModelOutput(logits=padded_logits, attentions=[], head_outputs=[])

    assert float(next_token_loss(batch, baseline)) == pytest.approx(
        float(next_token_loss(batch, padded))
    )
    assert measure_metrics(batch, baseline) == measure_metrics(batch, padded)


def test_head_selection_is_restricted_to_expected_layers() -> None:
    heads = [HeadId(layer, head) for layer in range(2) for head in range(2)]
    scores = AttentionScores(
        previous={head: 0.1 + head.head + 0.2 * head.layer for head in heads},
        induction={head: 0.2 + head.head + 0.3 * head.layer for head in heads},
    )

    previous, induction = select_heads(scores)

    assert previous == HeadId(0, 1)
    assert induction == HeadId(1, 1)


def test_copying_score_matches_manual_matrix() -> None:
    model = AttentionOnlyTransformer(
        vocab_size=3, max_sequence_length=3, d_model=2, n_heads=1
    )
    with torch.no_grad():
        model.token_embedding.weight.copy_(
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        )
        first_layer = cast(CausalAttention, model.layers[0])
        first_layer.value.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        first_layer.output.weight.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
        model.unembedding.weight.copy_(
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
        )
    expected = [[3.0, 1.0, 2.0], [4.0, 2.0, 2.0], [7.0, 3.0, 4.0]]

    scores = calculate_copying_scores(model)

    diagonal_mean = (expected[0][0] + expected[1][1] + expected[2][2]) / 3
    off_diagonal_mean = (1 + 2 + 4 + 2 + 7 + 3) / 6
    assert scores[HeadId(0, 0)].diagonal_mean == pytest.approx(diagonal_mean)
    assert scores[HeadId(0, 0)].diagonal_minus_off_diagonal == pytest.approx(
        diagonal_mean - off_diagonal_mean
    )


def test_example_frames_align_sources_probabilities_and_head_contributions() -> None:
    torch.manual_seed(8)
    model = AttentionOnlyTransformer(
        vocab_size=7, max_sequence_length=7, d_model=4, n_heads=2
    )
    batch = make_two_copy_batch(
        batch_size=3,
        ordinary_vocab_size=5,
        minimum_prefix_length=3,
        maximum_prefix_length=3,
        generator=torch.Generator().manual_seed(11),
    )

    example = build_induction_example(model, batch, previous_head=HeadId(0, 0))

    assert len(example.tokens) == 7
    assert len(example.frames) == 2
    assert example.attentions[0].shape == (2, 7, 7)
    for offset, frame in enumerate(example.frames):
        assert frame.query_position == 4 + offset
        assert frame.target_position == 5 + offset
        assert frame.previous_source_position == 1 + offset
        assert frame.first_copy_current_position == 1 + offset
        assert frame.induction_source_position == 2 + offset
        assert frame.previous_source_position == frame.induction_source_position - 1
        assert frame.current_token == example.tokens[frame.query_position]
        assert frame.target_token == example.tokens[frame.target_position]
        assert frame.previous_attention == pytest.approx(
            float(
                example.attentions[0][
                    example.previous_head.head,
                    frame.induction_source_position,
                    frame.previous_source_position,
                ]
            )
        )
        assert len(frame.head_induction_attention) == 2
        assert len(frame.head_target_logit_contributions) == 2
        assert 0 <= frame.target_probability <= 1
        assert 0 <= frame.without_induction_probability <= 1
        assert 0 <= frame.without_previous_probability <= 1
        assert frame.target_token in {view.token for view in frame.probabilities}
        assert (
            frame.target_logit - frame.without_induction_target_logit
            == pytest.approx(sum(frame.head_target_logit_contributions), abs=1e-6)
        )


def test_ablation_suite_contains_single_and_distributed_cases() -> None:
    model = AttentionOnlyTransformer(
        vocab_size=7, max_sequence_length=7, d_model=4, n_heads=2
    )
    batch = make_two_copy_batch(
        batch_size=2,
        ordinary_vocab_size=5,
        minimum_prefix_length=3,
        maximum_prefix_length=3,
        generator=torch.Generator().manual_seed(3),
    )

    results = evaluate_ablations(
        model,
        batch,
        previous_head=HeadId(0, 0),
        induction_head=HeadId(1, 1),
    )

    assert len(results) == 5
    assert results[0].heads == ()
    assert results[1].heads == (HeadId(0, 0),)
    assert results[2].heads == (HeadId(1, 1),)
    assert results[3].heads == (HeadId(1, 0), HeadId(1, 1))
    assert results[4].heads == (
        HeadId(0, 0),
        HeadId(1, 0),
        HeadId(1, 1),
    )
