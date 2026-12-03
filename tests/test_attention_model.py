"""Independent attention, architecture, and ablation checks."""

import math
from typing import cast

import pytest
import torch
from torch import nn

from spbunn.attention.model import AttentionOnlyTransformer, CausalAttention


def test_single_head_attention_matches_manual_softmax() -> None:
    layer = CausalAttention(d_model=2, n_heads=1)
    with torch.no_grad():
        for projection in (layer.query, layer.key, layer.value, layer.output):
            projection.weight.copy_(torch.eye(2))
    state = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])

    update, attention, head_output = layer(state)

    expected_attention: list[list[float]] = []
    expected_values: list[torch.Tensor] = []
    for query in state[0]:
        logits = [float(query @ key / math.sqrt(2)) for key in state[0]]
        expected_row: list[float] = []
        for key_index in range(len(state[0])):
            if key_index > len(expected_attention):
                expected_row.append(0.0)
            else:
                expected_row.append(math.exp(logits[key_index]))
        normalizer = sum(expected_row)
        expected_row = [value / normalizer for value in expected_row]
        expected_attention.append(expected_row)
        expected_values.append(
            sum(
                (
                    state[0, key_index] * weight
                    for key_index, weight in enumerate(expected_row)
                ),
                torch.zeros(2),
            )
        )
    expected = torch.tensor(expected_attention).unsqueeze(0).unsqueeze(0)
    assert torch.allclose(attention, expected)
    assert torch.allclose(
        head_output, torch.stack(expected_values).unsqueeze(0).unsqueeze(0)
    )
    assert torch.allclose(update, torch.stack(expected_values).unsqueeze(0))
    assert torch.all(attention[..., torch.arange(3), torch.arange(3)] > 0)
    assert attention[0, 0, 0, 1] == 0
    assert attention[0, 0, 1, 2] == 0


def test_production_architecture_and_parameter_count() -> None:
    model = AttentionOnlyTransformer(
        vocab_size=34, max_sequence_length=33, d_model=32, n_heads=4
    )

    assert len(model.layers) == 2
    assert sum(parameter.numel() for parameter in model.parameters()) == 11_424
    assert not any(isinstance(module, nn.LayerNorm) for module in model.modules())
    assert model.token_embedding.weight.shape == (34, 32)
    assert model.position_embedding.weight.shape == (33, 32)


def test_zero_attention_layers_leave_embedding_residual_path() -> None:
    model = AttentionOnlyTransformer(
        vocab_size=9, max_sequence_length=6, d_model=4, n_heads=2
    )
    with torch.no_grad():
        for layer in model.layers:
            for parameter in layer.parameters():
                parameter.zero_()
    tokens = torch.tensor([[8, 2, 4]])

    output = model(tokens)
    positions = torch.arange(3).unsqueeze(0)
    expected = model.unembedding(
        model.token_embedding(tokens) + model.position_embedding(positions)
    )

    assert torch.allclose(output.logits, expected)


def test_all_second_layer_ablation_matches_direct_head_contributions() -> None:
    torch.manual_seed(5)
    model = AttentionOnlyTransformer(
        vocab_size=8, max_sequence_length=7, d_model=8, n_heads=2
    )
    tokens = torch.tensor([[7, 1, 2, 3]])

    baseline = model(tokens)
    ablated = model(tokens, ablations={1: (0, 1)}).logits
    layer = cast(CausalAttention, model.layers[1])
    contributions: list[torch.Tensor] = []
    for head in range(2):
        start = head * layer.d_head
        stop = (head + 1) * layer.d_head
        contributions.append(
            baseline.head_outputs[1][:, head]
            @ layer.output.weight[:, start:stop].T
            @ model.unembedding.weight.T
        )

    total_contribution = contributions[0] + contributions[1]
    assert torch.allclose(baseline.logits - ablated, total_contribution, atol=1e-6)
    with pytest.raises(ValueError, match="Invalid attention head"):
        model(tokens, ablations={1: (2,)})
