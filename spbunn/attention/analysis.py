"""Induction measurements, ablations, and concrete prediction examples."""

from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn

from spbunn.attention.data import SequenceBatch
from spbunn.attention.model import (
    AttentionOnlyTransformer,
    CausalAttention,
    ModelOutput,
)


@dataclass(frozen=True, order=True)
class HeadId:
    """Zero-based layer and head indices."""

    layer: int
    head: int

    @property
    def display_name(self) -> str:
        """Return a one-based educational label."""
        return f"L{self.layer + 1} H{self.head + 1}"


@dataclass(frozen=True)
class MetricValues:
    """Next-token loss and accuracy for all, first-copy, and repeat targets."""

    loss: float
    first_loss: float
    repeat_loss: float
    accuracy: float
    first_accuracy: float
    repeat_accuracy: float


@dataclass(frozen=True)
class AttentionScores:
    """Behavior-specific attention measurements indexed by layer and head."""

    previous: dict[HeadId, float]
    induction: dict[HeadId, float]


@dataclass(frozen=True)
class EvaluationResult:
    """Scalar metrics and attention measurements for one fixed batch."""

    metrics: MetricValues
    attention: AttentionScores


@dataclass(frozen=True)
class CopyingScore:
    """Diagonal measurements of one direct output-value token circuit."""

    diagonal_mean: float
    diagonal_minus_off_diagonal: float


@dataclass(frozen=True)
class ProbabilityView:
    """One token's probability under the normal and two ablated models."""

    token: int
    baseline: float
    without_induction: float
    without_previous: float


@dataclass(frozen=True)
class InductionFrame:
    """All numerical values displayed for one animation query position."""

    query_position: int
    target_position: int
    previous_source_position: int
    first_copy_current_position: int
    induction_source_position: int
    current_token: int
    target_token: int
    predicted_token: int
    without_induction_prediction: int
    without_previous_prediction: int
    target_probability: float
    without_induction_probability: float
    without_previous_probability: float
    target_logit: float
    without_induction_target_logit: float
    previous_attention: float
    head_induction_attention: tuple[float, ...]
    head_target_logit_contributions: tuple[float, ...]
    probabilities: tuple[ProbabilityView, ...]


@dataclass(frozen=True)
class InductionExample:
    """One repeated sequence, its attention maps, and all animation frames."""

    tokens: tuple[int, ...]
    prefix_length: int
    previous_head: HeadId
    frames: tuple[InductionFrame, ...]
    attentions: tuple[Tensor, ...]


@dataclass(frozen=True)
class AblationResult:
    """Repeat metrics associated with one named full head-output ablation."""

    name: str
    heads: tuple[HeadId, ...]
    metrics: MetricValues


@torch.no_grad()
def evaluate_batch(
    model: AttentionOnlyTransformer,
    batch: SequenceBatch,
    *,
    ablations: dict[int, tuple[int, ...]] | None = None,
    measure_attention: bool = True,
) -> EvaluationResult:
    """Evaluate next-token metrics and optional attention behavior."""
    output = model(batch.tokens, ablations=ablations)
    metrics = measure_metrics(batch, output)
    if measure_attention:
        attention = measure_attention_scores(output, batch)
    else:
        attention = AttentionScores(previous={}, induction={})
    return EvaluationResult(metrics=metrics, attention=attention)


def next_token_loss(batch: SequenceBatch, output: ModelOutput) -> Tensor:
    """Return the differentiable mean loss over non-padded targets."""
    targets = batch.tokens[:, 1:]
    vocab_size = output.logits.shape[-1]
    losses = nn.functional.cross_entropy(
        output.logits[:, :-1].reshape(-1, vocab_size),
        targets.reshape(-1),
        reduction="none",
    ).view(targets.shape)
    return (losses * batch.valid_mask).sum() / batch.valid_mask.sum()


def measure_metrics(batch: SequenceBatch, output: ModelOutput) -> MetricValues:
    """Calculate masked cross-entropy and argmax accuracy."""
    targets = batch.tokens[:, 1:]
    vocab_size = output.logits.shape[-1]
    losses = nn.functional.cross_entropy(
        output.logits[:, :-1].reshape(-1, vocab_size),
        targets.reshape(-1),
        reduction="none",
    ).view(targets.shape)
    predictions = output.logits[:, :-1].argmax(dim=-1)
    correct = (predictions == targets).float()

    def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float:
        count = mask.sum()
        if count == 0:
            raise ValueError("A metric mask must select at least one target")
        return float((values * mask).sum() / count)

    return MetricValues(
        loss=masked_mean(losses, batch.valid_mask),
        first_loss=masked_mean(losses, batch.first_mask),
        repeat_loss=masked_mean(losses, batch.repeat_mask),
        accuracy=masked_mean(correct, batch.valid_mask),
        first_accuracy=masked_mean(correct, batch.first_mask),
        repeat_accuracy=masked_mean(correct, batch.repeat_mask),
    )


def measure_attention_scores(
    output: ModelOutput, batch: SequenceBatch
) -> AttentionScores:
    """Measure previous-token and canonical induction attention."""
    previous_values: dict[HeadId, list[float]] = {
        HeadId(layer, head): []
        for layer, attention in enumerate(output.attentions)
        for head in range(attention.shape[1])
    }
    induction_values: dict[HeadId, list[float]] = {head: [] for head in previous_values}
    for row, prefix_length in enumerate(batch.prefix_lengths.tolist()):
        for query in range(1, batch.repeats * prefix_length + 1):
            for head in previous_values:
                previous_values[head].append(
                    float(
                        output.attentions[head.layer][row, head.head, query, query - 1]
                    )
                )
        for repeat in range(1, batch.repeats):
            for offset in range(prefix_length - 1):
                query = 1 + repeat * prefix_length + offset
                sources = [
                    2 + earlier * prefix_length + offset for earlier in range(repeat)
                ]
                for head in previous_values:
                    attention = output.attentions[head.layer][row, head.head]
                    induction_values[head].append(
                        float(attention[query, sources].sum())
                    )
    return AttentionScores(
        previous={head: _mean(values) for head, values in previous_values.items()},
        induction={head: _mean(values) for head, values in induction_values.items()},
    )


def select_heads(scores: AttentionScores) -> tuple[HeadId, HeadId]:
    """Select the strongest layer-1 previous and layer-2 induction heads."""
    previous = max(
        (head for head in scores.previous if head.layer == 0),
        key=lambda head: scores.previous[head],
    )
    induction = max(
        (head for head in scores.induction if head.layer == 1),
        key=lambda head: scores.induction[head],
    )
    return previous, induction


@torch.no_grad()
def calculate_copying_scores(
    model: AttentionOnlyTransformer,
) -> dict[HeadId, CopyingScore]:
    """Calculate direct token-embedding/value/output/unembedding circuits."""
    embedding = model.token_embedding.weight
    unembedding = model.unembedding.weight
    result: dict[HeadId, CopyingScore] = {}
    for layer_index, layer_module in enumerate(model.layers):
        layer = cast(CausalAttention, layer_module)
        for head in range(layer.n_heads):
            start = head * layer.d_head
            stop = (head + 1) * layer.d_head
            circuit = (
                embedding
                @ layer.value.weight[start:stop].T
                @ layer.output.weight[:, start:stop].T
                @ unembedding.T
            )
            diagonal = circuit.diagonal()
            off_diagonal = (circuit.sum() - diagonal.sum()) / (
                circuit.numel() - diagonal.numel()
            )
            result[HeadId(layer_index, head)] = CopyingScore(
                diagonal_mean=float(diagonal.mean()),
                diagonal_minus_off_diagonal=float(diagonal.mean() - off_diagonal),
            )
    return result


def evaluate_ablations(
    model: AttentionOnlyTransformer,
    batch: SequenceBatch,
    *,
    previous_head: HeadId,
    induction_head: HeadId,
) -> tuple[AblationResult, ...]:
    """Evaluate predeclared full head-output ablation cases."""
    layer_two_heads = tuple(HeadId(1, head) for head in range(model.n_heads))
    cases: tuple[
        tuple[
            str,
            tuple[HeadId, ...],
            dict[int, tuple[int, ...]] | None,
        ],
        ...,
    ] = (
        ("No ablation", (), None),
        (
            f"Ablate {previous_head.display_name}",
            (previous_head,),
            {0: (previous_head.head,)},
        ),
        (
            f"Ablate {induction_head.display_name}",
            (induction_head,),
            {1: (induction_head.head,)},
        ),
        (
            "Ablate all layer-2 heads",
            layer_two_heads,
            {1: tuple(head.head for head in layer_two_heads)},
        ),
        (
            f"Ablate {previous_head.display_name} and all layer-2 heads",
            (previous_head, *layer_two_heads),
            {
                0: (previous_head.head,),
                1: tuple(head.head for head in layer_two_heads),
            },
        ),
    )
    return tuple(
        AblationResult(
            name=name,
            heads=heads,
            metrics=evaluate_batch(
                model,
                batch,
                ablations=ablations,
                measure_attention=False,
            ).metrics,
        )
        for name, heads, ablations in cases
    )


@torch.no_grad()
def build_induction_example(
    model: AttentionOnlyTransformer,
    batch: SequenceBatch,
    *,
    previous_head: HeadId,
) -> InductionExample:
    """Build real model predictions and circuit values for both animations."""
    if batch.repeats != 2:
        raise ValueError("The concrete example requires a two-copy batch")
    minimum = int(batch.prefix_lengths.min())
    row = int((batch.prefix_lengths == minimum).nonzero()[0])
    prefix_length = int(batch.prefix_lengths[row])
    valid_length = 2 * prefix_length + 1
    tokens = batch.tokens[row : row + 1, :valid_length]
    baseline = model(tokens)
    layer_two_ablation = {1: tuple(range(model.n_heads))}
    without_induction = model(tokens, ablations=layer_two_ablation)
    without_previous = model(tokens, ablations={0: (previous_head.head,)})
    frames = []
    for offset in range(prefix_length - 1):
        query = 1 + prefix_length + offset
        target_position = query + 1
        induction_source = 2 + offset
        target_token = int(tokens[0, target_position])
        baseline_probabilities = baseline.logits[0, query].softmax(dim=-1)
        induction_probabilities = without_induction.logits[0, query].softmax(dim=-1)
        previous_probabilities = without_previous.logits[0, query].softmax(dim=-1)
        probability_views = _probability_views(
            baseline_probabilities,
            induction_probabilities,
            previous_probabilities,
            target_token,
        )
        layer = cast(CausalAttention, model.layers[1])
        head_contributions: list[float] = []
        for head in range(model.n_heads):
            start = head * layer.d_head
            stop = (head + 1) * layer.d_head
            head_update = (
                layer.output.weight[:, start:stop]
                @ baseline.head_outputs[1][0, head, query]
            )
            head_contributions.append(
                float(model.unembedding.weight[target_token] @ head_update)
            )
        frames.append(
            InductionFrame(
                query_position=query,
                target_position=target_position,
                previous_source_position=induction_source - 1,
                first_copy_current_position=1 + offset,
                induction_source_position=induction_source,
                current_token=int(tokens[0, query]),
                target_token=target_token,
                predicted_token=int(baseline.logits[0, query].argmax()),
                without_induction_prediction=int(
                    without_induction.logits[0, query].argmax()
                ),
                without_previous_prediction=int(
                    without_previous.logits[0, query].argmax()
                ),
                target_probability=float(baseline_probabilities[target_token]),
                without_induction_probability=float(
                    induction_probabilities[target_token]
                ),
                without_previous_probability=float(
                    previous_probabilities[target_token]
                ),
                target_logit=float(baseline.logits[0, query, target_token]),
                without_induction_target_logit=float(
                    without_induction.logits[0, query, target_token]
                ),
                previous_attention=float(
                    baseline.attentions[0][
                        0,
                        previous_head.head,
                        induction_source,
                        induction_source - 1,
                    ]
                ),
                head_induction_attention=tuple(
                    float(baseline.attentions[1][0, head, query, induction_source])
                    for head in range(model.n_heads)
                ),
                head_target_logit_contributions=tuple(head_contributions),
                probabilities=probability_views,
            )
        )
    return InductionExample(
        tokens=tuple(int(token) for token in tokens[0]),
        prefix_length=prefix_length,
        previous_head=previous_head,
        frames=tuple(frames),
        attentions=tuple(
            attention[0, :, :valid_length, :valid_length].detach().cpu()
            for attention in baseline.attentions
        ),
    )


def _probability_views(
    baseline: torch.Tensor,
    without_induction: torch.Tensor,
    without_previous: torch.Tensor,
    target_token: int,
) -> tuple[ProbabilityView, ...]:
    top = 5
    tokens = {target_token}
    for probabilities in (baseline, without_induction, without_previous):
        tokens.update(probabilities.topk(top).indices.tolist())
    ordered = sorted(tokens, key=lambda token: (-float(baseline[token]), token))
    return tuple(
        ProbabilityView(
            token=token,
            baseline=float(baseline[token]),
            without_induction=float(without_induction[token]),
            without_previous=float(without_previous[token]),
        )
        for token in ordered
    )


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("An attention score requires at least one value")
    return sum(values) / len(values)
