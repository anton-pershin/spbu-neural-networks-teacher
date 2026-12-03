"""Hydra settings and deterministic training for the self-attention pipeline."""

import math
import time
from dataclasses import dataclass

import torch
from omegaconf import DictConfig

from spbunn.attention.analysis import (
    AblationResult,
    CopyingScore,
    EvaluationResult,
    HeadId,
    InductionExample,
    build_induction_example,
    calculate_copying_scores,
    evaluate_ablations,
    evaluate_batch,
    next_token_loss,
    select_heads,
)
from spbunn.attention.data import make_fixed_repeat_batch, make_two_copy_batch
from spbunn.attention.model import AttentionOnlyTransformer


@dataclass(frozen=True)
class DataSettings:
    """Synthetic vocabulary and variable-prefix settings."""

    ordinary_vocab_size: int
    minimum_prefix_length: int
    maximum_prefix_length: int


@dataclass(frozen=True)
class ModelSettings:
    """Dimensions of the two-layer attention-only transformer."""

    d_model: int
    n_heads: int
    max_sequence_length: int


@dataclass(frozen=True)
class TrainingSettings:
    """Optimization, checkpoint, and model/data seed settings."""

    steps: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    log_every: int
    model_seed: int
    data_seed: int


@dataclass(frozen=True)
class EvaluationSettings:
    """Fixed two-copy evaluation batch settings."""

    batch_size: int
    seed: int


@dataclass(frozen=True)
class GeneralizationSettings:
    """Fixed multi-copy generalization batch settings."""

    prefix_length: int
    repeats: int
    batch_size: int
    seed: int


@dataclass(frozen=True)
class ReportSettings:
    """Artifact, figure, and offline-animation settings."""

    title: str
    artifact_name: str
    figure_max_points: int
    animation_interval_ms: int


@dataclass(frozen=True)
class SelfAttentionSettings:
    """Complete typed input accepted by the numerical pipeline."""

    data: DataSettings
    model: ModelSettings
    training: TrainingSettings
    evaluation: EvaluationSettings
    generalization: GeneralizationSettings
    report: ReportSettings


@dataclass(frozen=True)
class CheckpointResult:
    """One fixed evaluation performed at a configured training update."""

    step: int
    elapsed_seconds: float
    evaluation: EvaluationResult


@dataclass(frozen=True)
class SelfAttentionResult:
    """Complete detached result consumed by the report builder."""

    settings: SelfAttentionSettings
    parameter_count: int
    parameter_update_norm: float
    history: tuple[CheckpointResult, ...]
    final: EvaluationResult
    generalization: EvaluationResult
    previous_head: HeadId
    induction_head: HeadId
    copying: dict[HeadId, CopyingScore]
    ablations: tuple[AblationResult, ...]
    example: InductionExample
    elapsed_seconds: float


def produce_self_attention_input(cfg: DictConfig) -> SelfAttentionSettings:
    """Validate and convert one Hydra configuration into typed settings."""
    data = DataSettings(
        ordinary_vocab_size=_integer(
            cfg.data.ordinary_vocab_size, "The ordinary vocabulary size", 4
        ),
        minimum_prefix_length=_integer(
            cfg.data.minimum_prefix_length, "The minimum prefix length", 2
        ),
        maximum_prefix_length=_integer(
            cfg.data.maximum_prefix_length, "The maximum prefix length", 2
        ),
    )
    if data.maximum_prefix_length < data.minimum_prefix_length:
        raise ValueError("The maximum prefix length must not be below the minimum")
    generalization = GeneralizationSettings(
        prefix_length=_integer(
            cfg.generalization.prefix_length,
            "The generalization prefix length",
            2,
        ),
        repeats=_integer(
            cfg.generalization.repeats, "The generalization repeat count", 3
        ),
        batch_size=_integer(
            cfg.generalization.batch_size,
            "The generalization evaluation batch size",
            1,
        ),
        seed=_integer(cfg.generalization.seed, "The generalization seed", 0),
    )
    model = ModelSettings(
        d_model=_integer(cfg.model.d_model, "The model width", 1),
        n_heads=_integer(cfg.model.n_heads, "The attention head count", 1),
        max_sequence_length=max(
            1 + 2 * data.maximum_prefix_length,
            1 + generalization.repeats * generalization.prefix_length,
        ),
    )
    if model.d_model % model.n_heads:
        raise ValueError("The model width must be divisible by the head count")
    settings = SelfAttentionSettings(
        data=data,
        model=model,
        training=TrainingSettings(
            steps=_integer(cfg.training.steps, "The training step count", 1),
            batch_size=_integer(cfg.training.batch_size, "The training batch size", 1),
            learning_rate=_finite_float(
                cfg.training.learning_rate, "The learning rate", minimum=0.0
            ),
            weight_decay=_finite_float(
                cfg.training.weight_decay,
                "The weight decay",
                minimum=0.0,
                inclusive=True,
            ),
            log_every=_integer(cfg.training.log_every, "The checkpoint interval", 1),
            model_seed=_integer(cfg.training.model_seed, "The model seed", 0),
            data_seed=_integer(cfg.training.data_seed, "The data seed", 0),
        ),
        evaluation=EvaluationSettings(
            batch_size=_integer(
                cfg.evaluation.batch_size, "The evaluation batch size", 1
            ),
            seed=_integer(cfg.evaluation.seed, "The evaluation seed", 0),
        ),
        generalization=generalization,
        report=ReportSettings(
            title=_nonempty_text(cfg.report.title, "The report title"),
            artifact_name=_nonempty_text(
                cfg.report.artifact_name, "The report artifact name"
            ),
            figure_max_points=_integer(
                cfg.report.figure_max_points, "The figure point limit", 2
            ),
            animation_interval_ms=_integer(
                cfg.report.animation_interval_ms,
                "The animation interval",
                1,
            ),
        ),
    )
    if not settings.report.artifact_name.endswith(".html"):
        raise ValueError("The report artifact name must end with .html")
    return settings


def evaluate_self_attention(settings: SelfAttentionSettings) -> SelfAttentionResult:
    """Train and evaluate the reduced two-layer induction model."""
    evaluation_batch = make_two_copy_batch(
        batch_size=settings.evaluation.batch_size,
        ordinary_vocab_size=settings.data.ordinary_vocab_size,
        minimum_prefix_length=settings.data.minimum_prefix_length,
        maximum_prefix_length=settings.data.maximum_prefix_length,
        generator=torch.Generator().manual_seed(settings.evaluation.seed),
    )
    generalization_batch = make_fixed_repeat_batch(
        batch_size=settings.generalization.batch_size,
        ordinary_vocab_size=settings.data.ordinary_vocab_size,
        prefix_length=settings.generalization.prefix_length,
        repeats=settings.generalization.repeats,
        generator=torch.Generator().manual_seed(settings.generalization.seed),
    )
    with torch.random.fork_rng(devices=()):
        torch.manual_seed(settings.training.model_seed)
        model = AttentionOnlyTransformer(
            vocab_size=settings.data.ordinary_vocab_size + 2,
            max_sequence_length=settings.model.max_sequence_length,
            d_model=settings.model.d_model,
            n_heads=settings.model.n_heads,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=settings.training.learning_rate,
            weight_decay=settings.training.weight_decay,
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        initial_parameters = [
            parameter.detach().clone() for parameter in model.parameters()
        ]
        history = []
        started = time.monotonic()
        for step in range(settings.training.steps + 1):
            if (
                step % settings.training.log_every == 0
                or step == settings.training.steps
            ):
                model.eval()
                evaluation = evaluate_batch(model, evaluation_batch)
                history.append(
                    CheckpointResult(
                        step=step,
                        elapsed_seconds=time.monotonic() - started,
                        evaluation=evaluation,
                    )
                )
            if step == settings.training.steps:
                break
            model.train()
            training_batch = make_two_copy_batch(
                batch_size=settings.training.batch_size,
                ordinary_vocab_size=settings.data.ordinary_vocab_size,
                minimum_prefix_length=settings.data.minimum_prefix_length,
                maximum_prefix_length=settings.data.maximum_prefix_length,
                generator=torch.Generator().manual_seed(
                    settings.training.data_seed + step
                ),
            )
            output = model(training_batch.tokens)
            loss = next_token_loss(training_batch, output)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        final = evaluate_batch(model, evaluation_batch)
        previous_head, induction_head = select_heads(final.attention)
        generalization = evaluate_batch(model, generalization_batch)
        copying = calculate_copying_scores(model)
        ablations = evaluate_ablations(
            model,
            evaluation_batch,
            previous_head=previous_head,
            induction_head=induction_head,
        )
        example = build_induction_example(
            model, evaluation_batch, previous_head=previous_head
        )
        elapsed_seconds = time.monotonic() - started
        squared_update_norm = sum(
            (
                (parameter - initial).pow(2).sum()
                for parameter, initial in zip(
                    model.parameters(), initial_parameters, strict=True
                )
            ),
            torch.zeros(()),
        )
        parameter_update_norm = float(torch.sqrt(squared_update_norm).detach())
    return SelfAttentionResult(
        settings=settings,
        parameter_count=parameter_count,
        parameter_update_norm=parameter_update_norm,
        history=tuple(history),
        final=final,
        generalization=generalization,
        previous_head=previous_head,
        induction_head=induction_head,
        copying=copying,
        ablations=ablations,
        example=example,
        elapsed_seconds=elapsed_seconds,
    )


def _integer(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a finite integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _finite_float(
    value: object, name: str, *, minimum: float, inclusive: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    if result < minimum or (result == minimum and not inclusive):
        relation = "at least" if inclusive else "greater than"
        raise ValueError(f"{name} must be {relation} {minimum}")
    return result


def _nonempty_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value
