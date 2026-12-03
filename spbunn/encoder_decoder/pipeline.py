"""Hydra-facing settings and the complete encoder-decoder experiment."""

import math
import time
from dataclasses import dataclass
from typing import Any

import torch
from omegaconf import DictConfig

from spbunn.encoder_decoder.data import (
    CorpusLimits,
    PreparedCorpus,
    load_packaged_corpus,
    prepare_corpus,
)
from spbunn.encoder_decoder.model import (
    FinalStateEncoderDecoder,
    parameter_count,
)
from spbunn.encoder_decoder.training import (
    TrainingResult,
    TrainingSettings,
    train_encoder_decoder,
)


@dataclass(frozen=True)
class EncoderDecoderSettings:
    """Validated corpus, model, and optimization settings."""

    corpus_resource: str
    corpus_sha256: str
    limits: CorpusLimits
    embedding_size: int
    hidden_size: int
    dropout: float
    training: TrainingSettings


@dataclass(frozen=True)
class EncoderDecoderExperimentInput:
    """Typed producer output with fitted tokenizers and encoded splits."""

    settings: EncoderDecoderSettings
    corpus: PreparedCorpus
    preprocessing_seconds: float


@dataclass(frozen=True)
class EncoderDecoderExperimentResult:
    """Complete numerical and textual input to the report builder."""

    settings: EncoderDecoderSettings
    corpus: PreparedCorpus
    training: TrainingResult
    parameter_count: int
    preprocessing_seconds: float

    @property
    def epoch_seconds(self) -> float:
        """Return measured epoch time, excluding preprocessing and final evaluation."""
        return sum(point.seconds for point in self.training.history)


def produce_encoder_decoder_input(cfg: DictConfig) -> EncoderDecoderExperimentInput:
    """Resolve configuration, load the corpus, and fit training-only BPE."""
    settings = parse_encoder_decoder_settings(cfg)
    started = time.monotonic()
    pairs = load_packaged_corpus(settings.corpus_resource, settings.corpus_sha256)
    corpus = prepare_corpus(
        pairs, settings.limits, source_sha256=settings.corpus_sha256
    )
    return EncoderDecoderExperimentInput(
        settings=settings,
        corpus=corpus,
        preprocessing_seconds=time.monotonic() - started,
    )


def evaluate_encoder_decoder_experiment(
    experiment: EncoderDecoderExperimentInput,
) -> EncoderDecoderExperimentResult:
    """Construct and train one isolated model and return detached evidence."""
    settings = experiment.settings
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(settings.training.model_seed)
        model = FinalStateEncoderDecoder(
            len(experiment.corpus.source_tokenizer.tokens),
            len(experiment.corpus.target_tokenizer.tokens),
            embedding_size=settings.embedding_size,
            hidden_size=settings.hidden_size,
            dropout=settings.dropout,
        )
    training = train_encoder_decoder(model, experiment.corpus, settings.training)
    return EncoderDecoderExperimentResult(
        settings=settings,
        corpus=experiment.corpus,
        training=training,
        parameter_count=parameter_count(model),
        preprocessing_seconds=experiment.preprocessing_seconds,
    )


def parse_encoder_decoder_settings(cfg: DictConfig) -> EncoderDecoderSettings:
    epochs = _positive_integer(cfg.training.epochs, "The epoch count")
    checkpoint_epochs = _integer_sequence(
        cfg.training.checkpoint_epochs, "The translation checkpoints"
    )
    if not checkpoint_epochs or checkpoint_epochs[0] != 0:
        raise ValueError("The translation checkpoints must begin with zero")
    if checkpoint_epochs[-1] > epochs:
        raise ValueError("A translation checkpoint exceeds the epoch count")
    limits = CorpusLimits(
        training_pairs=_positive_integer(
            cfg.corpus.training_pairs, "The training pair count"
        ),
        validation_pairs=_positive_integer(
            cfg.corpus.validation_pairs, "The validation pair count"
        ),
        test_pairs=_positive_integer(cfg.corpus.test_pairs, "The test pair count"),
        bpe_merges=_non_negative_integer(cfg.corpus.bpe_merges, "The BPE merge count"),
    )
    training = TrainingSettings(
        epochs=epochs,
        batch_size=_positive_integer(
            cfg.training.batch_size, "The training batch size"
        ),
        evaluation_batch_size=_positive_integer(
            cfg.training.evaluation_batch_size, "The evaluation batch size"
        ),
        learning_rate=_positive_float(cfg.training.learning_rate, "The learning rate"),
        gradient_clip=_positive_float(cfg.training.gradient_clip, "The gradient clip"),
        model_seed=_non_negative_integer(cfg.training.model_seed, "The model seed"),
        data_seed=_non_negative_integer(cfg.training.data_seed, "The data seed"),
        maximum_generated_tokens=_positive_integer(
            cfg.training.maximum_generated_tokens, "The maximum generated length"
        ),
        checkpoint_epochs=checkpoint_epochs,
        training_probe_pairs=_positive_integer(
            cfg.training.training_probe_pairs, "The training-probe pair count"
        ),
        torch_threads=_positive_integer(
            cfg.training.torch_threads, "The PyTorch thread count"
        ),
    )
    dropout = _non_negative_float(cfg.model.dropout, "Dropout")
    if dropout >= 1:
        raise ValueError("Dropout must be less than one")
    return EncoderDecoderSettings(
        corpus_resource=str(cfg.corpus.resource),
        corpus_sha256=str(cfg.corpus.sha256),
        limits=limits,
        embedding_size=_positive_integer(
            cfg.model.embedding_size, "The embedding size"
        ),
        hidden_size=_positive_integer(cfg.model.hidden_size, "The hidden size"),
        dropout=dropout,
        training=training,
    )


def _integer_sequence(values: Any, name: str) -> tuple[int, ...]:
    result = tuple(_finite_integer(value, name) for value in values)
    if any(value < 0 for value in result):
        raise ValueError(f"{name} must contain non-negative integers")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique values")
    if tuple(sorted(result)) != result:
        raise ValueError(f"{name} must be sorted in increasing order")
    return result


def _positive_integer(value: Any, name: str) -> int:
    result = _finite_integer(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _non_negative_integer(value: Any, name: str) -> int:
    result = _finite_integer(value, name)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _finite_integer(value: Any, name: str) -> int:
    error = ValueError(f"{name} must contain only finite integers")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    try:
        numeric = _finite_float(value, name)
        if not numeric.is_integer():
            raise error
        return int(numeric)
    except (TypeError, ValueError, OverflowError) as exc:
        raise error from exc


def _positive_float(value: Any, name: str) -> float:
    result = _finite_float(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return result


def _non_negative_float(value: Any, name: str) -> float:
    result = _finite_float(value, name)
    if result < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return result


def _finite_float(value: Any, name: str) -> float:
    error = ValueError(f"{name} must be a finite number")
    if isinstance(value, bool):
        raise error
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise error from exc
    if not math.isfinite(result):
        raise error
    return result
