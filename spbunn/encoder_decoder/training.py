"""Deterministic optimization, evaluation, and best-exact checkpoint selection."""

import copy
import math
import random
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
from torch.nn import functional as F

from spbunn.encoder_decoder.data import (
    PAD,
    BPETokenizer,
    EncodedSentencePair,
    PreparedCorpus,
    Split,
    russian_words,
)
from spbunn.encoder_decoder.model import FinalStateEncoderDecoder, make_batch


@dataclass(frozen=True)
class TrainingSettings:
    """Numerical settings for one encoder-decoder experiment."""

    epochs: int
    batch_size: int
    evaluation_batch_size: int
    learning_rate: float
    gradient_clip: float
    model_seed: int
    data_seed: int
    maximum_generated_tokens: int
    checkpoint_epochs: tuple[int, ...]
    training_probe_pairs: int
    torch_threads: int


@dataclass(frozen=True)
class EvaluationMetrics:
    """Teacher-forced BPE loss and free-running word exact match."""

    loss: float
    exact_match: float
    pair_count: int


@dataclass(frozen=True)
class TranslationExample:
    """One unfiltered source, reference, prediction, and exact-match outcome."""

    split: Split
    english: str
    reference: str
    prediction: str
    attribution: str
    exact_match: bool


@dataclass(frozen=True)
class TrainingPoint:
    """Measurements and optional fixed-sample translations for one epoch."""

    epoch: int
    seconds: float
    training_loss: float | None
    validation: EvaluationMetrics
    gradient_norm_mean: float | None
    gradient_norm_max: float | None
    translations: tuple[TranslationExample, ...]


@dataclass(frozen=True)
class TrainingResult:
    """Complete detached history and final best-checkpoint evaluation."""

    history: tuple[TrainingPoint, ...]
    best_epoch: int
    validation: EvaluationMetrics
    test: EvaluationMetrics
    training_probe: EvaluationMetrics
    translations: tuple[TranslationExample, ...]
    shortest_translations: tuple[TranslationExample, ...]


def masked_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Calculate mean cross-entropy over non-PAD target BPE tokens."""
    if logits.ndim != 3 or target.ndim != 2 or logits.shape[:2] != target.shape:
        raise ValueError(
            "Logits and targets have inconsistent batch or time dimensions"
        )
    if int(target.ne(PAD).sum()) == 0:
        raise ValueError("The target batch must contain a non-PAD token")
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=PAD
    )


def train_encoder_decoder(
    model: FinalStateEncoderDecoder, corpus: PreparedCorpus, settings: TrainingSettings
) -> TrainingResult:
    """Train, retain the best validation-exact state, and then evaluate test data."""
    _validate_training_settings(settings)
    with torch.random.fork_rng(devices=[]), _torch_threads(settings.torch_threads):
        torch.manual_seed(settings.model_seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
        fixed_samples = fixed_translation_samples(corpus)
        history: list[TrainingPoint] = []
        best_epoch = 0
        best_validation = evaluate_model(
            model, corpus.validation, corpus.target_tokenizer, settings
        )
        best_state = copy.deepcopy(model.state_dict())
        history.append(
            TrainingPoint(
                epoch=0,
                seconds=0.0,
                training_loss=None,
                validation=best_validation,
                gradient_norm_mean=None,
                gradient_norm_max=None,
                translations=(
                    translate_records(
                        model, fixed_samples, corpus.target_tokenizer, settings
                    )
                    if 0 in settings.checkpoint_epochs
                    else ()
                ),
            )
        )
        for epoch in range(1, settings.epochs + 1):
            started = time.monotonic()
            training_loss, gradient_mean, gradient_max = _train_epoch(
                model, optimizer, corpus.training, settings, epoch
            )
            validation = evaluate_model(
                model, corpus.validation, corpus.target_tokenizer, settings
            )
            if _is_better(epoch, validation, best_epoch, best_validation):
                best_epoch = epoch
                best_validation = validation
                best_state = copy.deepcopy(model.state_dict())
            history.append(
                TrainingPoint(
                    epoch=epoch,
                    seconds=time.monotonic() - started,
                    training_loss=training_loss,
                    validation=validation,
                    gradient_norm_mean=gradient_mean,
                    gradient_norm_max=gradient_max,
                    translations=(
                        translate_records(
                            model, fixed_samples, corpus.target_tokenizer, settings
                        )
                        if epoch in settings.checkpoint_epochs
                        else ()
                    ),
                )
            )
        model.load_state_dict(best_state)
        test = evaluate_model(model, corpus.test, corpus.target_tokenizer, settings)
        training_probe = evaluate_model(
            model,
            corpus.training[: settings.training_probe_pairs],
            corpus.target_tokenizer,
            settings,
        )
        return TrainingResult(
            history=tuple(history),
            best_epoch=best_epoch,
            validation=best_validation,
            test=test,
            training_probe=training_probe,
            translations=translate_records(
                model, fixed_samples, corpus.target_tokenizer, settings
            ),
            shortest_translations=translate_records(
                model,
                shortest_translation_samples(corpus),
                corpus.target_tokenizer,
                settings,
            ),
        )


def evaluate_model(
    model: FinalStateEncoderDecoder,
    records: Sequence[EncodedSentencePair],
    tokenizer: BPETokenizer,
    settings: TrainingSettings,
) -> EvaluationMetrics:
    """Evaluate teacher-forced loss and greedy exact match on the same records."""
    if not records:
        raise ValueError("Evaluation records must not be empty")
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    exact = 0
    with torch.no_grad():
        for start in range(0, len(records), settings.evaluation_batch_size):
            selected = records[start : start + settings.evaluation_batch_size]
            batch = make_batch(selected)
            logits = model(batch.source, batch.source_lengths, batch.decoder_input)
            count = int(batch.target.ne(PAD).sum())
            total = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                batch.target.reshape(-1),
                ignore_index=PAD,
                reduction="sum",
            )
            total_loss += float(total.detach())
            total_tokens += count
            predictions = model.greedy_ids(
                batch.source,
                batch.source_lengths,
                max_length=settings.maximum_generated_tokens,
            )
            for record, identifiers in zip(selected, predictions, strict=True):
                prediction = tokenizer.decode_ids(list(identifiers))
                exact += russian_words(prediction) == record.raw.target_words
    if was_training:
        model.train()
    return EvaluationMetrics(
        loss=total_loss / total_tokens,
        exact_match=exact / len(records),
        pair_count=len(records),
    )


def translate_records(
    model: FinalStateEncoderDecoder,
    records: Sequence[EncodedSentencePair],
    tokenizer: BPETokenizer,
    settings: TrainingSettings,
) -> tuple[TranslationExample, ...]:
    """Decode records in their given order without output-quality filtering."""
    was_training = model.training
    model.eval()
    result: list[TranslationExample] = []
    with torch.no_grad():
        for start in range(0, len(records), settings.evaluation_batch_size):
            selected = records[start : start + settings.evaluation_batch_size]
            batch = make_batch(selected)
            predictions = model.greedy_ids(
                batch.source,
                batch.source_lengths,
                max_length=settings.maximum_generated_tokens,
            )
            for record, identifiers in zip(selected, predictions, strict=True):
                prediction = tokenizer.decode_ids(list(identifiers))
                result.append(
                    TranslationExample(
                        split=record.raw.split,
                        english=record.raw.english,
                        reference=record.raw.russian,
                        prediction=prediction,
                        attribution=record.raw.attribution,
                        exact_match=russian_words(prediction)
                        == record.raw.target_words,
                    )
                )
    if was_training:
        model.train()
    return tuple(result)


def fixed_translation_samples(
    corpus: PreparedCorpus,
) -> tuple[EncodedSentencePair, ...]:
    """Return the first three records from each split."""
    return corpus.training[:3] + corpus.validation[:3] + corpus.test[:3]


def shortest_translation_samples(
    corpus: PreparedCorpus,
) -> tuple[EncodedSentencePair, ...]:
    """Return three deterministic shortest records from each split."""
    result: list[EncodedSentencePair] = []
    for records in (corpus.training, corpus.validation, corpus.test):
        ordered = sorted(
            enumerate(records),
            key=lambda item: (
                len(item[1].raw.source_words),
                len(item[1].raw.target_words),
                item[0],
            ),
        )
        result.extend(records[index] for index, _ in ordered[:3])
    return tuple(result)


def _train_epoch(
    model: FinalStateEncoderDecoder,
    optimizer: torch.optim.Optimizer,
    records: tuple[EncodedSentencePair, ...],
    settings: TrainingSettings,
    epoch: int,
) -> tuple[float, float, float]:
    model.train()
    shuffled = list(records)
    random.Random(settings.data_seed + epoch).shuffle(shuffled)
    total_loss = 0.0
    total_tokens = 0
    gradient_norms = []
    for start in range(0, len(shuffled), settings.batch_size):
        batch = make_batch(shuffled[start : start + settings.batch_size])
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.source, batch.source_lengths, batch.decoder_input)
        loss = masked_cross_entropy(logits, batch.target)
        if not math.isfinite(float(loss.detach())):
            raise FloatingPointError(
                f"Non-finite encoder-decoder loss at epoch {epoch}"
            )
        count = int(batch.target.ne(PAD).sum())
        total_loss += float(loss.detach()) * count
        total_tokens += count
        loss.backward()
        gradient_norms.append(
            float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), settings.gradient_clip
                )
            )
        )
        optimizer.step()
    return (
        total_loss / total_tokens,
        sum(gradient_norms) / len(gradient_norms),
        max(gradient_norms),
    )


def _is_better(
    epoch: int,
    candidate: EvaluationMetrics,
    best_epoch: int,
    best: EvaluationMetrics,
) -> bool:
    if candidate.exact_match != best.exact_match:
        return candidate.exact_match > best.exact_match
    if candidate.loss != best.loss:
        return candidate.loss < best.loss
    return epoch < best_epoch


def _validate_training_settings(settings: TrainingSettings) -> None:
    if settings.epochs <= 0:
        raise ValueError("The epoch count must be positive")
    if settings.batch_size <= 0 or settings.evaluation_batch_size <= 0:
        raise ValueError("Batch sizes must be positive")
    if settings.learning_rate <= 0 or not math.isfinite(settings.learning_rate):
        raise ValueError("The learning rate must be finite and positive")
    if settings.gradient_clip <= 0 or not math.isfinite(settings.gradient_clip):
        raise ValueError("The gradient clip must be finite and positive")
    if settings.model_seed < 0 or settings.data_seed < 0:
        raise ValueError("Random seeds must be non-negative")
    if settings.maximum_generated_tokens <= 0 or settings.training_probe_pairs <= 0:
        raise ValueError("Generation and training-probe limits must be positive")
    if settings.torch_threads <= 0:
        raise ValueError("The PyTorch thread count must be positive")
    expected = (0,) + tuple(range(1, settings.epochs + 1))
    if any(epoch not in expected for epoch in settings.checkpoint_epochs):
        raise ValueError("A translation checkpoint is outside the training range")
    if len(set(settings.checkpoint_epochs)) != len(settings.checkpoint_epochs):
        raise ValueError("Translation checkpoints must be unique")
    if tuple(sorted(settings.checkpoint_epochs)) != settings.checkpoint_epochs:
        raise ValueError("Translation checkpoints must be sorted")


@contextmanager
def _torch_threads(count: int) -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(previous)
