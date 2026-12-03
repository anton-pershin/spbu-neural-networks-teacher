"""Shared configuration and small encoder-decoder fixtures."""

from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from spbunn.encoder_decoder.data import (
    CorpusLimits,
    SentencePair,
    english_words,
    prepare_corpus,
    russian_words,
)
from spbunn.encoder_decoder.pipeline import (
    EncoderDecoderExperimentInput,
    EncoderDecoderExperimentResult,
    EncoderDecoderSettings,
    evaluate_encoder_decoder_experiment,
    produce_encoder_decoder_input,
)
from spbunn.encoder_decoder.training import TrainingResult, TrainingSettings
from spbunn.utils.common import get_config_path


def compose_encoder_decoder_config(
    config_name: str = "config_test_encoder_decoder", overrides: Sequence[str] = ()
) -> DictConfig:
    """Compose one real encoder-decoder configuration."""
    with initialize_config_dir(
        config_dir=str(get_config_path()),
        job_name="encoder_decoder_test",
        version_base="1.3",
    ):
        return compose(config_name=config_name, overrides=list(overrides))


@lru_cache(maxsize=1)
def reduced_encoder_decoder_result() -> EncoderDecoderExperimentResult:
    """Evaluate the reduced packaged-corpus experiment once."""
    return evaluate_encoder_decoder_experiment(
        produce_encoder_decoder_input(compose_encoder_decoder_config())
    )


@lru_cache(maxsize=1)
def tiny_experiment_input() -> EncoderDecoderExperimentInput:
    """Return a small in-memory experiment with hand-checkable sentences."""
    settings = EncoderDecoderSettings(
        corpus_resource="in-memory",
        corpus_sha256="0" * 64,
        limits=CorpusLimits(
            training_pairs=6, validation_pairs=3, test_pairs=3, bpe_merges=10
        ),
        embedding_size=8,
        hidden_size=8,
        dropout=0.1,
        training=TrainingSettings(
            epochs=2,
            batch_size=2,
            evaluation_batch_size=2,
            learning_rate=0.001,
            gradient_clip=1.0,
            model_seed=42,
            data_seed=1000,
            maximum_generated_tokens=16,
            checkpoint_epochs=(0, 1, 2),
            training_probe_pairs=3,
            torch_threads=1,
        ),
    )
    corpus = prepare_corpus(tiny_sentence_pairs(), settings.limits)
    return EncoderDecoderExperimentInput(
        settings=settings, corpus=corpus, preprocessing_seconds=0.0
    )


@lru_cache(maxsize=1)
def tiny_encoder_decoder_result() -> EncoderDecoderExperimentResult:
    """Evaluate the in-memory experiment once."""
    return evaluate_encoder_decoder_experiment(tiny_experiment_input())


def assert_same_training(first: TrainingResult, second: TrainingResult) -> None:
    """Compare deterministic evidence while excluding measured wall time."""
    assert first.best_epoch == second.best_epoch
    assert first.validation == second.validation
    assert first.test == second.test
    assert first.training_probe == second.training_probe
    assert first.translations == second.translations
    assert first.shortest_translations == second.shortest_translations
    assert len(first.history) == len(second.history)
    for left, right in zip(first.history, second.history, strict=True):
        assert replace(left, seconds=0.0) == replace(right, seconds=0.0)


def tiny_sentence_pairs() -> tuple[SentencePair, ...]:
    """Construct attributed pairs without reading the packaged corpus."""
    rows = (
        ("I am here.", "Я здесь.", "train"),
        ("You are kind.", "Ты добрый.", "train"),
        ("We agree.", "Мы согласны.", "train"),
        ("Tom is sad.", "Том грустный.", "train"),
        ("She is warm.", "Ей тепло.", "train"),
        ("He is bald.", "Он лысый.", "train"),
        ("I am bald.", "Я лысый.", "validation"),
        ("We are here.", "Мы здесь.", "validation"),
        ("Tom is kind.", "Том добрый.", "validation"),
        ("I am kind.", "Я добрый.", "test"),
        ("You are bald.", "Ты лысый.", "test"),
        ("We are kind.", "Мы добрые.", "test"),
    )
    return tuple(_pair(english, russian, split) for english, russian, split in rows)


def _pair(english: str, russian: str, split: str) -> SentencePair:
    return SentencePair(
        english=english,
        russian=russian,
        attribution="CC-BY 2.0 (France) Attribution: tester & example",
        split=split,  # type: ignore[arg-type]
        source_words=english_words(english),
        target_words=russian_words(russian),
    )
