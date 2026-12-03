"""Shared configuration and result fixtures for self-attention tests."""

from collections.abc import Sequence
from functools import lru_cache

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from spbunn.attention.pipeline import (
    SelfAttentionResult,
    evaluate_self_attention,
    produce_self_attention_input,
)
from spbunn.utils.common import get_config_path


def compose_self_attention_config(
    config_name: str = "config_test_self_attention",
    overrides: Sequence[str] = (),
) -> DictConfig:
    """Compose one self-attention configuration from the real config directory."""
    with initialize_config_dir(
        config_dir=str(get_config_path()),
        job_name="self_attention_test",
        version_base="1.3",
    ):
        return compose(config_name=config_name, overrides=list(overrides))


@lru_cache(maxsize=1)
def reduced_self_attention_result() -> SelfAttentionResult:
    """Train the tiny example once for independent reporting checks."""
    return evaluate_self_attention(
        produce_self_attention_input(compose_self_attention_config())
    )
