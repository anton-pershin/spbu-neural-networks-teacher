"""Deterministic repeated-token sequences and next-token target masks."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SequenceBatch:
    """Token IDs and boolean masks aligned with ``tokens[:, 1:]`` targets."""

    tokens: Tensor
    prefix_lengths: Tensor
    repeats: int
    first_mask: Tensor
    repeat_mask: Tensor

    @property
    def valid_mask(self) -> Tensor:
        """Return the mask of all non-padded next-token targets."""
        return self.first_mask | self.repeat_mask

    @property
    def max_sequence_length(self) -> int:
        """Return the input length including BOS."""
        return self.tokens.shape[1]


def make_two_copy_batch(
    *,
    batch_size: int,
    ordinary_vocab_size: int,
    minimum_prefix_length: int,
    maximum_prefix_length: int,
    generator: torch.Generator,
) -> SequenceBatch:
    """Generate BOS + random prefix + exact prefix copy + optional padding."""
    _validate_batch_settings(batch_size, ordinary_vocab_size)
    if minimum_prefix_length < 2 or maximum_prefix_length < minimum_prefix_length:
        raise ValueError("Prefix lengths must satisfy 2 <= minimum <= maximum")
    maximum_length = 1 + 2 * maximum_prefix_length
    prefix_lengths = torch.randint(
        minimum_prefix_length,
        maximum_prefix_length + 1,
        (batch_size,),
        generator=generator,
    )
    tokens = torch.full(
        (batch_size, maximum_length),
        ordinary_vocab_size + 1,
        dtype=torch.long,
    )
    tokens[:, 0] = ordinary_vocab_size
    for row, prefix_length in enumerate(prefix_lengths.tolist()):
        prefix = torch.randint(
            0, ordinary_vocab_size, (prefix_length,), generator=generator
        )
        tokens[row, 1 : prefix_length + 1] = prefix
        tokens[row, prefix_length + 1 : 2 * prefix_length + 1] = prefix
    return _batch_from_tokens(tokens, prefix_lengths, repeats=2)


def make_fixed_repeat_batch(
    *,
    batch_size: int,
    ordinary_vocab_size: int,
    prefix_length: int,
    repeats: int,
    generator: torch.Generator,
) -> SequenceBatch:
    """Generate BOS followed by a fixed number of exact random-prefix copies."""
    _validate_batch_settings(batch_size, ordinary_vocab_size)
    if prefix_length < 2:
        raise ValueError("The generalization prefix length must be at least two")
    if repeats < 2:
        raise ValueError("The number of repeats must be at least two")
    prefix_lengths = torch.full((batch_size,), prefix_length, dtype=torch.long)
    tokens = torch.zeros((batch_size, 1 + repeats * prefix_length), dtype=torch.long)
    tokens[:, 0] = ordinary_vocab_size
    for row in range(batch_size):
        prefix = torch.randint(
            0, ordinary_vocab_size, (prefix_length,), generator=generator
        )
        for repeat in range(repeats):
            start = 1 + repeat * prefix_length
            tokens[row, start : start + prefix_length] = prefix
    return _batch_from_tokens(tokens, prefix_lengths, repeats=repeats)


def _batch_from_tokens(
    tokens: Tensor, prefix_lengths: Tensor, *, repeats: int
) -> SequenceBatch:
    absolute_target = torch.arange(1, tokens.shape[1]).unsqueeze(0)
    lengths = prefix_lengths.unsqueeze(1)
    first_mask = absolute_target <= lengths
    repeat_mask = (absolute_target > lengths) & (absolute_target <= repeats * lengths)
    first_mask = first_mask.expand(tokens.shape[0], -1).clone()
    repeat_mask = repeat_mask.expand(tokens.shape[0], -1).clone()
    return SequenceBatch(
        tokens=tokens,
        prefix_lengths=prefix_lengths,
        repeats=repeats,
        first_mask=first_mask,
        repeat_mask=repeat_mask,
    )


def _validate_batch_settings(batch_size: int, ordinary_vocab_size: int) -> None:
    if batch_size < 1:
        raise ValueError("The batch size must be positive")
    if ordinary_vocab_size < 2:
        raise ValueError("The ordinary vocabulary must contain at least two tokens")
