"""Repeated-sequence generation and target-mask checks."""

import torch

from spbunn.attention.data import make_fixed_repeat_batch, make_two_copy_batch


def test_two_copy_structure_masks_and_local_determinism() -> None:
    generator = torch.Generator().manual_seed(17)
    batch = make_two_copy_batch(
        batch_size=24,
        ordinary_vocab_size=5,
        minimum_prefix_length=2,
        maximum_prefix_length=4,
        generator=generator,
    )

    assert batch.tokens.shape == (24, 9)
    assert batch.prefix_lengths.min() >= 2
    assert batch.prefix_lengths.max() <= 4
    assert len(set(batch.prefix_lengths.tolist())) > 1
    assert torch.all(batch.tokens[:, 0] == 5)
    for row, prefix_length in enumerate(batch.prefix_lengths.tolist()):
        tokens = batch.tokens[row]
        prefix = tokens[1 : prefix_length + 1]
        assert torch.equal(prefix, tokens[prefix_length + 1 : 2 * prefix_length + 1])
        assert torch.all(tokens[2 * prefix_length + 1 :] == 6)
        assert batch.first_mask[row].sum() == prefix_length
        assert batch.repeat_mask[row].sum() == prefix_length
        assert batch.valid_mask[row].sum() == 2 * prefix_length
        assert not batch.first_mask[row, prefix_length:].any()
        assert not batch.repeat_mask[row, :prefix_length].any()
    assert not (batch.first_mask & batch.repeat_mask).any()


def test_two_copy_generation_is_repeatable_without_global_rng_changes() -> None:
    state = torch.random.get_rng_state()
    kwargs = {
        "batch_size": 4,
        "ordinary_vocab_size": 7,
        "minimum_prefix_length": 3,
        "maximum_prefix_length": 5,
    }
    first = make_two_copy_batch(**kwargs, generator=torch.Generator().manual_seed(91))
    second = make_two_copy_batch(**kwargs, generator=torch.Generator().manual_seed(91))

    assert torch.equal(first.tokens, second.tokens)
    assert torch.equal(first.prefix_lengths, second.prefix_lengths)
    assert torch.equal(torch.random.get_rng_state(), state)


def test_fixed_four_copy_batch_uses_all_later_targets() -> None:
    batch = make_fixed_repeat_batch(
        batch_size=3,
        ordinary_vocab_size=11,
        prefix_length=3,
        repeats=4,
        generator=torch.Generator().manual_seed(4),
    )

    assert batch.tokens.shape == (3, 13)
    assert batch.first_mask.shape == batch.repeat_mask.shape == (3, 12)
    assert batch.first_mask.sum(dim=1).tolist() == [3, 3, 3]
    assert batch.repeat_mask.sum(dim=1).tolist() == [9, 9, 9]
    for row in range(3):
        prefix = batch.tokens[row, 1:4]
        for repeat in range(4):
            start = 1 + 3 * repeat
            assert torch.equal(prefix, batch.tokens[row, start : start + 3])
