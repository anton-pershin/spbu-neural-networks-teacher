"""Model, optimization, greedy decoding, and checkpoint checks."""

import random

import pytest
import torch
from torch.nn import functional as F

from spbunn.encoder_decoder import training as training_module
from spbunn.encoder_decoder.data import BOS, EOS, PAD
from spbunn.encoder_decoder.model import (
    FinalStateEncoderDecoder,
    make_batch,
    parameter_count,
)
from spbunn.encoder_decoder.pipeline import evaluate_encoder_decoder_experiment
from spbunn.encoder_decoder.training import (
    EvaluationMetrics,
    _is_better,
    evaluate_model,
    masked_cross_entropy,
    train_encoder_decoder,
)
from tests.encoder_decoder_helpers import (
    assert_same_training,
    tiny_encoder_decoder_result,
    tiny_experiment_input,
)


def _model(source_size: int = 16, target_size: int = 16, dropout: float = 0.0):
    return FinalStateEncoderDecoder(
        source_size,
        target_size,
        embedding_size=8,
        hidden_size=8,
        dropout=dropout,
    )


def test_production_model_shape_and_parameter_count() -> None:
    model = FinalStateEncoderDecoder(
        1052,
        1059,
        embedding_size=128,
        hidden_size=256,
        dropout=0.2,
    )

    assert parameter_count(model) == 1_563_043
    assert model.encoder.bidirectional
    assert not model.decoder.bidirectional
    assert model.encoder.num_layers == model.decoder.num_layers == 1
    assert model.initial_decoder.in_features == 512
    assert model.initial_decoder.out_features == 256
    assert not any("attention" in name.lower() for name, _ in model.named_modules())
    assert not hasattr(model, "encoder_attention")


def test_packed_final_state_matches_individual_states_for_uneven_lengths() -> None:
    experiment = tiny_experiment_input()
    records = experiment.corpus.training[:2]
    model = _model(
        len(experiment.corpus.source_tokenizer.tokens),
        len(experiment.corpus.target_tokenizer.tokens),
    )
    model.eval()
    batch = make_batch(records)

    combined = model.encode_final_state(batch.source, batch.source_lengths)
    separate = [
        model.encode_final_state(
            batch.source[index : index + 1, :length],
            batch.source_lengths[index : index + 1],
        )
        for index, length in enumerate(batch.source_lengths.tolist())
    ]

    for index, expected in enumerate(separate):
        torch.testing.assert_close(combined[:, index], expected[0])


def test_batch_uses_bos_eos_and_padding() -> None:
    experiment = tiny_experiment_input()
    records = experiment.corpus.training[:2]

    batch = make_batch(records)

    assert batch.decoder_input[0, 0] == BOS
    assert batch.target[0, len(records[0].target_ids)] == EOS
    assert batch.source[0, len(records[0].source_ids)] == EOS
    assert batch.source_lengths.tolist() == [
        len(record.source_ids) + 1 for record in records
    ]
    for row, record in enumerate(records):
        target_width = len(record.target_ids) + 1
        assert torch.all(batch.target[row, target_width:] == PAD)


def test_masked_loss_matches_independent_nonpad_mean() -> None:
    logits = torch.tensor(
        [
            [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [9.0, 0.0, 0.0]],
            [[0.0, 2.0, 0.0], [9.0, 0.0, 0.0], [9.0, 0.0, 0.0]],
        ]
    )
    target = torch.tensor([[0, 1, 0], [1, 0, 0]])
    expected = (
        F.cross_entropy(logits[0, 0], target[0, 0])
        + F.cross_entropy(logits[0, 1], target[0, 1])
        + F.cross_entropy(logits[1, 0], target[1, 0])
    ) / 3

    assert torch.allclose(masked_cross_entropy(logits, target), expected)
    with pytest.raises(ValueError, match="non-PAD"):
        masked_cross_entropy(logits, torch.zeros_like(target))


def test_greedy_suppresses_pad_bos_and_stops_at_eos() -> None:
    model = _model(target_size=5)
    source = torch.tensor([[4, 4, EOS]], dtype=torch.long)
    lengths = torch.tensor([3])
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.readout.bias[:] = torch.tensor([100.0, 100.0, 10.0, 0.0, 0.0])

    predictions = model.greedy_ids(source, lengths, max_length=5)

    assert predictions == ((EOS,),)


def test_greedy_enforces_length_limit() -> None:
    model = _model(target_size=5)
    source = torch.tensor([[4, 4, EOS]], dtype=torch.long)
    lengths = torch.tensor([3])
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.readout.bias[:] = torch.tensor([100.0, 100.0, 0.0, 0.0, 10.0])

    predictions = model.greedy_ids(source, lengths, max_length=3)

    assert predictions == ((4, 4, 4),)


def test_tiny_experiment_is_deterministic_and_restores_global_state() -> None:
    first = tiny_encoder_decoder_result()
    torch.manual_seed(12345)
    before = torch.random.get_rng_state()
    previous_threads = torch.get_num_threads()

    second = evaluate_encoder_decoder_experiment(tiny_experiment_input())

    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.get_num_threads() == previous_threads
    assert_same_training(first.training, second.training)
    assert len(first.training.history) == 3
    assert first.training.test.pair_count == 3
    assert first.training.training_probe.pair_count == 3
    assert all(len(point.translations) == 9 for point in first.training.history)
    assert len(first.training.shortest_translations) == 9
    assert all(example.attribution for example in first.training.translations)


def test_training_changes_parameters_and_restores_evaluation_mode() -> None:
    experiment = tiny_experiment_input()
    model = _model(
        len(experiment.corpus.source_tokenizer.tokens),
        len(experiment.corpus.target_tokenizer.tokens),
        dropout=0.1,
    )
    before = [parameter.detach().clone() for parameter in model.parameters()]

    result = train_encoder_decoder(
        model, experiment.corpus, experiment.settings.training
    )

    assert any(
        not torch.equal(original, parameter.detach())
        for original, parameter in zip(before, model.parameters(), strict=True)
    )
    assert result.best_epoch in {0, 1, 2}
    model.train()
    evaluate_model(
        model,
        experiment.corpus.validation,
        experiment.corpus.target_tokenizer,
        experiment.settings.training,
    )
    assert model.training


def test_best_checkpoint_tie_breaking() -> None:
    best = EvaluationMetrics(loss=1.0, exact_match=0.2, pair_count=10)
    assert _is_better(2, EvaluationMetrics(1.2, 0.3, 10), 1, best)
    assert not _is_better(2, EvaluationMetrics(1.2, 0.1, 10), 1, best)
    assert _is_better(2, EvaluationMetrics(0.9, 0.2, 10), 1, best)
    assert not _is_better(2, EvaluationMetrics(1.1, 0.2, 10), 1, best)
    assert not _is_better(2, best, 1, best)
    assert _is_better(0, best, 1, best)


def test_test_metrics_are_evaluated_only_after_checkpoint_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = tiny_experiment_input()
    model = _model(
        len(experiment.corpus.source_tokenizer.tokens),
        len(experiment.corpus.target_tokenizer.tokens),
    )
    calls = []
    original = training_module.evaluate_model

    def track_evaluation(model_arg, records, tokenizer, settings):
        if records is experiment.corpus.test:
            calls.append("test")
        elif records is experiment.corpus.validation:
            calls.append("validation")
        else:
            calls.append("training")
        return original(model_arg, records, tokenizer, settings)

    monkeypatch.setattr(training_module, "evaluate_model", track_evaluation)
    train_encoder_decoder(model, experiment.corpus, experiment.settings.training)

    assert calls.count("test") == 1
    assert calls.index("test") > max(
        index for index, name in enumerate(calls) if name == "validation"
    )


def test_non_finite_training_loss_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = tiny_experiment_input()
    model = _model(
        len(experiment.corpus.source_tokenizer.tokens),
        len(experiment.corpus.target_tokenizer.tokens),
    )

    def non_finite_loss(logits, target):
        del logits, target
        return torch.tensor(float("nan"), requires_grad=True)

    monkeypatch.setattr(training_module, "masked_cross_entropy", non_finite_loss)
    with pytest.raises(FloatingPointError, match="Non-finite encoder-decoder loss"):
        train_encoder_decoder(model, experiment.corpus, experiment.settings.training)


def test_local_batch_shuffle_does_not_use_global_python_random() -> None:
    experiment = tiny_experiment_input()
    model = _model(
        len(experiment.corpus.source_tokenizer.tokens),
        len(experiment.corpus.target_tokenizer.tokens),
    )
    random.seed(123)
    before = random.getstate()

    train_encoder_decoder(model, experiment.corpus, experiment.settings.training)

    assert random.getstate() == before
