"""Final-state-only GRU encoder-decoder and padded batches."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from spbunn.encoder_decoder.data import BOS, EOS, PAD, EncodedSentencePair


@dataclass(frozen=True)
class EncodedBatch:
    """Padded source, teacher-forcing input, target, and true source lengths."""

    source: torch.Tensor
    source_lengths: torch.Tensor
    decoder_input: torch.Tensor
    target: torch.Tensor


class FinalStateEncoderDecoder(nn.Module):
    """Translate with only a bridged final encoder state and no attention."""

    def __init__(
        self,
        source_size: int,
        target_size: int,
        *,
        embedding_size: int,
        hidden_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if source_size <= 4 or target_size <= 4:
            raise ValueError(
                "Source and target vocabularies must contain ordinary tokens"
            )
        if embedding_size <= 0 or hidden_size <= 0:
            raise ValueError("Embedding and hidden sizes must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("Dropout must be in [0, 1)")
        self.source_embedding = nn.Embedding(
            source_size, embedding_size, padding_idx=PAD
        )
        self.target_embedding = nn.Embedding(
            target_size, embedding_size, padding_idx=PAD
        )
        self.encoder = nn.GRU(
            embedding_size, hidden_size, batch_first=True, bidirectional=True
        )
        self.initial_decoder = nn.Linear(2 * hidden_size, hidden_size)
        self.decoder = nn.GRU(embedding_size, hidden_size, batch_first=True)
        self.readout = nn.Linear(hidden_size, target_size)
        self.dropout = nn.Dropout(dropout)

    def encode_final_state(
        self, source: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        """Discard encoder outputs and bridge only the final directional states."""
        packed = pack_padded_sequence(
            self.dropout(self.source_embedding(source)),
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.encoder(packed)
        bridged = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        return torch.tanh(self.initial_decoder(bridged)).unsqueeze(0)

    def forward(
        self, source: torch.Tensor, lengths: torch.Tensor, decoder_input: torch.Tensor
    ) -> torch.Tensor:
        """Calculate teacher-forced target logits without encoder-output reads."""
        initial = self.encode_final_state(source, lengths)
        embedded = self.dropout(self.target_embedding(decoder_input))
        decoder_output, _ = self.decoder(embedded, initial)
        return self.readout(self.dropout(decoder_output))

    @torch.no_grad()
    def greedy_ids(
        self, source: torch.Tensor, lengths: torch.Tensor, *, max_length: int
    ) -> tuple[tuple[int, ...], ...]:
        """Decode greedily with PAD/BOS suppressed and per-sequence EOS stopping."""
        if max_length <= 0:
            raise ValueError("The maximum generated length must be positive")
        initial = self.encode_final_state(source, lengths)
        current = torch.full((source.shape[0], 1), BOS, dtype=torch.long)
        finished = torch.zeros(source.shape[0], dtype=torch.bool)
        predictions: list[list[int]] = [[] for _ in range(source.shape[0])]
        hidden = initial
        for _ in range(max_length):
            decoder_output, hidden = self.decoder(
                self.target_embedding(current), hidden
            )
            logits = self.readout(decoder_output)
            logits[..., [PAD, BOS]] = -torch.inf
            current = logits.argmax(dim=-1)
            for index, token in enumerate(current[:, 0].tolist()):
                if not finished[index]:
                    predictions[index].append(token)
                    if token == EOS:
                        finished[index] = True
            if bool(finished.all()):
                break
        return tuple(tuple(ids) for ids in predictions)


def make_batch(records: Sequence[EncodedSentencePair]) -> EncodedBatch:
    """Pad a nonempty sequence of encoded pairs into one CPU batch."""
    if not records:
        raise ValueError("A batch must contain at least one sentence pair")
    source = [list(record.source_ids) + [EOS] for record in records]
    decoder_input = [[BOS] + list(record.target_ids) for record in records]
    target = [list(record.target_ids) + [EOS] for record in records]
    if any(not ids for ids in source + target):
        raise ValueError("Encoded source and target sequences must not be empty")
    lengths = torch.tensor([len(ids) for ids in source], dtype=torch.long)
    source_tensor = _padded(source, max(lengths).item())
    input_tensor = _padded(decoder_input, max(map(len, target)))
    target_tensor = _padded(target, max(map(len, target)))
    return EncodedBatch(
        source=source_tensor,
        source_lengths=lengths,
        decoder_input=input_tensor,
        target=target_tensor,
    )


def parameter_count(model: FinalStateEncoderDecoder) -> int:
    """Return the number of trainable scalar model parameters."""
    return sum(parameter.numel() for parameter in model.parameters())


def _padded(sequences: list[list[int]], width: int) -> torch.Tensor:
    result = torch.full((len(sequences), width), PAD, dtype=torch.long)
    for row, identifiers in enumerate(sequences):
        result[row, : len(identifiers)] = torch.tensor(identifiers, dtype=torch.long)
    return result
