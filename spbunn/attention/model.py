"""A minimal two-layer attention-only transformer with head ablation."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class ModelOutput:
    """Logits and detached-or-differentiable intermediate attention values."""

    logits: Tensor
    attentions: list[Tensor]
    head_outputs: list[Tensor]


class CausalAttention(nn.Module):
    """Multi-head causal scaled-dot-product self-attention."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1 or d_model % n_heads:
            raise ValueError("The model width must be divisible by the head count")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, state: Tensor, *, ablate: tuple[int, ...] = ()
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return the residual update, attention, and pre-projection head outputs."""
        batch_size, length, width = state.shape
        heads, head_width = self.n_heads, self.d_head

        def split(projection: nn.Linear) -> Tensor:
            return (
                projection(state)
                .view(batch_size, length, heads, head_width)
                .transpose(1, 2)
            )

        queries = split(self.query)
        keys = split(self.key)
        values = split(self.value)
        scores = queries @ keys.transpose(-2, -1) / math.sqrt(head_width)
        future_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=state.device),
            diagonal=1,
        )
        scores = scores.masked_fill(future_mask, float("-inf"))
        attention = scores.softmax(dim=-1)
        head_output = attention @ values
        for head in ablate:
            if head < 0 or head >= heads:
                raise ValueError(f"Invalid attention head index {head}")
            head_output[:, head] = 0.0
        merged = (
            head_output.transpose(1, 2).contiguous().view(batch_size, length, width)
        )
        return self.output(merged), attention, head_output


class AttentionOnlyTransformer(nn.Module):
    """Token/position embeddings, two residual attention layers, and unembedding."""

    def __init__(
        self,
        *,
        vocab_size: int,
        max_sequence_length: int,
        d_model: int,
        n_heads: int,
    ) -> None:
        super().__init__()
        if vocab_size < 3 or max_sequence_length < 3:
            raise ValueError("Vocabulary and sequence lengths are too small")
        self.d_model = d_model
        self.n_heads = n_heads
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_sequence_length, d_model)
        self.layers = nn.ModuleList(
            [CausalAttention(d_model, n_heads) for _ in range(2)]
        )
        self.unembedding = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        tokens: Tensor,
        *,
        ablations: dict[int, tuple[int, ...]] | None = None,
    ) -> ModelOutput:
        """Run next-token logits and retain both layers' attention calculations."""
        if tokens.ndim != 2:
            raise ValueError("The model input must have batch and time dimensions")
        length = tokens.shape[1]
        if length > self.position_embedding.num_embeddings:
            raise ValueError("The input exceeds the configured position embeddings")
        positions = torch.arange(length, device=tokens.device).unsqueeze(0)
        positions = positions.expand_as(tokens)
        state = self.token_embedding(tokens) + self.position_embedding(positions)
        attentions = []
        head_outputs = []
        for layer_index, layer in enumerate(self.layers):
            ablate = () if ablations is None else ablations.get(layer_index, ())
            update, attention, head_output = layer(state, ablate=ablate)
            state = state + update
            attentions.append(attention)
            head_outputs.append(head_output)
        return ModelOutput(
            logits=self.unembedding(state),
            attentions=attentions,
            head_outputs=head_outputs,
        )
