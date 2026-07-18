from __future__ import annotations

import math

import torch
from torch import nn


class GRUSeq2Seq(nn.Module):
    """Compact GRU encoder-decoder with dot-product cross-attention."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        embedding_dim: int = 192,
        hidden_size: int = 384,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.encoder = nn.GRU(embedding_dim, hidden_size, num_layers, batch_first=True, dropout=recurrent_dropout)
        self.decoder = nn.GRU(embedding_dim + hidden_size, hidden_size, num_layers, batch_first=True, dropout=recurrent_dropout)
        self.output = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lengths = source.ne(self.pad_id).sum(dim=1).cpu()
        embedded = self.dropout(self.embedding(source))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        packed_outputs, hidden = self.encoder(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True, total_length=source.size(1))
        return outputs, hidden, source.ne(self.pad_id)

    def decode_step(self, decoder_token: torch.Tensor, hidden: torch.Tensor, encoder_outputs: torch.Tensor, source_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate one token distribution while attending over non-padding source states."""
        query = hidden[-1].unsqueeze(-1)
        scores = torch.bmm(encoder_outputs, query).squeeze(-1)
        scores = scores.masked_fill(~source_mask, float("-inf"))
        attention = torch.softmax(scores, dim=-1)
        context = torch.bmm(attention.unsqueeze(1), encoder_outputs)
        embedded = self.dropout(self.embedding(decoder_token))
        decoded, next_hidden = self.decoder(torch.cat([embedded, context], dim=-1), hidden)
        return self.output(decoded[:, -1]), next_hidden

    def forward(self, source: torch.Tensor, decoder_input: torch.Tensor) -> torch.Tensor:
        encoder_outputs, hidden, source_mask = self.encode(source)
        logits = []
        for position in range(decoder_input.size(1)):
            step_logits, hidden = self.decode_step(decoder_input[:, position : position + 1], hidden, encoder_outputs, source_mask)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)

    @torch.inference_mode()
    def beam_decode(
        self,
        source: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 96,
        beam_size: int = 5,
    ) -> list[int]:
        if source.shape[0] != 1:
            raise ValueError("beam_decode accepts one source molecule at a time")
        device = source.device
        encoder_outputs, initial_hidden, source_mask = self.encode(source)
        beams: list[tuple[list[int], float, torch.Tensor, bool]] = [([bos_id], 0.0, initial_hidden, False)]
        for _ in range(max_len):
            candidates: list[tuple[list[int], float, torch.Tensor, bool]] = []
            for tokens, score, hidden, finished in beams:
                if finished:
                    candidates.append((tokens, score, hidden, True))
                    continue
                input_token = torch.tensor([[tokens[-1]]], device=device)
                logits, next_hidden = self.decode_step(input_token, hidden, encoder_outputs, source_mask)
                log_probs = torch.log_softmax(logits, dim=-1)[0]
                values, indices = torch.topk(log_probs, beam_size)
                for value, index in zip(values.tolist(), indices.tolist()):
                    new_tokens = tokens + [index]
                    candidates.append((new_tokens, score + value, next_hidden, index == eos_id))
            def normalized_score(item: tuple[list[int], float, torch.Tensor, bool]) -> float:
                length = max(1, len(item[0]) - 1)
                return item[1] / math.pow(length, 0.7)
            beams = sorted(candidates, key=normalized_score, reverse=True)[:beam_size]
            if all(item[3] for item in beams):
                break
        completed = [item for item in beams if item[3]] or beams
        return max(completed, key=lambda item: item[1] / math.pow(max(1, len(item[0]) - 1), 0.7))[0]
