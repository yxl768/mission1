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
        # 编码阶段：处理输入序列，返回隐藏状态和 padding mask
        lengths = source.ne(self.pad_id).sum(dim=1).cpu()
        embedded = self.dropout(self.embedding(source))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        packed_outputs, hidden = self.encoder(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True, total_length=source.size(1))
        return outputs, hidden, source.ne(self.pad_id)

    def decode_step(self, decoder_token: torch.Tensor, hidden: torch.Tensor, encoder_outputs: torch.Tensor, source_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate one token distribution while attending over non-padding source states."""
        # 点积注意力：用解码器最后一层隐藏状态作为 query
        query = hidden[-1].unsqueeze(-1)
        scores = torch.bmm(encoder_outputs, query).squeeze(-1)
        scores = scores.masked_fill(~source_mask, float("-inf"))  # mask padding
        attention = torch.softmax(scores, dim=-1)
        context = torch.bmm(attention.unsqueeze(1), encoder_outputs)
        embedded = self.dropout(self.embedding(decoder_token))
        decoded, next_hidden = self.decoder(torch.cat([embedded, context], dim=-1), hidden)
        return self.output(decoded[:, -1]), next_hidden

    def forward(self, source: torch.Tensor, decoder_input: torch.Tensor) -> torch.Tensor:
        # 训练时使用 Teacher Forcing：逐步解码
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
        similarity_bonus: float = 0.05,
    ) -> list[int]:
        if source.shape[0] != 1:
            raise ValueError("beam_decode accepts one source molecule at a time")
        device = source.device
        encoder_outputs, initial_hidden, source_mask = self.encode(source)
        source_tokens = source[0].tolist()
        source_unique = set(source_tokens) - {self.pad_id}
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
                    if similarity_bonus > 0 and index in source_unique:
                        value += similarity_bonus
                    candidates.append((new_tokens, score + value, next_hidden, index == eos_id))
            def normalized_score(item: tuple[list[int], float, torch.Tensor, bool]) -> float:
                length = max(1, len(item[0]) - 1)
                return item[1] / math.pow(length, 0.7)
            beams = sorted(candidates, key=normalized_score, reverse=True)[:beam_size]
            if all(item[3] for item in beams):
                break
        completed = [item for item in beams if item[3]] or beams
        return max(completed, key=lambda item: item[1] / math.pow(max(1, len(item[0]) - 1), 0.7))[0]


class PositionalEncoding(nn.Module):
    # Transformer 位置编码：正弦/余弦函数实现
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.size(1)].transpose(0, 1)
        return self.dropout(x)


class TransformerSeq2Seq(nn.Module):
    # Transformer 编码器-解码器模型（多层自注意力）
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        embedding_dim: int = 128,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_heads: int = 4,
        ffn_dim: int = 512,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.pos_encoder = PositionalEncoding(embedding_dim, dropout)
        self.pos_decoder = PositionalEncoding(embedding_dim, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=num_heads, dim_feedforward=ffn_dim,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embedding_dim, nhead=num_heads, dim_feedforward=ffn_dim,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output = nn.Linear(embedding_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Transformer 编码阶段：自注意力处理输入序列
        source_mask = source.eq(self.pad_id)
        embedded = self.dropout(self.embedding(source))
        encoded = self.encoder(self.pos_encoder(embedded), src_key_padding_mask=source_mask)
        return encoded, source_mask

    def decode_step(self, decoder_input: torch.Tensor, encoder_outputs: torch.Tensor, source_mask: torch.Tensor) -> torch.Tensor:
        # Transformer 解码阶段：Masked 自注意力 + 交叉注意力
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(decoder_input.size(1)).to(decoder_input.device)  # 因果掩码
        embedded = self.dropout(self.embedding(decoder_input))
        decoded = self.decoder(
            self.pos_decoder(embedded), encoder_outputs,
            tgt_mask=tgt_mask, memory_key_padding_mask=source_mask,
        )
        return self.output(decoded)

    def forward(self, source: torch.Tensor, decoder_input: torch.Tensor) -> torch.Tensor:
        # 训练时并行解码
        encoder_outputs, source_mask = self.encode(source)
        logits = self.decode_step(decoder_input, encoder_outputs, source_mask)
        return logits

    @torch.inference_mode()
    def beam_decode(
        self,
        source: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 96,
        beam_size: int = 5,
        similarity_bonus: float = 0.05,
    ) -> list[int]:
        if source.shape[0] != 1:
            raise ValueError("beam_decode accepts one source molecule at a time")
        device = source.device
        encoder_outputs, source_mask = self.encode(source)
        source_tokens = source[0].tolist()
        source_unique = set(source_tokens) - {self.pad_id}
        beams: list[tuple[list[int], float, bool]] = [([bos_id], 0.0, False)]
        for _ in range(max_len):
            candidates: list[tuple[list[int], float, bool]] = []
            for tokens, score, finished in beams:
                if finished:
                    candidates.append((tokens, score, True))
                    continue
                input_tensor = torch.tensor([tokens], device=device)
                logits = self.decode_step(input_tensor, encoder_outputs, source_mask)
                log_probs = torch.log_softmax(logits[:, -1], dim=-1)[0]
                values, indices = torch.topk(log_probs, beam_size)
                for value, index in zip(values.tolist(), indices.tolist()):
                    new_tokens = tokens + [index]
                    if similarity_bonus > 0 and index in source_unique:
                        value += similarity_bonus
                    candidates.append((new_tokens, score + value, index == eos_id))
            def normalized_score(item: tuple[list[int], float, bool]) -> float:
                length = max(1, len(item[0]) - 1)
                return item[1] / math.pow(length, 0.7)
            beams = sorted(candidates, key=normalized_score, reverse=True)[:beam_size]
            if all(item[2] for item in beams):
                break
        completed = [item for item in beams if item[2]] or beams
        return max(completed, key=lambda item: item[1] / math.pow(max(1, len(item[0]) - 1), 0.7))[0]
