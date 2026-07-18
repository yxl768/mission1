from __future__ import annotations

from pathlib import Path

import torch

from molopt.data import Vocabulary, qed_token, selfies_tokens
from molopt.model import GRUSeq2Seq


def load_model(checkpoint_path: str | Path, device: torch.device):
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    vocab = Vocabulary.load(checkpoint_path.parent / "vocab.json")
    model = GRUSeq2Seq(
        vocab_size=checkpoint["vocab_size"], pad_id=vocab.pad_id, embedding_dim=int(config["embedding_dim"]),
        hidden_size=int(config["hidden_size"]), num_layers=int(config["num_layers"]), dropout=float(config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vocab, config


def decode_selfies(model, vocab: Vocabulary, source_selfies: str, target_qed: float, device: torch.device, beam_size: int, max_len: int) -> str:
    source_tokens = [qed_token(target_qed)] + selfies_tokens(source_selfies)
    source = torch.tensor([vocab.encode(source_tokens)], dtype=torch.long, device=device)
    ids = model.beam_decode(source, vocab.bos_id, vocab.eos_id, max_len=max_len, beam_size=beam_size)
    return "".join(vocab.decode(ids))

