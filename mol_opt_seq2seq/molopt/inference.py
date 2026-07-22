from __future__ import annotations

from pathlib import Path

import torch

from molopt.data import Vocabulary, qed_token, selfies_tokens
from molopt.model import GRUSeq2Seq, TransformerSeq2Seq


def load_model(checkpoint_path: str | Path, device: torch.device):
    # 从检查点加载模型、词表和配置
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    vocab = Vocabulary.load(checkpoint_path.parent / "vocab.json")
    model_type = config.get("model_type", "gru")
    if model_type == "transformer":
        model = TransformerSeq2Seq(
            vocab_size=checkpoint["vocab_size"], pad_id=vocab.pad_id, embedding_dim=int(config["embedding_dim"]),
            hidden_size=int(config["hidden_size"]), num_layers=int(config["num_layers"]), dropout=float(config["dropout"]),
            num_heads=int(config["num_heads"]), ffn_dim=int(config["ffn_dim"]),
        ).to(device)
    else:
        model = GRUSeq2Seq(
            vocab_size=checkpoint["vocab_size"], pad_id=vocab.pad_id, embedding_dim=int(config["embedding_dim"]),
            hidden_size=int(config["hidden_size"]), num_layers=int(config["num_layers"]), dropout=float(config["dropout"]),
        ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()  # 设置为评估模式
    return model, vocab, config


def decode_selfies(model, vocab: Vocabulary, source_selfies: str, target_qed: float, device: torch.device, beam_size: int, max_len: int, similarity_bonus: float = 0.05) -> str:
    # 使用 Beam Search 生成分子 SELFIES
    source_tokens = [qed_token(target_qed)] + selfies_tokens(source_selfies)
    source = torch.tensor([vocab.encode(source_tokens)], dtype=torch.long, device=device)
    ids = model.beam_decode(source, vocab.bos_id, vocab.eos_id, max_len=max_len, beam_size=beam_size, similarity_bonus=similarity_bonus)
    return "".join(vocab.decode(ids))

