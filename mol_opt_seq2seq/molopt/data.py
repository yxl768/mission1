from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import selfies as sf
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

# 特殊 token 定义
PAD = "<PAD>"  # padding，填充变长序列
BOS = "<BOS>"  # 开始 token
EOS = "<EOS>"  # 结束 token
UNK = "<UNK>"  # 未知 token
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]


class Vocabulary:
    # 词表类：管理 token 与 ID 的映射
    def __init__(self, tokens: list[str]):
        unique = list(dict.fromkeys(SPECIAL_TOKENS + sorted(tokens)))
        self.itos = unique  # index to string
        self.stoi = {token: idx for idx, token in enumerate(unique)}  # string to index

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS]

    def encode(self, tokens: list[str], add_bos: bool = False, add_eos: bool = True) -> list[int]:
        ids = [self.bos_id] if add_bos else []
        ids.extend(self.stoi.get(token, self.stoi[UNK]) for token in tokens)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], stop_at_eos: bool = True) -> list[str]:
        tokens: list[str] = []
        for idx in ids:
            token = self.itos[idx]
            if token == EOS and stop_at_eos:
                break
            if token not in SPECIAL_TOKENS:
                tokens.append(token)
        return tokens

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        instance = cls([])
        instance.itos = json.loads(Path(path).read_text(encoding="utf-8"))
        instance.stoi = {token: idx for idx, token in enumerate(instance.itos)}
        return instance


def qed_token(qed: float) -> str:
    """Map a requested QED into a compact, stable conditioning token."""
    bucket = min(9, max(0, int(qed * 10)))
    return f"<QED_{bucket}>"


def selfies_tokens(selfies: str) -> list[str]:
    # 将 SELFIES 字符串拆分为 token 列表
    return list(sf.split_selfies(selfies))


def build_vocab(frame: pd.DataFrame) -> Vocabulary:
    # 从训练数据构建词表，包含 QED 条件 token 和 SELFIES token
    tokens: list[str] = [f"<QED_{idx}>" for idx in range(10)]
    for column in ("source_selfies", "target_selfies"):
        for value in frame[column]:
            tokens.extend(selfies_tokens(value))
    return Vocabulary(tokens)


@dataclass
class PairExample:
    # 分子优化对的数据结构：包含源序列、目标序列及元数据
    source: torch.Tensor      # 源序列 ID 张量（含 QED 条件 token）
    target: torch.Tensor      # 目标序列 ID 张量（含 BOS）
    source_smiles: str        # 源分子 SMILES
    target_smiles: str        # 目标分子 SMILES
    source_qed: float         # 源分子 QED
    target_qed: float         # 目标分子 QED


class PairDataset(Dataset[PairExample]):
    # 分子优化对数据集：从 DataFrame 加载并编码为张量
    def __init__(self, frame: pd.DataFrame, vocab: Vocabulary):
        self.frame = frame.reset_index(drop=True)
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> PairExample:
        row = self.frame.iloc[index]
        # 源序列：QED 条件 token + SELFIES token
        source_tokens = [qed_token(float(row.target_qed))] + selfies_tokens(row.source_selfies)
        target_tokens = selfies_tokens(row.target_selfies)
        return PairExample(
            source=torch.tensor(self.vocab.encode(source_tokens), dtype=torch.long),
            target=torch.tensor(self.vocab.encode(target_tokens, add_bos=True), dtype=torch.long),
            source_smiles=row.source_smiles,
            target_smiles=row.target_smiles,
            source_qed=float(row.source_qed),
            target_qed=float(row.target_qed),
        )


def collate_pairs(examples: list[PairExample], pad_id: int) -> dict[str, object]:
    # 批处理函数：将多个样本合并为批次，处理变长序列
    return {
        "source": pad_sequence([item.source for item in examples], batch_first=True, padding_value=pad_id),
        "target": pad_sequence([item.target for item in examples], batch_first=True, padding_value=pad_id),
        "source_smiles": [item.source_smiles for item in examples],
        "target_smiles": [item.target_smiles for item in examples],
        "source_qed": torch.tensor([item.source_qed for item in examples]),
        "target_qed": torch.tensor([item.target_qed for item in examples]),
    }


def split_by_source(frame: pd.DataFrame, seed: int, train_fraction: float = 0.8, val_fraction: float = 0.1) -> dict[str, pd.DataFrame]:
    """Split on source molecules to prevent a source appearing in several splits."""
    # 按源分子划分数据集，防止数据泄漏
    sources = list(frame.source_smiles.drop_duplicates())
    random.Random(seed).shuffle(sources)
    train_end = int(len(sources) * train_fraction)
    val_end = int(len(sources) * (train_fraction + val_fraction))
    assignments = {
        "train": set(sources[:train_end]),
        "val": set(sources[train_end:val_end]),
        "test": set(sources[val_end:]),
    }
    return {name: frame[frame.source_smiles.isin(molecules)].reset_index(drop=True) for name, molecules in assignments.items()}

