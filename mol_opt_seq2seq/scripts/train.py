from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from molopt.data import PairDataset, build_vocab, collate_pairs, split_by_source
from molopt.model import GRUSeq2Seq, TransformerSeq2Seq
from molopt.reporting import plot_training


def set_seed(seed: int) -> None:
    # 固定随机种子，确保实验可复现
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    # 解析设备配置，auto 自动选择 GPU/CPU
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def compute_token_overlap_loss(source: torch.Tensor, logits: torch.Tensor, pad_id: int) -> torch.Tensor:
    # 计算 token 重叠损失，鼓励生成与源序列相似的 token
    pred_tokens = logits.argmax(dim=-1)

    source_mask = source.ne(pad_id)
    pred_mask = pred_tokens.ne(pad_id)

    # 计算 token 重叠
    overlap_mask = source_mask.unsqueeze(1) & pred_mask.unsqueeze(2)
    source_expanded = source.unsqueeze(1).expand(-1, pred_tokens.size(1), -1)
    pred_expanded = pred_tokens.unsqueeze(2).expand(-1, -1, source.size(1))
    overlap = (source_expanded == pred_expanded) & overlap_mask
    overlap_count = overlap.sum(dim=2).float()
    source_len = source_mask.sum(dim=1, keepdim=True).float()
    pred_len = pred_mask.sum(dim=1, keepdim=True).float()
    jaccard = overlap_count / (source_len + pred_len - overlap_count + 1e-6)
    return (1.0 - jaccard.mean())


def run_epoch(model, loader, optimizer, loss_fn, device, grad_clip: float | None = None, similarity_weight: float = 0.0) -> tuple[float, float]:
    # 运行一个 epoch 的训练或验证
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    token_count = 0
    for batch in tqdm(loader, leave=False, desc="train" if training else "validation"):
        source = batch["source"].to(device)
        target = batch["target"].to(device)
        with torch.set_grad_enabled(training):
            # Teacher forcing: 用真实标签输入解码器
            logits = model(source, target[:, :-1])
            labels = target[:, 1:]
            ce_loss = loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            # 可选：添加相似性约束损失
            if similarity_weight > 0:
                sim_loss = compute_token_overlap_loss(source, logits, model.pad_id)
                loss = ce_loss + similarity_weight * sim_loss
            else:
                loss = ce_loss
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
        # 计算准确率（排除 padding）
        mask = labels.ne(model.pad_id)
        correct += logits.argmax(dim=-1).eq(labels).masked_select(mask).sum().item()
        token_count += mask.sum().item()
        loss_sum += ce_loss.item() * mask.sum().item()
    return loss_sum / max(1, token_count), correct / max(1, token_count)


def main() -> None:
    # 解析配置文件
    parser = argparse.ArgumentParser(description="Train the compact conditional GRU Seq2Seq model.")
    parser.add_argument("--config", default="configs/laptop_gru.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    # 设置随机种子和设备
    set_seed(int(config["seed"]))
    device = resolve_device(str(config["device"]))

    # 创建运行目录
    run_dir = Path(config["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    # 加载数据并检查必要列
    frame = pd.read_csv(config["data_path"])
    required = {"source_smiles", "target_smiles", "source_selfies", "target_selfies", "source_qed", "target_qed"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Pair CSV is missing columns: {sorted(missing)}")

    # 按源分子划分数据集（防止数据泄漏）
    splits = split_by_source(frame, int(config["seed"]))
    if min(map(len, splits.values())) == 0:
        raise ValueError("At least one split is empty. Create more source molecules before training.")

    # 构建词表并保存
    vocab = build_vocab(splits["train"])
    vocab.save(run_dir / "vocab.json")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")
    (run_dir / "split_sizes.json").write_text(json.dumps({key: len(value) for key, value in splits.items()}, indent=2), encoding="utf-8")

    # 创建数据加载器
    loaders = {
        name: DataLoader(
            PairDataset(split, vocab), batch_size=int(config["batch_size"]), shuffle=name == "train",
            num_workers=int(config["num_workers"]), pin_memory=device.type == "cuda",
            collate_fn=lambda examples: collate_pairs(examples, vocab.pad_id),
        )
        for name, split in splits.items()
    }

    # 创建模型（GRU 或 Transformer）
    model_type = config.get("model_type", "gru")
    if model_type == "transformer":
        model = TransformerSeq2Seq(
            vocab_size=len(vocab.itos), pad_id=vocab.pad_id, embedding_dim=int(config["embedding_dim"]),
            hidden_size=int(config["hidden_size"]), num_layers=int(config["num_layers"]), dropout=float(config["dropout"]),
            num_heads=int(config["num_heads"]), ffn_dim=int(config["ffn_dim"]),
        ).to(device)
    else:
        model = GRUSeq2Seq(
            vocab_size=len(vocab.itos), pad_id=vocab.pad_id, embedding_dim=int(config["embedding_dim"]),
            hidden_size=int(config["hidden_size"]), num_layers=int(config["num_layers"]), dropout=float(config["dropout"]),
        ).to(device)

    # 创建优化器和损失函数
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, reduction="mean")
    similarity_weight = float(config.get("similarity_weight", 0.0))

    # 训练循环（带早停）
    history = []
    best_loss, stale_epochs = float("inf"), 0
    for epoch in range(1, int(config["epochs"]) + 1):
        train_loss, train_accuracy = run_epoch(model, loaders["train"], optimizer, loss_fn, device, float(config["grad_clip"]), similarity_weight)
        val_loss, val_accuracy = run_epoch(model, loaders["val"], None, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "train_accuracy": train_accuracy, "val_accuracy": val_accuracy})
        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f}, acc {train_accuracy:.3f} | val loss {val_loss:.4f}, acc {val_accuracy:.3f}")

        # 早停检查：验证损失下降则保存模型
        if val_loss < best_loss - 1e-4:
            best_loss, stale_epochs = val_loss, 0
            torch.save({"model_state": model.state_dict(), "config": config, "vocab_size": len(vocab.itos)}, run_dir / "best.pt")
        else:
            stale_epochs += 1
            if stale_epochs >= int(config["early_stopping_patience"]):
                print("Early stopping: validation loss did not improve.")
                break

    # 保存训练历史和绘制训练曲线
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(run_dir / "history.csv", index=False)
    plot_training(history_frame, run_dir / "training_curves.png")
    print(f"Best validation loss: {best_loss:.4f}; checkpoint: {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
