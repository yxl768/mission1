from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_training(history: pd.DataFrame, output: str | Path) -> None:
    # 绘制训练曲线：左图损失，右图准确率
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(history.epoch, history.train_loss, label="train")
    axes[0].plot(history.epoch, history.val_loss, label="validation")
    axes[0].set(xlabel="epoch", ylabel="cross-entropy", title="Token loss")
    axes[0].legend()
    axes[1].plot(history.epoch, history.train_accuracy, label="train")
    axes[1].plot(history.epoch, history.val_accuracy, label="validation")
    axes[1].set(xlabel="epoch", ylabel="token accuracy", title="Teacher-forced accuracy", ylim=(0, 1))
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def plot_evaluation(predictions: pd.DataFrame, output: str | Path) -> None:
    # 绘制评估结果：左图 QED 增益分布，右图相似度 vs QED 增益
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    valid = predictions[predictions.valid]
    axes[0].hist(valid.qed_delta, bins=30, color="#247ba0")
    axes[0].axvline(0, color="black", linewidth=1)
    axes[0].set(xlabel="output QED - input QED", ylabel="molecules", title="QED improvement")
    axes[1].scatter(valid.similarity, valid.qed_delta, s=10, alpha=0.5, color="#70c1b3")
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].axvline(0.4, color="black", linewidth=1, linestyle="--")
    axes[1].set(xlabel="Morgan Tanimoto", ylabel="QED delta", title="Similarity versus gain")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)

