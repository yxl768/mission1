from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import selfies as sf
import torch
from rdkit import RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from molopt.chem import canonical_smiles, molecular_qed, tanimoto
from molopt.data import split_by_source
from molopt.inference import decode_selfies, load_model
from molopt.reporting import plot_evaluation

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    # 解析参数，加载模型和配置
    parser = argparse.ArgumentParser(description="Evaluate structural similarity and QED gains on a held-out source split.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for quick CPU evaluation")
    parser.add_argument("--similarity-bonus", type=float, default=0.05, help="Bonus for tokens present in source during beam search")
    args = parser.parse_args()
    checkpoint_path = Path(args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, config = load_model(checkpoint_path, device)

    # 加载数据并划分（使用相同种子确保划分一致）
    frame = pd.read_csv(config["data_path"])
    split = split_by_source(frame, int(config["seed"]))[args.split]
    if args.limit:
        split = split.head(args.limit)

    # 遍历测试样本，生成分子并计算指标
    rows = []
    for row in split.itertuples(index=False):
        # 使用 Beam Search 生成分子
        generated_selfies = decode_selfies(model, vocab, row.source_selfies, row.target_qed, device, args.beam_size, int(config["max_decode_len"]), args.similarity_bonus)
        # 将 SELFIES 转换为规范化 SMILES
        try:
            generated_smiles = canonical_smiles(sf.decoder(generated_selfies))
        except (sf.DecoderError, ValueError):
            generated_smiles = None
        # 计算有效性、QED 和相似度
        valid = generated_smiles is not None
        output_qed = molecular_qed(generated_smiles) if valid else None
        similarity = tanimoto(row.source_smiles, generated_smiles) if valid else None
        rows.append({
            "source_smiles": row.source_smiles, "source_selfies": row.source_selfies,
            "target_smiles": row.target_smiles, "target_qed": row.target_qed,
            "generated_selfies": generated_selfies, "generated_smiles": generated_smiles,
            "input_qed": row.source_qed, "output_qed": output_qed, "similarity": similarity,
            "qed_delta": output_qed - row.source_qed if valid else None, "valid": valid,
        })

    # 保存预测结果并计算评估指标
    predictions = pd.DataFrame(rows)
    output_dir = checkpoint_path.parent
    predictions.to_csv(output_dir / f"{args.split}_predictions.csv", index=False)

    # 计算联合成功样本（QED 增益 >= 0.02 且相似度 >= 0.40）
    valid = predictions[predictions.valid].copy()
    success = valid[(valid.qed_delta >= 0.02) & (valid.similarity >= 0.40)]

    # 构建评估摘要
    summary = {
        "split": args.split,
        "molecules": len(predictions),
        "validity": round(float(predictions.valid.mean()), 4),
        "mean_qed_delta_valid": round(float(valid.qed_delta.mean()), 4) if len(valid) else None,
        "qed_improvement_rate_valid": round(float((valid.qed_delta > 0).mean()), 4) if len(valid) else None,
        "mean_similarity_valid": round(float(valid.similarity.mean()), 4) if len(valid) else None,
        "joint_success_rate_all": round(len(success) / max(1, len(predictions)), 4),
    }
    (output_dir / f"{args.split}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_evaluation(predictions, output_dir / f"{args.split}_summary.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
