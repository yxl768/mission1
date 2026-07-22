from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import selfies as sf
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, QED
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")


def find_smiles_column(frame: pd.DataFrame) -> str:
    # 自动检测 SMILES 列
    for candidate in ("smiles", "SMILES", "mol", "molecule"):
        if candidate in frame.columns:
            return candidate
    text_columns = [name for name in frame.columns if frame[name].dtype == object]
    if not text_columns:
        raise ValueError("No text column found. Provide a CSV with a SMILES column.")
    return text_columns[0]


def clean_molecules(smiles_values: pd.Series) -> pd.DataFrame:
    # 清洗分子数据：验证、规范化、转换为 SELFIES、计算性质
    rows = []
    for raw in tqdm(smiles_values.dropna().astype(str), desc="Validating molecules"):
        molecule = Chem.MolFromSmiles(raw)
        if molecule is None:
            continue
        smiles = Chem.MolToSmiles(molecule, canonical=True)
        try:
            selfies = sf.encoder(smiles)
        except sf.EncoderError:
            continue
        # 提取 Murcko 骨架用于分组
        scaffold_mol = MurckoScaffold.GetScaffoldForMol(molecule)
        scaffold = Chem.MolToSmiles(scaffold_mol, canonical=True) if scaffold_mol.GetNumAtoms() else "<ACYCLIC>"
        rows.append({
            "smiles": smiles,
            "selfies": selfies,
            "qed": float(QED.qed(molecule)),
            "scaffold": scaffold,
            "fp": AllChem.GetMorganFingerprintAsBitVect(molecule, radius=2, nBits=2048),
        })
    result = pd.DataFrame(rows).drop_duplicates("smiles").reset_index(drop=True)
    if result.empty:
        raise ValueError("No valid, SELFIES-encodable SMILES were found.")
    return result


def select_pair(source: pd.Series, pool: pd.DataFrame, min_delta: float, min_similarity: float) -> dict | None:
    # 为源分子选择最优配对：优先高相似度和高 QED 增益
    candidates = pool[pool.qed >= source.qed + min_delta]
    if candidates.empty:
        return None
    similarities = np.asarray(DataStructs.BulkTanimotoSimilarity(source.fp, candidates.fp.tolist()))
    deltas = candidates.qed.to_numpy(dtype=float) - float(source.qed)
    eligible = similarities >= min_similarity
    if not eligible.any():
        return None
    # 混合评分：75% 相似度 + 25% QED 增益
    scores = 0.75 * similarities + 0.25 * np.minimum(deltas / 0.25, 1.0)
    scores[~eligible] = -np.inf
    best_position = int(scores.argmax())
    return {
        "target": candidates.iloc[best_position],
        "similarity": float(similarities[best_position]),
        "score": float(scores[best_position]),
    }


def build_pairs(molecules: pd.DataFrame, max_pairs: int, min_delta: float, min_similarity: float, seed: int) -> pd.DataFrame:
    # 构建分子优化对：先在同骨架内配对，失败则全局采样
    rng = random.Random(seed)
    grouped = {key: group for key, group in molecules.groupby("scaffold")}
    source_indices = list(molecules.index)
    rng.shuffle(source_indices)
    pairs = []
    for source_index in tqdm(source_indices, desc="Finding similar QED improvements"):
        source = molecules.loc[source_index]
        # 优先在相同骨架内寻找配对
        local_pool = grouped[source.scaffold]
        choice = select_pair(source, local_pool, min_delta, min_similarity)
        if choice is None:
            # 局部失败则全局采样（最多 1024 个候选，控制计算量）
            global_pool = molecules.sample(n=min(1024, len(molecules)), random_state=rng.randrange(2**32))
            choice = select_pair(source, global_pool, min_delta, min_similarity)
        if choice is None:
            continue
        target = choice["target"]
        pairs.append({
            "source_smiles": source.smiles,
            "target_smiles": target.smiles,
            "source_selfies": source.selfies,
            "target_selfies": target.selfies,
            "source_qed": source.qed,
            "target_qed": target.qed,
            "pair_similarity": choice["similarity"],
        })
        if len(pairs) >= max_pairs:
            break
    return pd.DataFrame(pairs)


def main() -> None:
    # 解析参数并构建分子优化对
    parser = argparse.ArgumentParser(description="Build similar, higher-QED SELFIES translation pairs from ZINC SMILES.")
    parser.add_argument("--input", required=True, help="CSV containing a SMILES column")
    parser.add_argument("--output", default="data/processed/pairs.csv")
    parser.add_argument("--max-pairs", type=int, default=30000)
    parser.add_argument("--max-molecules", type=int, default=0, help="Randomly sample this many raw ZINC rows before chemistry validation (0 uses all)")
    parser.add_argument("--min-delta", type=float, default=0.05)
    parser.add_argument("--min-similarity", type=float, default=0.40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 参数校验
    if args.max_pairs <= 0 or not 0 < args.min_similarity <= 1 or not 0 < args.min_delta < 1:
        raise ValueError("max-pairs must be positive; min-similarity and min-delta must be in (0, 1).")

    # 加载数据（可选采样）
    raw = pd.read_csv(args.input)
    if args.max_molecules:
        if args.max_molecules < 1000:
            raise ValueError("max-molecules must be at least 1000 when supplied.")
        raw = raw.sample(n=min(args.max_molecules, len(raw)), random_state=args.seed).reset_index(drop=True)

    # 清洗数据并构建配对
    column = find_smiles_column(raw)
    molecules = clean_molecules(raw[column])
    pairs = build_pairs(molecules, args.max_pairs, args.min_delta, args.min_similarity, args.seed)

    # 保存结果
    if pairs.empty:
        raise RuntimeError("No pairs met the thresholds. Try --min-similarity 0.30 or --min-delta 0.03.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(output, index=False)
    print(f"Wrote {len(pairs):,} pairs to {output}")
    print(pairs[["source_qed", "target_qed", "pair_similarity"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
