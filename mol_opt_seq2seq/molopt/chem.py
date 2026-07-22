from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, QED


def canonical_smiles(smiles: str) -> str | None:
    # 规范化 SMILES，验证有效性
    molecule = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None


def molecular_qed(smiles: str) -> float | None:
    # 计算分子 QED 值（定量药物相似性估计）
    molecule = Chem.MolFromSmiles(smiles)
    return float(QED.qed(molecule)) if molecule is not None else None


def fingerprint(smiles: str, radius: int = 2, bits: int = 2048):
    # 生成 Morgan 指纹（用于相似度计算）
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(molecule, radius, nBits=bits)


def tanimoto(smiles_a: str, smiles_b: str) -> float | None:
    # 计算两个分子的 Tanimoto 相似度（基于 Morgan 指纹）
    fp_a, fp_b = fingerprint(smiles_a), fingerprint(smiles_b)
    if fp_a is None or fp_b is None:
        return None
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))

