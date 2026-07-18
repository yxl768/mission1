from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, QED


def canonical_smiles(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None


def molecular_qed(smiles: str) -> float | None:
    molecule = Chem.MolFromSmiles(smiles)
    return float(QED.qed(molecule)) if molecule is not None else None


def fingerprint(smiles: str, radius: int = 2, bits: int = 2048):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(molecule, radius, nBits=bits)


def tanimoto(smiles_a: str, smiles_b: str) -> float | None:
    fp_a, fp_b = fingerprint(smiles_a), fingerprint(smiles_b)
    if fp_a is None or fp_b is None:
        return None
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))

