from __future__ import annotations

import argparse
import sys
from pathlib import Path

import selfies as sf
import torch
from rdkit import RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from molopt.chem import canonical_smiles, molecular_qed, tanimoto
from molopt.inference import decode_selfies, load_model

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate one molecule toward a requested higher QED bucket.")
    parser.add_argument("--checkpoint", required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--smiles")
    inputs.add_argument("--selfies")
    parser.add_argument("--target-qed", type=float, default=0.80)
    parser.add_argument("--beam-size", type=int, default=5)
    args = parser.parse_args()
    if not 0 < args.target_qed <= 1:
        raise ValueError("target-qed must be in (0, 1].")
    source_smiles = canonical_smiles(args.smiles) if args.smiles else canonical_smiles(sf.decoder(args.selfies))
    if source_smiles is None:
        raise ValueError("The input is not a valid SMILES/SELFIES molecule.")
    source_selfies = sf.encoder(source_smiles)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, config = load_model(args.checkpoint, device)
    output_selfies = decode_selfies(model, vocab, source_selfies, args.target_qed, device, args.beam_size, int(config["max_decode_len"]))
    try:
        output_smiles = canonical_smiles(sf.decoder(output_selfies))
    except (sf.DecoderError, ValueError):
        output_smiles = None
    result = {
        "input_smiles": source_smiles,
        "input_selfies": source_selfies,
        "input_qed": molecular_qed(source_smiles),
        "requested_qed": args.target_qed,
        "output_selfies": output_selfies,
        "output_smiles": output_smiles,
        "output_qed": molecular_qed(output_smiles) if output_smiles else None,
        "tanimoto": tanimoto(source_smiles, output_smiles) if output_smiles else None,
    }
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
