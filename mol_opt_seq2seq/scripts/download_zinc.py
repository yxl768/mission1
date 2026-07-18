from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


DEFAULT_URL = "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a public ZINC-250K mirror.")
    parser.add_argument("--output", default="data/raw/250k_rndm_zinc_drugs_clean_3.csv")
    parser.add_argument("--url", default=DEFAULT_URL, help="A CSV URL containing a SMILES column")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        print(f"Downloading {args.url}")
        urllib.request.urlretrieve(args.url, output)
        print(f"Downloaded to {output}")
    except Exception as error:
        raise SystemExit(f"Download failed: {error}. Download a ZINC-250K CSV manually and place it in data/raw/.")


if __name__ == "__main__":
    main()
