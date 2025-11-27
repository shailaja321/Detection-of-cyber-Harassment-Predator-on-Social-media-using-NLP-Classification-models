#!/usr/bin/env python3
"""
Preprocessing script: clean text and create TF-IDF-ready features.
"""

import argparse
from pathlib import Path
import pandas as pd
from utils import clean_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infile", required=True)
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()

    infile = Path(args.infile)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not infile.exists():
        raise FileNotFoundError(f"Input file not found: {infile}")

    print(f"Loading: {infile}")
    df = pd.read_csv(infile)

    if "text" not in df.columns or "is_suspicious" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'is_suspicious' columns")

    print("Cleaning text...")
    df["text_clean"] = df["text"].astype(str).apply(clean_text)

    outfile = outdir / "features.parquet"
    df.to_parquet(outfile, index=False)

    print(f"Saved processed features → {outfile}")


if __name__ == "__main__":
    main()
