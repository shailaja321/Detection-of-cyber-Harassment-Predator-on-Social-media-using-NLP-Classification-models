#!/usr/bin/env python3
"""
Preprocess messages CSV and produce feature-ready dataset.

Saves:
- outputs/features.parquet  : cleaned text, timestamp, metadata and label
"""
import argparse
from pathlib import Path
import pandas as pd
from utils import clean_text   # FIXED IMPORT

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infile", required=True, help="CSV with msg_id,user_id,timestamp,text,is_suspicious")
    parser.add_argument("--outdir", default="outputs", help="Where to save processed features")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.infile, parse_dates=["timestamp"])

    df["text_clean"] = df["text"].fillna("").map(clean_text)
    df["hour"] = df["timestamp"].dt.hour
    df["is_night"] = df["hour"].isin([0,1,2,3,4,23]).astype(int)

    agg = df.groupby("user_id").agg(
        user_msg_count=("msg_id","count"),
        user_suspicious_rate=("is_suspicious","mean")
    ).reset_index()

    df = df.merge(agg, on="user_id", how="left")
    df.to_parquet(outdir / "features.parquet", index=False)
    print(f"Saved features to {outdir/'features.parquet'} (rows={len(df)})")

if __name__ == "__main__":
    main()
