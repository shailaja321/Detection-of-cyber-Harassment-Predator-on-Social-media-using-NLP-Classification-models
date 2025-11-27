#!/usr/bin/env python3
"""
Load saved pipeline and predict on a single text or CSV.
"""

import argparse
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from utils import top_ngrams_from_tfidf, clean_text


def highlight_contributors(pipeline, text, top_k=8):
    vect = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    x = vect.transform([text])
    x_arr = x.toarray()[0]

    coefs = clf.coef_.ravel()
    contrib = x_arr * coefs
    idx = np.argsort(contrib)[-top_k:][::-1]

    try:
        features = vect.get_feature_names_out()
    except Exception:
        features = vect.get_feature_names()

    return [(features[i], float(contrib[i])) for i in idx if x_arr[i] > 0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="outputs/prediction_pipeline.joblib")
    parser.add_argument("--text", help="Single message text to classify")
    parser.add_argument("--infile", help="CSV file with column 'text'")
    parser.add_argument("--outfile", help="If infile provided, write predictions to this CSV")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    pipe = joblib.load(args.model)

    # -------- SINGLE TEXT MODE ---------
    if args.text:
        t = clean_text(args.text)
        prob = float(pipe.predict_proba([t])[:, 1][0])
        flag = int(prob >= args.threshold)

        print(f"Text: {args.text}")
        print(f"Probability suspicious: {prob:.4f}  Flagged: {flag}")
        print("Top contributing n-grams:")
        for feat, score in highlight_contributors(pipe, t, top_k=10):
            print(f"  {feat}\t{score:.4f}")
        return

    # -------- BATCH CSV MODE ---------
    if args.infile:
        df = pd.read_csv(args.infile)

        if "text" not in df.columns:
            raise SystemExit("Input CSV must contain 'text' column")

        df["text_clean"] = df["text"].fillna("").map(clean_text)
        probs = pipe.predict_proba(df["text_clean"].tolist())[:, 1]

        df["prob_suspicious"] = probs
        df["flagged"] = (probs >= args.threshold).astype(int)

        out = Path(args.outfile) if args.outfile else Path("outputs/predictions_batch.csv")
        out.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(out, index=False)
        print(f"Wrote predictions to {out}")
        return

    print("Provide --text or --infile")


if __name__ == "__main__":
    main()
