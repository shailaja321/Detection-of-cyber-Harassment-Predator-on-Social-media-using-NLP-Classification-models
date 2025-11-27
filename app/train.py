#!/usr/bin/env python3
"""
Train TF-IDF + Logistic Regression model.
"""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score

from utils import top_ngrams_from_tfidf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--outdir", default="outputs")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--use-class-weight", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.features)
    df = df[df["text_clean"].str.strip() != ""]

    X = df["text_clean"].values
    y = df["is_suspicious"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=42,
        stratify=y if len(np.unique(y)) > 1 else None
    )

    vect = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2)
    clf = LogisticRegression(
        solver="liblinear",
        class_weight="balanced" if args.use_class_weight else None,
        max_iter=1000
    )

    pipe = Pipeline([
        ("tfidf", vect),
        ("clf", clf)
    ])

    print("Training model…")
    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    print(classification_report(y_test, y_pred, zero_division=0))

    auc = roc_auc_score(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)

    print(f"ROC AUC: {auc:.4f} | AP: {ap:.4f}")

    joblib.dump(pipe, outdir / "prediction_pipeline.joblib")

    top_feats = top_ngrams_from_tfidf(pipe.named_steps["tfidf"],
                                      pipe.named_steps["clf"].coef_, 100)

    with open(outdir / "top_features.json", "w") as f:
        json.dump({"top_features": top_feats, "roc_auc": auc, "average_precision": ap}, f, indent=2)

    print("Training complete ✔")


if __name__ == "__main__":
    main()
