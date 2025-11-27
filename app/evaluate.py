#!/usr/bin/env python3
"""
Produce evaluation artifacts (confusion matrix, ROC/PR curves) and print summary.

Expects outputs/prediction_pipeline.joblib and features.parquet
"""
import argparse
from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import json
from sklearn.metrics import roc_curve, auc, precision_recall_curve, classification_report, average_precision_score
from utils import clean_text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--model", default="outputs/prediction_pipeline.joblib")
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    pipe = joblib.load(args.model)
    df = pd.read_parquet(args.features)
    if "text_clean" not in df.columns:
        df["text_clean"] = df["text"].fillna("").map(clean_text)
    df = df[df["text_clean"].str.strip() != ""].reset_index(drop=True)
    X = df["text_clean"].values
    y = df["is_suspicious"].values

    probs = pipe.predict_proba(X)[:,1]
    preds = (probs >= 0.5).astype(int)

    print("Classification report:")
    print(classification_report(y, preds, zero_division=0))

    fpr, tpr, _ = roc_curve(y, probs)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0,1],[0,1],"--", color="gray")
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend()
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(outdir / "roc_curve.png")
    plt.close()

    precision, recall, _ = precision_recall_curve(y, probs)
    ap = average_precision_score(y, probs)
    plt.figure()
    plt.plot(recall, precision, label=f"AP={ap:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve"); plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "pr_curve.png")
    plt.close()

    # save predictions for triage
    df_out = df.copy()
    df_out["prob_suspicious"] = probs
    df_out["predicted"] = preds
    df_out.to_csv(outdir / "predictions_debug.csv", index=False)
    # save metrics summary
    metrics = {"roc_auc": float(roc_auc), "average_precision": float(ap)}
    with open(outdir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("Saved evaluation artifacts to", outdir)

if __name__ == "__main__":
    main()
