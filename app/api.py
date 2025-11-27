#!/usr/bin/env python3
"""
FastAPI service exposing simple scoring endpoints.

POST /score  -> accepts {"msg_id","user_id","timestamp","text"} returns probability and flag
GET  /health -> model loaded status
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import joblib
from pathlib import Path
from utils import clean_text

MODEL_PATH = Path("outputs/prediction_pipeline.joblib")
PIPE = None

app = FastAPI(title="Harassment Detection API")

class Msg(BaseModel):
    msg_id: Optional[str]
    user_id: Optional[str]
    timestamp: Optional[str]
    text: str

# ---------------------- NEW FIX ADDED ----------------------
@app.get("/")
def home():
    return {"message": "Harassment Detection API is running"}
# -----------------------------------------------------------

@app.on_event("startup")
def load_model():
    global PIPE
    if MODEL_PATH.exists():
        PIPE = joblib.load(MODEL_PATH)
        print("Loaded model:", MODEL_PATH)
    else:
        print("Model not found; run training first.")

@app.get("/health")
def health():
    return {"model_loaded": PIPE is not None}

@app.post("/score")
def score(payload: Msg):
    if PIPE is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    t = clean_text(payload.text)
    prob = float(PIPE.predict_proba([t])[:,1][0])
    flag = int(prob >= 0.5)

    contributors = []
    try:
        vect = PIPE.named_steps["tfidf"]
        clf = PIPE.named_steps["clf"]
        x = vect.transform([t])
        coefs = clf.coef_.ravel()
        contrib = x.toarray()[0] * coefs
        idx = contrib.argsort()[-8:][::-1]

        try:
            feats = vect.get_feature_names_out()
        except Exception:
            feats = vect.get_feature_names()

        contributors = [
            {"feature": feats[i], "score": float(contrib[i])}
            for i in idx if x.toarray()[0][i] > 0
        ]
    except Exception:
        contributors = []

    return {
        "msg_id": payload.msg_id,
        "user_id": payload.user_id,
        "probability": prob,
        "flagged": bool(flag),
        "contributors": contributors
    }
