```markdown
# Cyber Harassment & Predator Detection — NLP + ML Pipeline

Warning: This repository is a defensive tool intended to help identify and flag suspicious user behaviour targeting minors or harassing others. It is NOT a substitute for law enforcement, moderation policy, or professional investigators. Always route flagged content to human reviewers and follow legal / platform reporting procedures. Protect privacy and comply with laws (COPPA, GDPR, local regulations).

What this project does
- Provides an end-to-end demo pipeline for detecting harassment, grooming, and predator-like messaging in social media text.
- Includes a synthetic dataset generator so you can run everything locally without real user data.
- Implements preprocessing (cleaning, tokenization, n-grams), TF-IDF + Logistic Regression classifier, and an optional anomaly detector.
- Saves trained pipelines and top n-gram indicators, supports batch prediction, and exports flagged items for human triage.
- Small FastAPI service for live scoring and a triage helper to prepare reviewer exports.

Safety and operational notes
- This is a prototype. For real deployments you must:
  - Use high-quality, expert-labeled datasets.
  - Keep human-in-the-loop for all actions; do not auto-ban or report without review.
  - Apply privacy-preserving designs and secure storage (avoid storing raw PII unless necessary).
  - Work with legal/compliance teams for reporting obligations.
- Tune thresholds carefully for your operational balance between false positives and false negatives.
- Consider adversarial behavior (evasion) and monitor model drift.

Quick start (local demo)
1. Create & activate virtualenv:
   python -m venv venv
   source venv/bin/activate    # Windows: venv\Scripts\activate

2. Install dependencies:
   pip install -r requirements.txt

3. Generate synthetic dataset:
   python data/generate_synthetic_dataset.py --out data/messages_synth.csv --n 5000

4. Preprocess:
   python app/preprocess.py --infile data/messages_synth.csv --outdir outputs

5. Train model:
   python app/train.py --features outputs/features.parquet --outdir outputs --use-class-weight

6. Evaluate:
   python app/evaluate.py --features outputs/features.parquet --model outputs/prediction_pipeline.joblib --outdir outputs

7. Run API server:
   uvicorn app.api:app --reload

Files & key scripts
- requirements.txt                      — Python dependencies
- data/generate_synthetic_dataset.py    — safe synthetic message generator
- app/preprocess.py                     — cleaning & feature creation (text_clean)
- app/train.py                          — TF-IDF + LogisticRegression training pipeline
- app/evaluate.py                       — evaluation metrics, ROC/PR plots, top n-grams
- app/predict.py                        — batch or single-text predictions
- app/triage.py                         — produce reviewer CSV with context and reasons
- app/api.py                            — FastAPI service for scoring
- app/utils.py                          — helpers (text cleaning, top features)

Extensions you might want
- Add SHAP explanations and guidance for reviewers (keep explanations internal).
- Integrate metadata signals (account age, prior warnings, network features) carefully.
- Add a small web UI for triage with role-based access.
- Add secure ingestion pipeline, audit logs, and model monitoring for drift.

If you want, I can add any of the extensions above (SHAP, UI, streaming ingestion) and wire it into the repo.  
I built this scaffold to be clear, privacy-aware, and ready to adapt to your data and moderation workflows.
```