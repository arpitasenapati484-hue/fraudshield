from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import create_model

BASE_DIR = Path(__file__).resolve().parent.parent
model = joblib.load(BASE_DIR / "models" / "baseline_best.joblib")
scaler = joblib.load(BASE_DIR / "models" / "scaler.joblib")

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
THRESHOLD = 0.5

# Input format: V1..V28 and Amount, all numbers
Transaction = create_model("Transaction", **{f: (float, 0.0) for f in FEATURES})

app = FastAPI(title="FraudShield API")


@app.get("/")
def home():
    return {"message": "FraudShield API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(tx: Transaction):
    row = pd.DataFrame([tx.model_dump()])[FEATURES]
    row[["Amount"]] = scaler.transform(row[["Amount"]])  # same scaling as training
    proba = float(model.predict_proba(row)[0, 1])
    return {
        "fraud_probability": round(proba, 4),
        "is_fraud": proba >= THRESHOLD,
        "threshold": THRESHOLD,
    }