"""AI ChurnGuard — full-stack churn scoring API.

Serves a scikit-learn churn model behind FastAPI, exposes model metrics and
returns a churn probability, risk band and a concrete retention action. The
browser dashboard lives in ``static/`` and talks only to these JSON endpoints.

Run locally:
    python -m uvicorn app:app --reload
Train / refresh the served artifact:
    python src/churn_model.py
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
OUT = ROOT / "output"
MODEL_PATH = OUT / "model.joblib"
METRICS_PATH = OUT / "metrics.json"
IMPORTANCE_PATH = OUT / "feature_importance.csv"

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

app = FastAPI(
    title="AI ChurnGuard API",
    version="1.0.0",
    description=(
        "Full-stack churn prediction app: scikit-learn pipeline + FastAPI backend "
        "+ vanilla JavaScript dashboard. Every score is returned with the decision "
        "threshold, risk band and a retention recommendation."
    ),
)


@lru_cache(maxsize=1)
def load_artifact() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MODEL_PATH.name}. Run `python src/churn_model.py` first."
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {METRICS_PATH.name}. Run `python src/churn_model.py` first."
        )
    return json.loads(METRICS_PATH.read_text())


@lru_cache(maxsize=1)
def top_drivers() -> list[dict]:
    if not IMPORTANCE_PATH.exists():
        return []
    df = pd.read_csv(IMPORTANCE_PATH).head(5)
    return [
        {"feature": str(row.feature), "importance": round(float(row.importance), 4)}
        for row in df.itertuples(index=False)
    ]


class Customer(BaseModel):
    """One telecom customer, validated before it reaches the model."""

    model_config = ConfigDict(extra="forbid")

    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: Literal[0, 1] = 0
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    tenure: int = Field(12, ge=0, le=120)
    PhoneService: Literal["Yes", "No"] = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "DSL"
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    OnlineBackup: Literal["Yes", "No", "No internet service"] = "No"
    DeviceProtection: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Literal["Yes", "No", "No internet service"] = "No"
    StreamingTV: Literal["Yes", "No", "No internet service"] = "No"
    StreamingMovies: Literal["Yes", "No", "No internet service"] = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: Literal["Yes", "No"] = "Yes"
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = "Electronic check"
    MonthlyCharges: float = Field(70.0, ge=0, le=1000)
    TotalCharges: float = Field(840.0, ge=0, le=100000)


class Prediction(BaseModel):
    churn_probability: float
    threshold: float
    prediction: Literal["high_risk", "low_risk"]
    risk_band: Literal["High", "Elevated", "Low"]
    priority: Literal["P1", "P2", "P3"]
    model: str
    holdout_roc_auc: float
    retention_action: str
    annual_value_at_risk: float
    top_global_drivers: list[dict]


def retention_action(customer: Customer, band: str) -> str:
    """Turn the model score into a plain-language next step."""
    if band == "Low":
        return (
            "Low predicted risk: keep standard engagement and do not spend a "
            "proactive discount on this customer."
        )
    if band == "Elevated":
        return (
            "Elevated risk: monitor at the next billing cycle and test a low-cost "
            "check-in or a contract-upgrade offer."
        )
    if customer.Contract == "Month-to-month":
        return (
            "Prioritize a retention offer: propose a 12-month contract with a "
            "targeted incentive — month-to-month customers churn at 42.6% vs 2.8% "
            "on two-year contracts."
        )
    if customer.tenure < 12:
        return (
            "Early-tenure high risk: schedule a proactive onboarding check-in and "
            "offer help with the services they use."
        )
    return (
        "High risk: route to the retention team with a personalised offer before "
        "the next renewal."
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/api/health")
def health() -> dict:
    try:
        load_artifact()
        return {"status": "ok", "model_loaded": True}
    except FileNotFoundError as exc:
        return {"status": "degraded", "model_loaded": False, "detail": str(exc)}


@app.get("/api/model")
def model_card() -> dict:
    metrics = load_metrics()
    artifact = load_artifact()
    return {
        "model": artifact["model_name"],
        "threshold": artifact["threshold"],
        "holdout": metrics["holdout"],
        "cv_roc_auc": metrics["cv_roc_auc"],
        "churn_by_contract": metrics["churn_by_contract"],
        "business_impact": metrics["business_impact"],
        "top_drivers": top_drivers(),
        "risk_bands": {
            "High": f"score >= {artifact['threshold']}",
            "Elevated": "0.30 <= score < threshold",
            "Low": "score < 0.30",
        },
    }


@app.post("/api/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    try:
        artifact = load_artifact()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    row = customer.model_dump()
    row["num_services"] = sum(row[col] == "Yes" for col in SERVICE_COLS)
    frame = pd.DataFrame([row])[artifact["feature_columns"]]
    probability = float(artifact["pipeline"].predict_proba(frame)[0, 1])
    threshold = float(artifact["threshold"])
    probability = round(probability, 4)

    if probability >= threshold:
        band, priority, label = "High", "P1", "high_risk"
    elif probability >= 0.30:
        band, priority, label = "Elevated", "P2", "low_risk"
    else:
        band, priority, label = "Low", "P3", "low_risk"

    return Prediction(
        churn_probability=probability,
        threshold=threshold,
        prediction=label,
        risk_band=band,
        priority=priority,
        model=artifact["model_name"],
        holdout_roc_auc=float(artifact["roc_auc_holdout"]),
        retention_action=retention_action(customer, band),
        annual_value_at_risk=round(customer.MonthlyCharges * 12, 2),
        top_global_drivers=top_drivers(),
    )
