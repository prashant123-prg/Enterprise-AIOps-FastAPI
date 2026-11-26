from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.config import MODEL_DIR, REPORT_DIR
from app.data_utils import clean_dataset, load_clean_data


class TelemetryInput(BaseModel):
    """Accept telemetry fields; extra dataset columns are allowed."""
    model_config = {"extra": "allow"}
    timestamp: str | None = None


class PredictionResponse(BaseModel):
    task: str
    prediction: Any
    probabilities: dict[str, float] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="Enterprise AIOps API",
    description="Enterprise AIOps dashboard and API for telemetry monitoring, anomaly detection and incident prediction.",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    """Serve the visual dashboard as the home page."""
    dashboard_file = Path(__file__).with_name("dashboard.html")
    if not dashboard_file.exists():
        raise HTTPException(status_code=500, detail="dashboard.html is missing from the app folder.")
    return HTMLResponse(dashboard_file.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/data/clean")
def clean_data_endpoint():
    try:
        data, report = clean_dataset()
        return {"message": "Dataset cleaned successfully", "rows": len(data), "report": report}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Place aiops_enterprise_dataset.csv inside the data folder.")


@app.get("/data/summary")
def data_summary():
    try:
        df = load_clean_data()
        incident_counts = df["incident_type"].fillna("unknown").astype(str).value_counts().to_dict()
        severity_counts = df["incident_severity"].fillna("unknown").astype(str).value_counts().to_dict()
        return {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "missing_cells": int(df.isna().sum().sum()),
            "servers": int(df["server_id"].nunique()),
            "time_start_utc": str(df["timestamp"].min()),
            "time_end_utc": str(df["timestamp"].max()),
            "incident_type_counts": incident_counts,
            "severity_counts": severity_counts,
            "avg_cpu": round(float(df["cpu_usage_pct"].mean()), 2) if "cpu_usage_pct" in df else None,
            "avg_memory": round(float(df["memory_usage_pct"].mean()), 2) if "memory_usage_pct" in df else None,
            "avg_network": round(float(df["network_throughput_mbps"].mean()), 2) if "network_throughput_mbps" in df else None,
            "anomalies": int((df["is_anomaly"].astype(str).str.lower().isin(["1", "true", "yes"])).sum()) if "is_anomaly" in df else 0,
        }
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset file not found in data folder. Add the CSV and run Clean Data.")


@app.get("/models/metrics")
def model_metrics():
    path = REPORT_DIR / "model_metrics.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Train models first using the Train Models button.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/models/train")
def train_models_endpoint():
    from app.train import train_all_models
    try:
        metrics = train_all_models()
        return {"message": "Model training completed", "metrics": metrics}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict/{task}")
def predict(task: str, payload: dict[str, Any]):
    allowed = {"is_anomaly", "incident_type", "incident_severity", "incident_next_30m"}
    if task not in allowed:
        raise HTTPException(status_code=400, detail=f"Task must be one of: {sorted(allowed)}")

    path = MODEL_DIR / f"{task}.joblib"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Model not found. Run model training first.")

    saved = joblib.load(path)
    row = pd.DataFrame([payload])
    if "timestamp" in row.columns:
        row["timestamp"] = pd.to_datetime(row["timestamp"], errors="coerce", utc=True)
        row["hour_utc"] = row["timestamp"].dt.hour
        row["day_of_week_utc"] = row["timestamp"].dt.dayofweek
    else:
        row["hour_utc"] = 0
        row["day_of_week_utc"] = 0

    for feature in saved["features"]:
        if feature not in row.columns:
            row[feature] = None
    row = row[saved["features"]]
    model = saved["pipeline"]
    prediction = model.predict(row)[0]
    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = {
            str(label): float(prob)
            for label, prob in zip(model.classes_, model.predict_proba(row)[0])
        }
    if hasattr(prediction, "item"):
        prediction = prediction.item()
    return {"task": task, "prediction": prediction, "probabilities": probabilities}


@app.post("/forecast/{resource}")
def forecast(resource: str, payload: dict[str, Any]):
    if resource not in {"cpu_usage_pct", "memory_usage_pct"}:
        raise HTTPException(status_code=400, detail="Resource must be cpu_usage_pct or memory_usage_pct")

    path = MODEL_DIR / f"forecast_{resource}.joblib"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Forecast model not found. Train models first.")

    saved = joblib.load(path)
    row = pd.DataFrame([payload])
    if "timestamp" in row.columns:
        row["timestamp"] = pd.to_datetime(row["timestamp"], errors="coerce", utc=True)
        row["hour_utc"] = row["timestamp"].dt.hour
        row["day_of_week_utc"] = row["timestamp"].dt.dayofweek
    else:
        row["hour_utc"] = 0
        row["day_of_week_utc"] = 0
    for feature in saved["features"]:
        if feature not in row.columns:
            row[feature] = None
    prediction = float(saved["pipeline"].predict(row[saved["features"]])[0])
    return {
        "resource": resource,
        "forecast_horizon": "30 minutes",
        "predicted_value_pct": prediction,
    }
