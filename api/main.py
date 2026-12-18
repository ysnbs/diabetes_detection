"""Diabetes prediction API with Prometheus metrics and prediction logging."""

import csv
import os
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from api.schemas import Feedback, FeedbackAck, Health, Patient, Prediction
from src.preprocess import RAW_FEATURES, load_json, prepare_input

PREDICTIONS = Counter("diabetes_predictions_total", "Predictions by class", ["prediction"])
PROBABILITY = Histogram(
    "diabetes_prediction_probability",
    "Predicted probability",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
FEEDBACK = Counter("diabetes_feedback_total", "Ground-truth labels received", ["true_label"])

artifacts: dict = {}
log_lock = threading.Lock()  # endpoints run in a threadpool: serialize CSV appends
MAX_TRACKED_IDS = 100_000
issued_ids: OrderedDict[str, None] = OrderedDict()  # bounded set of request ids we issued


def remember(request_id: str) -> None:
    issued_ids[request_id] = None
    if len(issued_ids) > MAX_TRACKED_IDS:
        issued_ids.popitem(last=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and preprocessing artifacts once at startup."""
    model_dir = Path(os.getenv("MODEL_DIR", "models"))
    artifacts["log_dir"] = Path(os.getenv("LOG_DIR", "logs"))
    artifacts["model"] = joblib.load(model_dir / "model.joblib")
    artifacts["imputer"] = load_json(model_dir / "imputer.json")
    artifacts["features"] = load_json(model_dir / "selected_features.json")
    log_file = artifacts["log_dir"] / "predictions.csv"
    if log_file.exists():  # keep accepting feedback for predictions made before a restart
        for request_id in pd.read_csv(log_file, usecols=["request_id"])["request_id"].tail(MAX_TRACKED_IDS):
            remember(request_id)
    yield
    artifacts.clear()


app = FastAPI(title="Diabetes Detection API", version="1.0", lifespan=lifespan)
Instrumentator().instrument(app).expose(app)


def append_row(path: Path, row: dict) -> None:
    with log_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if new_file:
                writer.writeheader()
            writer.writerow(row)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


@app.get("/health")
def health() -> Health:
    return Health(status="ok", features=artifacts["features"])


@app.post("/predict")
def predict(patient: Patient) -> Prediction:
    raw = pd.DataFrame([patient.model_dump()])
    X = prepare_input(raw, artifacts["imputer"], artifacts["features"])
    proba = float(artifacts["model"].predict_proba(X)[0, 1])
    pred = int(proba >= 0.5)

    PREDICTIONS.labels(prediction=str(pred)).inc()
    PROBABILITY.observe(proba)

    request_id = str(uuid.uuid4())
    append_row(
        artifacts["log_dir"] / "predictions.csv",
        {
            "request_id": request_id,
            "timestamp": now(),
            **{f: raw.iloc[0][f] for f in RAW_FEATURES},
            "prediction": pred,
            "probability": round(proba, 4),
        },
    )
    remember(request_id)
    return Prediction(request_id=request_id, prediction=pred, probability=proba)


@app.post("/feedback")
def feedback(item: Feedback) -> FeedbackAck:
    """Receive the real diagnosis later: enables label drift and live accuracy."""
    if str(item.request_id) not in issued_ids:
        raise HTTPException(status_code=404, detail="Unknown request_id")
    FEEDBACK.labels(true_label=str(item.true_label)).inc()
    append_row(
        artifacts["log_dir"] / "feedback.csv",
        {"request_id": str(item.request_id), "timestamp": now(), "true_label": item.true_label},
    )
    return FeedbackAck(status="stored")
