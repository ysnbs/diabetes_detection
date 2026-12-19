"""Drift monitoring service.

Every N seconds it compares the latest API requests with the reference data
(held-out test set + model predictions, written by src/evaluate.py) using Evidently
and exposes the results as Prometheus gauges for Grafana:
  * data drift      - input feature distributions (KS test per feature)
  * prediction drift - predicted class distribution vs the model's predictions on held-out data (Z-test)
  * label drift     - true labels from /feedback vs held-out labels (Z-test)
  * live accuracy / recall from the labels received

Grafana alerts call POST /alert, which triggers the GitHub Actions retraining workflow.
"""

import hmac
import os
import threading
import time
from contextlib import asynccontextmanager
from functools import cache
from pathlib import Path
from typing import Annotated

import httpx
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import DriftedColumnsCount, ValueDrift
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, generate_latest
from pydantic import BaseModel

from src.preprocess import RAW_FEATURES, apply_imputer, load_json, load_params, zeros_to_nan

PARAMS = load_params()["monitoring"]
TARGET = "Outcome"
LOG_DIR = Path(os.getenv("LOG_DIR", "logs"))
REFERENCE_PATH = os.getenv("REFERENCE_PATH", "data/processed/reference.csv")
IMPUTER_PATH = os.getenv("IMPUTER_PATH", "models/imputer.json")

DATA_DRIFT_SHARE = Gauge("data_drift_share", "Share of drifted input features")
FEATURE_DRIFT = Gauge("feature_drift_score", "KS p-value per feature (low = drift)", ["feature"])
PREDICTION_DRIFT_SCORE = Gauge("prediction_drift_score", "Z-test p-value of predicted class")
PREDICTION_DRIFT = Gauge("prediction_drift_detected", "1 if prediction drift detected")
LABEL_DRIFT_SCORE = Gauge("label_drift_score", "Z-test p-value of true labels")
LABEL_DRIFT = Gauge("label_drift_detected", "1 if label drift detected")
ACCURACY = Gauge("model_accuracy_live", "Accuracy on requests with feedback")
RECALL = Gauge("model_recall_live", "Recall on requests with feedback")
WINDOW = Gauge("monitoring_window_size", "Requests in the monitoring window")
FEEDBACK_WINDOW = Gauge("monitoring_feedback_size", "Requests in the window with a true label")
RETRAIN_TRIGGERS = Gauge("retrain_triggers_total", "Retraining workflows triggered")

state = {"last_trigger": 0.0, "triggers": 0, "snapshot": None}


@cache  # reference data never changes while the service runs
def load_reference() -> pd.DataFrame:
    return pd.read_csv(REFERENCE_PATH)


@cache
def load_imputer() -> dict:
    return load_json(IMPUTER_PATH)


def join_feedback(preds: pd.DataFrame) -> pd.DataFrame:
    """Add the true label from /feedback to each prediction (NaN when not labeled yet)."""
    fb_file = LOG_DIR / "feedback.csv"
    if not fb_file.exists():
        return preds.assign(true_label=pd.NA)
    feedback = pd.read_csv(fb_file).drop_duplicates("request_id", keep="last")
    return preds.merge(feedback[["request_id", "true_label"]], on="request_id", how="left")


def load_window(window_size: int) -> pd.DataFrame | None:
    """Latest requests, preprocessed like the training data, joined with any feedback."""
    pred_file = LOG_DIR / "predictions.csv"
    if not pred_file.exists():
        return None
    preds = pd.read_csv(pred_file).tail(window_size)
    preds[RAW_FEATURES] = apply_imputer(zeros_to_nan(preds[RAW_FEATURES]), load_imputer())
    return join_feedback(preds)


def export_labeled_data(uri: str) -> int:
    """Write every labeled prediction (raw features + Outcome, Kaggle schema) to uri (S3 or local)."""
    pred_file = LOG_DIR / "predictions.csv"
    if not pred_file.exists():
        return 0
    labeled = join_feedback(pd.read_csv(pred_file)).dropna(subset=["true_label"])
    if labeled.empty:  # never replace an earlier export with an empty file
        return 0
    labeled = labeled[RAW_FEATURES].assign(**{TARGET: labeled["true_label"].astype(int)})
    labeled.to_csv(uri, index=False)
    return len(labeled)


def run_drift(reference: pd.DataFrame, current: pd.DataFrame, p_threshold: float):
    """Run Evidently and return (results dict, snapshot)."""
    ref = reference[RAW_FEATURES].assign(prediction=reference["prediction"], label=reference[TARGET])
    cur = current[RAW_FEATURES].assign(prediction=current["prediction"], label=current["true_label"])
    labelled = cur["label"].notna().sum()

    metrics = [DriftedColumnsCount(columns=RAW_FEATURES, num_method="ks", num_threshold=p_threshold)]
    metrics += [ValueDrift(column=f, method="ks", threshold=p_threshold) for f in RAW_FEATURES]
    metrics.append(ValueDrift(column="prediction", method="z", threshold=p_threshold))
    if labelled >= 10:  # need enough labels for a meaningful test
        metrics.append(ValueDrift(column="label", method="z", threshold=p_threshold))

    definition = DataDefinition(numerical_columns=RAW_FEATURES, categorical_columns=["prediction", "label"])
    snapshot = Report(metrics).run(
        Dataset.from_pandas(cur, data_definition=definition),
        Dataset.from_pandas(ref, data_definition=definition),
    )

    results = {"features": {}, "prediction_p": None, "label_p": None}
    for m in snapshot.dict()["metrics"]:
        cfg = m["config"]
        if cfg["type"].endswith("DriftedColumnsCount"):
            results["drift_share"] = m["value"]["share"]
        elif cfg["column"] in RAW_FEATURES:
            results["features"][cfg["column"]] = m["value"]
        else:
            results[f"{cfg['column']}_p"] = m["value"]
    return results, snapshot


def live_performance(current: pd.DataFrame) -> tuple[float, float] | None:
    labelled = current.dropna(subset=["true_label"])
    positives = labelled[labelled["true_label"] == 1]
    if len(labelled) < 10 or len(positives) == 0:
        return None
    accuracy = (labelled["prediction"] == labelled["true_label"]).mean()
    recall = (positives["prediction"] == 1).mean()
    return float(accuracy), float(recall)


def update_metrics() -> dict | None:
    current = load_window(PARAMS["window_size"])
    if current is None or len(current) < 30:
        return None
    p = PARAMS["p_value_threshold"]
    results, snapshot = run_drift(load_reference(), current, p)

    WINDOW.set(len(current))
    FEEDBACK_WINDOW.set(int(current["true_label"].notna().sum()))
    DATA_DRIFT_SHARE.set(results["drift_share"])
    for feature, p_value in results["features"].items():
        FEATURE_DRIFT.labels(feature=feature).set(p_value)
    PREDICTION_DRIFT_SCORE.set(results["prediction_p"])
    PREDICTION_DRIFT.set(int(results["prediction_p"] < p))
    label_p = results["label_p"]  # None when there are too few labels in the window
    LABEL_DRIFT_SCORE.set(label_p if label_p is not None else float("nan"))
    LABEL_DRIFT.set(int(label_p is not None and label_p < p))
    accuracy, recall = live_performance(current) or (float("nan"), float("nan"))
    ACCURACY.set(accuracy)
    RECALL.set(recall)

    state["snapshot"] = snapshot  # HTML is rendered only when /report is opened
    return results


def monitoring_loop(stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            update_metrics()
        except Exception as exc:  # keep the loop alive; the error is visible in the logs
            print(f"[drift] update failed: {exc!r}")
        stop.wait(PARAMS["interval_seconds"])


def trigger_retraining(reason: str) -> dict:
    """Call GitHub repository_dispatch, at most once per cooldown period."""
    token, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPO")
    if not token or not repo:
        return {"triggered": False, "reason": "GITHUB_TOKEN / GITHUB_REPO not configured"}
    wait = PARAMS["alert_cooldown_seconds"] - (time.time() - state["last_trigger"])
    if wait > 0:
        return {"triggered": False, "reason": f"cooldown active ({int(wait)}s left)"}

    # Share the labeled production data with the retrain job (it appends it to the raw data)
    feedback_uri = os.getenv("FEEDBACK_URI")
    try:
        labeled_rows = export_labeled_data(feedback_uri) if feedback_uri else 0
    except Exception as exc:  # an S3 problem must not block retraining
        print(f"[alert] labeled data export failed: {exc!r}")
        labeled_rows = 0

    response = httpx.post(
        f"https://api.github.com/repos/{repo}/dispatches",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        json={
            "event_type": "drift-detected",
            "client_payload": {"reason": reason, "labeled_rows": labeled_rows},
        },
        timeout=10,
    )
    response.raise_for_status()
    state["last_trigger"] = time.time()
    state["triggers"] += 1
    RETRAIN_TRIGGERS.set(state["triggers"])
    return {"triggered": True, "reason": reason}


@asynccontextmanager
async def lifespan(app: FastAPI):
    stop = threading.Event()
    threading.Thread(target=monitoring_loop, args=(stop,), daemon=True).start()
    yield
    stop.set()


app = FastAPI(title="Drift Monitoring Service", lifespan=lifespan)


class GrafanaAlert(BaseModel):
    status: str = "firing"
    title: str = ""
    alerts: list[dict] = []


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def verify_token(authorization: Annotated[str | None, Header()] = None) -> None:
    """Shared-secret check for endpoints that trigger work (Grafana sends this header)."""
    expected = os.getenv("ALERT_WEBHOOK_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="ALERT_WEBHOOK_TOKEN not configured")
    if not authorization or not hmac.compare_digest(authorization, f"Bearer {expected}"):
        raise HTTPException(status_code=401, detail="Invalid or missing token")


TokenDep = Depends(verify_token)


@app.post("/check", dependencies=[TokenDep])
def check_now() -> dict:
    """Run a drift check immediately (handy for demos)."""
    return {"results": update_metrics()}


@app.get("/report", response_class=HTMLResponse)
def report() -> str:
    """Full Evidently report of the latest drift check."""
    if state["snapshot"] is None:
        return "<p>No report yet: send at least 30 requests to the API.</p>"
    return state["snapshot"].get_html_str(as_iframe=False)


@app.post("/alert", dependencies=[TokenDep])
def alert(payload: GrafanaAlert) -> dict:
    """Webhook target for Grafana alerts -> triggers continuous training."""
    if payload.status != "firing":
        return {"triggered": False, "reason": f"alert status is {payload.status}"}
    names = [a.get("labels", {}).get("alertname", "?") for a in payload.alerts] or [payload.title]
    result = trigger_retraining(", ".join(names))
    print(f"[alert] {names} -> {result}")
    return result
