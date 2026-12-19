"""Step 6: evaluate on the test set + quality gate before deployment.

The gate compares the new model with the current champion, whose metrics live in
reports/champion.json (committed to git). If the new model is worse, the script
exits with code 1, which stops the CI/CD deployment.
"""

import os
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import split_xy  # noqa: E402
from src.preprocess import RAW_FEATURES, load_json, load_params, save_json  # noqa: E402

CHAMPION_FILE = "reports/champion.json"
REFERENCE_FILE = "data/processed/reference.csv"


def compute_metrics(y, pred, proba) -> dict:
    return {
        "roc_auc": roc_auc_score(y, proba),
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "recall": recall_score(y, pred),
        "precision": precision_score(y, pred),
    }


def passes_gate(new: dict, champion: dict | None, tolerance: float) -> bool:
    if champion is None:
        return True
    return new["roc_auc"] >= champion["roc_auc"] - tolerance


def main():
    params = load_params()
    target = params["data"]["target"]
    test = pd.read_csv(params["data"]["test_path"])
    X, y = split_xy(test, target)
    model = joblib.load("models/model.joblib")
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = compute_metrics(y, pred, proba)
    save_json(metrics, "reports/metrics.json")

    # Reference data for drift monitoring: held-out rows + this model's predictions
    test[RAW_FEATURES + [target]].assign(prediction=pred).to_csv(REFERENCE_FILE, index=False)
    print("Test metrics:", {k: round(v, 3) for k, v in metrics.items()})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y, pred, ax=axes[0], colorbar=False)
    RocCurveDisplay.from_predictions(y, proba, ax=axes[1])
    fig.tight_layout()
    fig.savefig("reports/evaluation.png")

    # Log test metrics to the tuning run
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    best = load_json("reports/best_params.json")
    run_id = best["mlflow_run_id"]
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_artifact("reports/evaluation.png")

    champion = load_json(CHAMPION_FILE) if Path(CHAMPION_FILE).exists() else None
    if champion is None and os.getenv("REQUIRE_CHAMPION") == "1":
        print(f"QUALITY GATE FAILED: {CHAMPION_FILE} missing - commit it after your first local run")
        sys.exit(1)
    if not passes_gate(metrics, champion, params["evaluate"]["gate_tolerance"]):
        print(
            f"QUALITY GATE FAILED: new ROC-AUC {metrics['roc_auc']:.3f} < "
            f"champion {champion['roc_auc']:.3f} - tolerance"
        )
        sys.exit(1)

    # Promote the model version registered by this pipeline run
    client = MlflowClient()
    name = params["mlflow"]["model_name"]
    (version,) = client.search_model_versions(f"name='{name}' and run_id='{run_id}'")
    client.set_registered_model_alias(name, "champion", version.version)
    save_json({**metrics, "model": best["model"], "model_version": version.version}, CHAMPION_FILE)
    print(f"QUALITY GATE PASSED: {name} v{version.version} is now @champion")


if __name__ == "__main__":
    main()
