"""Step 4: compare candidate models with cross-validation and pick the best."""

import mlflow
import pandas as pd
from sklearn.model_selection import cross_validate

from src.data import load_training
from src.models import build_model
from src.preprocess import load_params, save_json

SCORING = ["roc_auc", "f1", "recall", "precision"]


def main():
    params = load_params()
    seed = params["seed"]
    X, y, pos_weight, cv = load_training(params)

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment("model-selection")

    rows = []
    for name in params["model_selection"]["candidates"]:
        model = build_model(name, seed=seed, pos_weight=pos_weight)
        scores = cross_validate(model, X, y, cv=cv, scoring=SCORING)
        metrics = {m: scores[f"test_{m}"].mean() for m in SCORING}
        with mlflow.start_run(run_name=name):
            mlflow.log_param("model", name)
            mlflow.log_param("features", list(X.columns))
            mlflow.log_metrics({f"cv_{k}": v for k, v in metrics.items()})
        rows.append({"model": name, **metrics})
        print(f"{name:14s} " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

    table = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    table.to_csv("reports/model_comparison.csv", index=False)
    best = table.iloc[0]
    save_json({"model": best["model"], "cv_roc_auc": float(best["roc_auc"])}, "reports/best_model.json")
    print(f"\nBest model: {best['model']} (ROC-AUC {best['roc_auc']:.3f})")


if __name__ == "__main__":
    main()
