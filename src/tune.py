"""Step 5: tune the best model with Optuna, track every trial in MLflow, register the model."""

import joblib
import matplotlib

matplotlib.use("Agg")
import mlflow  # noqa: E402
import mlflow.lightgbm  # noqa: E402
import mlflow.sklearn  # noqa: E402
import mlflow.xgboost  # noqa: E402
import optuna  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402

from src.data import load_training  # noqa: E402
from src.models import build_model, search_space  # noqa: E402
from src.preprocess import load_json, load_params, save_json  # noqa: E402


def log_model(name: str, model, registered_name: str) -> None:
    """Log with the model's native MLflow flavor (safe serialization for each library)."""
    if name == "xgboost":
        mlflow.xgboost.log_model(model, "model", registered_model_name=registered_name)
    elif name == "lightgbm":
        mlflow.lightgbm.log_model(model, "model", registered_model_name=registered_name)
    else:  # skops format: only explicitly trusted types can be loaded back
        mlflow.sklearn.log_model(
            model,
            "model",
            registered_model_name=registered_name,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )


def main():
    params = load_params()
    seed = params["seed"]
    name = load_json("reports/best_model.json")["model"]
    X, y, pos_weight, cv = load_training(params)

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment("tuning")

    with mlflow.start_run(run_name=f"optuna-{name}") as parent:

        def objective(trial):
            trial_params = search_space(name, trial)
            model = build_model(name, trial_params, seed=seed, pos_weight=pos_weight)
            with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
                mlflow.log_params(trial_params)
                score = cross_val_score(model, X, y, cv=cv, scoring="roc_auc").mean()
                mlflow.log_metric("cv_roc_auc", score)
            return score

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=params["tuning"]["n_trials"], show_progress_bar=False)

        best_params = study.best_params
        model = build_model(name, best_params, seed=seed, pos_weight=pos_weight).fit(X, y)

        mlflow.log_param("model", name)
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_cv_roc_auc", study.best_value)
        for plot_name, plot_fn in [
            ("optuna_history", optuna.visualization.matplotlib.plot_optimization_history),
            ("optuna_param_importance", optuna.visualization.matplotlib.plot_param_importances),
        ]:
            fig = plot_fn(study).figure
            fig.tight_layout()
            fig.savefig(f"reports/{plot_name}.png")
            mlflow.log_artifact(f"reports/{plot_name}.png")
        mlflow.log_artifact("models/selected_features.json")
        mlflow.log_artifact("models/imputer.json")
        log_model(name, model, params["mlflow"]["model_name"])

    joblib.dump(model, "models/model.joblib")
    save_json(
        {
            "model": name,
            "params": best_params,
            "cv_roc_auc": study.best_value,
            "mlflow_run_id": parent.info.run_id,
        },
        "reports/best_params.json",
    )
    print(f"Best {name} CV ROC-AUC: {study.best_value:.3f}\nParams: {best_params}")


if __name__ == "__main__":
    main()
