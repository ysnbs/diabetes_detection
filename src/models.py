"""Candidate models and their Optuna search spaces."""

import optuna
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def build_model(name: str, params: dict | None = None, seed: int = 42, pos_weight: float = 1.0):
    params = params or {}
    if name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed, **params),
        )
    if name == "random_forest":
        return RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed, **params)
    if name == "xgboost":
        return XGBClassifier(
            scale_pos_weight=pos_weight, eval_metric="logloss", random_state=seed, n_jobs=-1, **params
        )
    if name == "lightgbm":
        return LGBMClassifier(
            class_weight="balanced", subsample_freq=1, random_state=seed, verbose=-1, **params
        )
    raise ValueError(f"Unknown model: {name}")


def search_space(name: str, trial: optuna.Trial) -> dict:
    if name == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 100, log=True)}
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 8, 64),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
    raise ValueError(f"Unknown model: {name}")
