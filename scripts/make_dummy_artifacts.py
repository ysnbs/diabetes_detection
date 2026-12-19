"""Create a tiny synthetic dataset + model so CI/tests run without Kaggle credentials."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess import RAW_FEATURES, add_features, fit_imputer, save_json  # noqa: E402

FEATURES = ["Glucose", "BMI", "Age", "Glucose_BMI", "DiabetesPedigreeFunction"]


def synthetic_data(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "Pregnancies": rng.integers(0, 10, n),
            "Glucose": rng.normal(120, 30, n).clip(50, 199),
            "BloodPressure": rng.normal(70, 12, n).clip(30, 120),
            "SkinThickness": rng.normal(28, 9, n).clip(7, 60),
            "Insulin": rng.normal(140, 80, n).clip(15, 600),
            "BMI": rng.normal(32, 7, n).clip(18, 60),
            "DiabetesPedigreeFunction": rng.gamma(2, 0.25, n).clip(0.08, 2.4),
            "Age": rng.integers(21, 80, n),
        }
    )
    logit = 0.04 * (df["Glucose"] - 120) + 0.08 * (df["BMI"] - 32) + 0.02 * (df["Age"] - 35)
    df["Outcome"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def make_artifacts(model_dir: str = "models", data_dir: str = "data/processed") -> None:
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    df = synthetic_data()
    df.to_csv(f"{data_dir}/train.csv", index=False)
    model = LogisticRegression(max_iter=1000).fit(add_features(df)[FEATURES], df["Outcome"])
    joblib.dump(model, f"{model_dir}/model.joblib")
    save_json(fit_imputer(df[RAW_FEATURES]), f"{model_dir}/imputer.json")
    save_json(FEATURES, f"{model_dir}/selected_features.json")
    reference = df.assign(prediction=model.predict(add_features(df)[FEATURES]))
    reference.to_csv(f"{data_dir}/reference.csv", index=False)


if __name__ == "__main__":
    make_artifacts()
    print("Dummy artifacts written to models/ and data/processed/")
