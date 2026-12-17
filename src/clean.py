"""Step 2: clean the raw data and split it into train/test."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocess import (
    RAW_FEATURES,
    apply_imputer,
    fit_imputer,
    load_params,
    save_json,
    zeros_to_nan,
)


def validate_raw(df: pd.DataFrame, target: str) -> None:
    """Data quality checks: fail the pipeline early if the raw data looks wrong."""
    missing = set(RAW_FEATURES + [target]) - set(df.columns)
    assert not missing, f"Missing columns: {missing}"
    assert set(df[target].unique()) <= {0, 1}, "Target must be binary 0/1"
    assert (df[RAW_FEATURES] >= 0).all().all(), "Negative values found"
    assert len(df) >= 100, f"Too few rows: {len(df)}"


def main():
    params = load_params()
    data = params["data"]

    df = pd.read_csv(data["raw_path"])
    print(f"Raw shape: {df.shape}")
    validate_raw(df, data["target"])

    df = df.drop_duplicates()
    df = zeros_to_nan(df)
    print("Missing values after zeros -> NaN:\n", df.isna().sum()[df.isna().sum() > 0])

    train, test = train_test_split(
        df, test_size=data["test_size"], stratify=df[data["target"]], random_state=params["seed"]
    )

    imputer = fit_imputer(train)  # medians + clip bounds learned on train only
    train, test = apply_imputer(train, imputer), apply_imputer(test, imputer)

    Path(data["train_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    train.to_csv(data["train_path"], index=False)
    test.to_csv(data["test_path"], index=False)
    save_json(imputer, "models/imputer.json")
    print(f"Train: {train.shape}, Test: {test.shape}")


if __name__ == "__main__":
    main()
