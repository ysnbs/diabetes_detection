"""Preprocessing shared by training and the API, so both always match."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAW_FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
# In the Pima dataset a 0 in these columns means "not measured".
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_params(path: str = "params.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def zeros_to_nan(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    return df


def fit_imputer(train: pd.DataFrame) -> dict:
    """Learn medians and clipping bounds from the TRAIN set only (no leakage)."""
    return {
        "medians": train[RAW_FEATURES].median().to_dict(),
        "lower": train[RAW_FEATURES].quantile(0.01).to_dict(),
        "upper": train[RAW_FEATURES].quantile(0.99).to_dict(),
    }


def apply_imputer(df: pd.DataFrame, imputer: dict) -> pd.DataFrame:
    df = df.copy()
    df[RAW_FEATURES] = df[RAW_FEATURES].fillna(imputer["medians"])
    df[RAW_FEATURES] = df[RAW_FEATURES].clip(
        lower=pd.Series(imputer["lower"]), upper=pd.Series(imputer["upper"]), axis=1
    )
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering: interactions and medical categories."""
    df = df.copy()
    df["Glucose_BMI"] = df["Glucose"] * df["BMI"]
    df["Insulin_Glucose"] = df["Insulin"] / df["Glucose"]
    df["Age_group"] = pd.cut(df["Age"], bins=[0, 30, 45, 60, 200], labels=False)
    # WHO BMI categories: underweight, normal, overweight, obese
    df["BMI_category"] = pd.cut(df["BMI"], bins=[0, 18.5, 25, 30, 200], labels=False)
    return df


def prepare_input(raw: pd.DataFrame, imputer: dict, features: list[str]) -> pd.DataFrame:
    """Full serving transform: raw API input -> model-ready columns."""
    df = apply_imputer(zeros_to_nan(raw[RAW_FEATURES]), imputer)
    return add_features(df)[features]


def save_json(obj, path: str | Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str | Path):
    with open(path) as f:
        return json.load(f)
