"""Load train/test with engineered + selected features."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.preprocess import add_features, load_json


def split_xy(df: pd.DataFrame, target: str):
    features = load_json("models/selected_features.json")
    return add_features(df)[features], df[target]


def load_xy(path: str, target: str):
    return split_xy(pd.read_csv(path), target)


def load_training(params: dict):
    """Shared setup for model selection and tuning: X, y, class weight and CV splitter."""
    X, y = load_xy(params["data"]["train_path"], params["data"]["target"])
    pos_weight = (y == 0).sum() / (y == 1).sum()
    cv = StratifiedKFold(params["model_selection"]["cv_folds"], shuffle=True, random_state=params["seed"])
    return X, y, pos_weight, cv
