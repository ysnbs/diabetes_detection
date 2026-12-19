import pandas as pd

from src.features import mutual_information, select_features
from src.preprocess import add_features


def test_add_features_creates_columns(raw_df):
    out = add_features(raw_df)
    for col in ["Glucose_BMI", "Insulin_Glucose", "Age_group", "BMI_category"]:
        assert col in out.columns
    assert (out["Glucose_BMI"] == raw_df["Glucose"] * raw_df["BMI"]).all()


def test_selection_never_empty_and_includes_top_mi(raw_df):
    X = add_features(raw_df).drop(columns=["Outcome"])
    mi = mutual_information(X, raw_df["Outcome"], seed=0)
    nothing_confirmed = pd.DataFrame({"feature": X.columns, "status": "rejected", "rank": 2})
    selected = select_features(mi, nothing_confirmed, top_k=3)
    assert selected == list(mi.head(3).index)


def test_selection_adds_boruta_confirmed(raw_df):
    X = add_features(raw_df).drop(columns=["Outcome"])
    mi = mutual_information(X, raw_df["Outcome"], seed=0)
    last = mi.index[-1]
    boruta = pd.DataFrame(
        {
            "feature": X.columns,
            "status": ["confirmed" if f == last else "rejected" for f in X.columns],
            "rank": 1,
        }
    )
    assert last in select_features(mi, boruta, top_k=2)
