import numpy as np
import pytest

from src.clean import validate_raw
from src.preprocess import ZERO_AS_MISSING, apply_imputer, fit_imputer, zeros_to_nan


def test_zeros_become_nan(raw_df):
    raw_df.loc[0, ZERO_AS_MISSING] = 0
    cleaned = zeros_to_nan(raw_df)
    assert cleaned.loc[0, ZERO_AS_MISSING].isna().all()
    assert cleaned.loc[0, "Pregnancies"] == raw_df.loc[0, "Pregnancies"]  # 0 pregnancies is valid


def test_imputer_uses_train_medians_only(raw_df):
    train, test = raw_df.iloc[:150], raw_df.iloc[150:].copy()
    test.loc[test.index[0], "Glucose"] = np.nan
    imputer = fit_imputer(train)
    filled = apply_imputer(test, imputer)
    expected = train["Glucose"].median()
    lo, hi = imputer["lower"]["Glucose"], imputer["upper"]["Glucose"]
    assert filled.iloc[0]["Glucose"] == pytest.approx(min(max(expected, lo), hi))
    assert not filled.isna().any().any()


def test_validate_raw_rejects_bad_target(raw_df):
    raw_df.loc[0, "Outcome"] = 5
    with pytest.raises(AssertionError):
        validate_raw(raw_df, "Outcome")
