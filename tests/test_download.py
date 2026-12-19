import pandas as pd

from src.download import append_feedback


def test_append_feedback_adds_labeled_rows(raw_df, tmp_path):
    raw_path = tmp_path / "diabetes.csv"
    raw_df.to_csv(raw_path, index=False)
    feedback_path = tmp_path / "labeled.csv"
    raw_df.head(7).to_csv(feedback_path, index=False)

    assert append_feedback(str(raw_path), str(feedback_path)) == 7

    assert len(pd.read_csv(raw_path)) == len(raw_df) + 7


def test_append_feedback_skips_missing_file(raw_df, tmp_path):
    raw_path = tmp_path / "diabetes.csv"
    raw_df.to_csv(raw_path, index=False)
    assert append_feedback(str(raw_path), str(tmp_path / "missing.csv")) == 0
