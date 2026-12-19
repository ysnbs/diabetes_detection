"""Step 1: download the Pima Indians diabetes dataset from Kaggle,
then add the labeled production data (from /feedback) when FEEDBACK_URI is set."""

import os
from pathlib import Path

import pandas as pd

from src.preprocess import load_params


def append_feedback(raw_path: str, uri: str) -> int:
    """Append the labeled production rows exported by the drift service to the raw data."""
    try:
        feedback = pd.read_csv(uri)
    except FileNotFoundError:
        print(f"No labeled production data at {uri} yet")
        return 0
    raw = pd.read_csv(raw_path)
    pd.concat([raw, feedback[raw.columns]], ignore_index=True).to_csv(raw_path, index=False)
    print(f"Added {len(feedback)} labeled production rows to {raw_path}")
    return len(feedback)


def main():
    params = load_params()["data"]
    out_dir = Path(params["raw_path"]).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    from kaggle.api.kaggle_api_extended import KaggleApi  # needs kaggle.json or env vars

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(params["kaggle_dataset"], path=str(out_dir), unzip=True)
    print(f"Downloaded to {out_dir}: {[p.name for p in out_dir.iterdir()]}")

    if feedback_uri := os.getenv("FEEDBACK_URI"):
        append_feedback(params["raw_path"], feedback_uri)


if __name__ == "__main__":
    main()
