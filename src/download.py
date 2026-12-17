"""Step 1: download the Pima Indians diabetes dataset from Kaggle."""

from pathlib import Path

from src.preprocess import load_params


def main():
    params = load_params()["data"]
    out_dir = Path(params["raw_path"]).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    from kaggle.api.kaggle_api_extended import KaggleApi  # needs kaggle.json or env vars

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(params["kaggle_dataset"], path=str(out_dir), unzip=True)
    print(f"Downloaded to {out_dir}: {[p.name for p in out_dir.iterdir()]}")


if __name__ == "__main__":
    main()
