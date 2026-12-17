"""Step 3: feature engineering + selection with Mutual Information and Boruta."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from boruta import BorutaPy  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402

from src.preprocess import add_features, load_params, save_json  # noqa: E402


def mutual_information(X: pd.DataFrame, y: pd.Series, seed: int) -> pd.Series:
    scores = mutual_info_classif(X, y, random_state=seed)
    return pd.Series(scores, index=X.columns).sort_values(ascending=False)


def boruta(X: pd.DataFrame, y: pd.Series, seed: int, max_iter: int) -> pd.DataFrame:
    rf = RandomForestClassifier(max_depth=5, class_weight="balanced", n_jobs=-1, random_state=seed)
    selector = BorutaPy(rf, n_estimators="auto", max_iter=max_iter, random_state=seed)
    selector.fit(X.values, y.values)
    status = np.where(
        selector.support_, "confirmed", np.where(selector.support_weak_, "tentative", "rejected")
    )
    return pd.DataFrame({"feature": X.columns, "status": status, "rank": selector.ranking_})


def select_features(mi: pd.Series, boruta_df: pd.DataFrame, top_k: int) -> list[str]:
    """Keep features confirmed by Boruta + the top-k by MI (never empty)."""
    confirmed = set(boruta_df.loc[boruta_df["status"] == "confirmed", "feature"])
    top_mi = set(mi.head(top_k).index)
    return [f for f in mi.index if f in confirmed | top_mi]  # ordered by MI score


def main():
    params = load_params()
    target, seed = params["data"]["target"], params["seed"]

    train = add_features(pd.read_csv(params["data"]["train_path"]))
    X, y = train.drop(columns=[target]), train[target]

    mi = mutual_information(X, y, seed)
    boruta_df = boruta(X, y, seed, params["features"]["boruta_max_iter"])
    selected = select_features(mi, boruta_df, params["features"]["mi_top_k"])

    Path("reports").mkdir(exist_ok=True)
    mi.rename("mi_score").to_csv("reports/mi_scores.csv", index_label="feature")
    boruta_df.to_csv("reports/boruta.csv", index=False)
    save_json(selected, "models/selected_features.json")

    ax = mi.sort_values().plot.barh(figsize=(7, 5), title="Mutual information with Outcome")
    ax.figure.tight_layout()
    ax.figure.savefig("reports/mi_scores.png")
    plt.close("all")

    print("MI scores:\n", mi.round(3))
    print("Boruta:\n", boruta_df.sort_values("rank").to_string(index=False))
    print("Selected features:", selected)


if __name__ == "__main__":
    main()
