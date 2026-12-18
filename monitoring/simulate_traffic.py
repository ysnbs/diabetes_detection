"""Send demo traffic to the API: normal patients or drifted patients (+ true labels).

python -m monitoring.simulate_traffic --mode normal --n 150
python -m monitoring.simulate_traffic --mode drift  --n 150
"""

import argparse
import random

import httpx
import pandas as pd

from src.preprocess import RAW_FEATURES


def make_patient(row: pd.Series, mode: str) -> tuple[dict, int]:
    patient = {f: float(row[f]) for f in RAW_FEATURES}
    label = int(row["Outcome"])
    if mode == "drift":
        # Older, heavier population with higher glucose, and many more diabetics.
        patient["Glucose"] = min(patient["Glucose"] + 45, 299)
        patient["BMI"] = min(patient["BMI"] + 9, 79)
        patient["Age"] = min(patient["Age"] + 20, 119)
        patient["Insulin"] = min(patient["Insulin"] * 1.8, 899)
        label = 1 if random.random() < 0.8 else 0
    patient["Pregnancies"] = int(patient["Pregnancies"])
    patient["Age"] = int(patient["Age"])
    return patient, label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["normal", "drift"], default="normal")
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--data", default="data/processed/test.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.data).sample(args.n, replace=True, random_state=None)
    sent = positives = 0
    with httpx.Client(base_url=args.url, timeout=5) as client:  # one connection, reused
        for _, row in df.iterrows():
            patient, label = make_patient(row, args.mode)
            response = client.post("/predict", json=patient)
            response.raise_for_status()
            result = response.json()
            client.post("/feedback", json={"request_id": result["request_id"], "true_label": label})
            sent += 1
            positives += result["prediction"]
    print(f"Sent {sent} '{args.mode}' requests; {positives} predicted diabetic.")


if __name__ == "__main__":
    main()
