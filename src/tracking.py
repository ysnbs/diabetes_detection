"""MLflow setup shared by the pipeline steps.

In CI the runner is temporary, so the workflow restores mlflow.db from S3 before training
and saves it back after. MLFLOW_ARTIFACT_ROOT (e.g. s3://bucket/mlflow/artifacts) sends
models and plots to S3 too. Without it (local runs), MLflow stores everything locally.
"""

import os

import mlflow


def setup_mlflow(params: dict, experiment: str) -> None:
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    root = os.getenv("MLFLOW_ARTIFACT_ROOT")
    if root and mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=f"{root.rstrip('/')}/{experiment}")
    mlflow.set_experiment(experiment)
