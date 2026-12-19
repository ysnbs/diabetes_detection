import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_dummy_artifacts import make_artifacts, synthetic_data  # noqa: E402

PATIENT = {
    "Pregnancies": 2,
    "Glucose": 138,
    "BloodPressure": 62,
    "SkinThickness": 35,
    "Insulin": 0,
    "BMI": 33.6,
    "DiabetesPedigreeFunction": 0.127,
    "Age": 47,
}


@pytest.fixture
def raw_df():
    return synthetic_data(n=200, seed=1)


@pytest.fixture
def artifacts_dir(tmp_path):
    make_artifacts(model_dir=str(tmp_path / "models"), data_dir=str(tmp_path / "data"))
    return tmp_path


@pytest.fixture
def client(artifacts_dir, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(artifacts_dir / "models"))
    monkeypatch.setenv("LOG_DIR", str(artifacts_dir / "logs"))
    from api.main import app

    with TestClient(app) as c:
        yield c
