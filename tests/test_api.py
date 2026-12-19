from tests.conftest import PATIENT


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_probability(client):
    r = client.post("/predict", json=PATIENT)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["prediction"] in (0, 1)


def test_predict_rejects_invalid_input(client):
    r = client.post("/predict", json={**PATIENT, "Glucose": -5})
    assert r.status_code == 422


def test_feedback_is_stored(client, artifacts_dir):
    request_id = client.post("/predict", json=PATIENT).json()["request_id"]
    r = client.post("/feedback", json={"request_id": request_id, "true_label": 1})
    assert r.status_code == 200
    assert request_id in (artifacts_dir / "logs" / "feedback.csv").read_text()


def test_metrics_endpoint(client):
    client.post("/predict", json=PATIENT)
    text = client.get("/metrics").text
    assert "diabetes_predictions_total" in text


def test_feedback_rejects_unknown_id_format(client):
    client.post("/predict", json=PATIENT)
    r = client.post("/feedback", json={"request_id": "not-a-uuid", "true_label": 1})
    assert r.status_code == 422


def test_feedback_rejects_ids_never_issued(client):
    client.post("/predict", json=PATIENT)
    r = client.post("/feedback", json={"request_id": "00000000-0000-4000-8000-000000000000", "true_label": 1})
    assert r.status_code == 404
