import numpy as np
import pandas as pd

from monitoring import drift_service
from scripts.make_dummy_artifacts import synthetic_data
from src.preprocess import RAW_FEATURES


def make_reference(n=500):
    ref = synthetic_data(n=n)
    return ref.assign(prediction=ref["Outcome"])


def make_current(n=100, shift=0.0, label_rate=None, seed=2):
    cur = synthetic_data(n=n, seed=seed)
    if shift:
        cur["Glucose"] += shift
        cur["BMI"] += shift / 5
        cur["Age"] += int(shift / 2)
        cur["Insulin"] *= 1.8
    cur["prediction"] = cur["Outcome"]
    cur["true_label"] = (
        cur["Outcome"]
        if label_rate is None
        else (np.random.default_rng(0).random(n) < label_rate).astype(int)
    )
    return cur


def test_no_drift_on_same_distribution():
    results, _ = drift_service.run_drift(make_reference(), make_current(), 0.05)
    assert results["drift_share"] <= 0.25
    assert results["label_p"] > 0.05


def test_shifted_data_raises_drift_share():
    results, _ = drift_service.run_drift(make_reference(), make_current(shift=45), 0.05)
    assert results["drift_share"] >= 0.3
    assert results["features"]["Glucose"] < 0.05


def test_label_drift_detected():
    results, _ = drift_service.run_drift(make_reference(), make_current(label_rate=0.9), 0.05)
    assert results["label_p"] < 0.05


def test_live_performance():
    accuracy, recall = drift_service.live_performance(make_current())
    assert accuracy == 1.0 and recall == 1.0


def test_alert_without_token_does_not_trigger(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert drift_service.trigger_retraining("test")["triggered"] is False


def test_alert_cooldown_blocks_repeat_calls(monkeypatch):
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            pass

    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPO", "me/repo")
    monkeypatch.setattr(drift_service.httpx, "post", lambda *a, **k: calls.append(1) or FakeResponse())
    monkeypatch.setitem(drift_service.state, "last_trigger", 0.0)

    assert drift_service.trigger_retraining("drift")["triggered"] is True
    assert drift_service.trigger_retraining("drift")["triggered"] is False
    assert len(calls) == 1


def test_alert_requires_token(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ALERT_WEBHOOK_TOKEN", "secret")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    client = TestClient(drift_service.app)
    body = {"status": "firing", "alerts": []}
    assert client.post("/alert", json=body).status_code == 401
    assert client.post("/alert", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = client.post("/alert", json=body, headers={"Authorization": "Bearer secret"})
    assert ok.status_code == 200 and ok.json()["triggered"] is False  # no GitHub token configured


def test_label_gauges_reset_when_too_few_labels(monkeypatch):
    current = make_current(label_rate=0.9)
    monkeypatch.setattr(drift_service, "load_window", lambda _: current)
    monkeypatch.setattr(drift_service, "load_reference", make_reference)
    drift_service.update_metrics()
    assert drift_service.LABEL_DRIFT._value.get() == 1

    current["true_label"] = np.nan  # labels stop arriving
    drift_service.update_metrics()
    assert drift_service.LABEL_DRIFT._value.get() == 0
    assert np.isnan(drift_service.RECALL._value.get())


def test_export_labeled_data_keeps_only_labeled_raw_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(drift_service, "LOG_DIR", tmp_path)
    preds = synthetic_data(n=5).drop(columns="Outcome")
    preds["Insulin"] = 0  # raw value: must not be imputed in the export
    preds.insert(0, "request_id", [f"id{i}" for i in range(5)])
    preds.assign(prediction=1).to_csv(tmp_path / "predictions.csv", index=False)
    feedback = pd.DataFrame({"request_id": ["id1", "id3", "id3"], "true_label": [1, 1, 0]})
    feedback.to_csv(tmp_path / "feedback.csv", index=False)

    out = tmp_path / "labeled.csv"
    assert drift_service.export_labeled_data(str(out)) == 2
    labeled = pd.read_csv(out)
    assert list(labeled.columns) == RAW_FEATURES + ["Outcome"]
    assert labeled["Outcome"].tolist() == [1, 0]  # last feedback wins for id3
    assert (labeled["Insulin"] == 0).all()


def test_export_skips_when_nothing_is_labeled(tmp_path, monkeypatch):
    monkeypatch.setattr(drift_service, "LOG_DIR", tmp_path)
    preds = synthetic_data(n=3).drop(columns="Outcome").assign(request_id=["a", "b", "c"], prediction=0)
    preds.to_csv(tmp_path / "predictions.csv", index=False)
    out = tmp_path / "labeled.csv"
    assert drift_service.export_labeled_data(str(out)) == 0
    assert not out.exists()  # an earlier export would be kept, not replaced by an empty file
