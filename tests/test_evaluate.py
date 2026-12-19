from scripts.compare_models import comparison_markdown
from src.evaluate import passes_gate

NEW = {"model": "xgboost", "roc_auc": 0.84, "accuracy": 0.77, "f1": 0.68, "recall": 0.74, "precision": 0.63}


def test_gate_passes_without_champion():
    assert passes_gate({"roc_auc": 0.7}, None, 0.02)


def test_gate_blocks_worse_model():
    assert not passes_gate({"roc_auc": 0.75}, {"roc_auc": 0.83}, 0.02)
    assert passes_gate({"roc_auc": 0.82}, {"roc_auc": 0.83}, 0.02)


def test_comparison_shows_deltas_against_previous_champion():
    previous = {**NEW, "model": "random_forest", "roc_auc": 0.82, "recall": 0.80}
    md = comparison_markdown(NEW, previous)
    assert "| model | random_forest | **xgboost** | |" in md
    assert "| roc_auc | 0.820 | **0.840** | 🟢 +0.020 |" in md
    assert "| recall | 0.800 | **0.740** | 🔴 -0.060 |" in md


def test_comparison_without_previous_champion():
    md = comparison_markdown(NEW, None, {"params": {"max_depth": 3}, "cv_roc_auc": 0.83})
    assert "first champion" in md
    assert "| roc_auc | — | **0.840** | — |" in md
    assert '"max_depth": 3' in md
