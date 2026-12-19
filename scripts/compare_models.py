"""Markdown comparison of the new champion vs the previous one, posted as a PR comment.

Usage: python -m scripts.compare_models PREVIOUS_CHAMPION NEW_CHAMPION BEST_PARAMS OUTPUT_MD
(PREVIOUS_CHAMPION may not exist: then this is the first champion.)
"""

import json
import sys
from pathlib import Path

METRICS = ["roc_auc", "accuracy", "f1", "recall", "precision"]


def load(path: str) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def delta_cell(new: float, old: float) -> str:
    diff = new - old
    icon = "🟢" if diff > 0.0005 else "🔴" if diff < -0.0005 else "⚪"
    return f"{icon} {diff:+.3f}"


def comparison_markdown(new: dict, previous: dict | None, best: dict | None = None) -> str:
    lines = ["## Model comparison: new model vs current champion on `main`", ""]
    if previous is None:
        lines += ["_No champion on `main` yet: this model becomes the first champion._", ""]
    prev = previous or {}
    lines += [
        "| Metric (test set) | Previous champion | New model | Δ |",
        "|---|---|---|---|",
        f"| model | {prev.get('model', '—')} | **{new.get('model', '—')}** | |",
    ]
    for m in METRICS:
        old = prev.get(m)
        old_cell, delta = ("—", "—") if old is None else (f"{old:.3f}", delta_cell(new[m], old))
        lines.append(f"| {m} | {old_cell} | **{new[m]:.3f}** | {delta} |")
    lines += ["", "✅ The new model passed the quality gate (ROC-AUC ≥ champion − tolerance)."]
    if best:
        lines += [
            "",
            f"<details><summary>Optuna best params (CV ROC-AUC {best['cv_roc_auc']:.3f})</summary>",
            "",
            "```json",
            json.dumps(best["params"], indent=2),
            "```",
            "</details>",
        ]
    return "\n".join(lines) + "\n"


def main():
    previous_path, new_path, best_path, out_path = sys.argv[1:5]
    new = json.loads(Path(new_path).read_text())
    md = comparison_markdown(new, load(previous_path), load(best_path))
    Path(out_path).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
