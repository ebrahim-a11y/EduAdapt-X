"""Train and tune the Logistic Regression baseline using train and validation splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from src.config import Settings
from src.models.baseline import (
    build_baseline_pipeline,
    prepare_baseline_xy,
    save_baseline_model,
)


def train_baseline(
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
    c_candidates: tuple[float, ...] = (0.1, 1.0, 10.0),
) -> dict[str, Any]:
    """Select C on validation split and save the best Logistic Regression baseline."""
    proc_dir = processed_dir or Settings.PROCESSED_DATA_DIR
    out_dir = models_dir or Settings.SAVED_MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(proc_dir / "train_interactions.csv")
    val_df = pd.read_csv(proc_dir / "val_interactions.csv")

    X_train, y_train = prepare_baseline_xy(train_df, next_step_only=True)
    X_val, y_val = prepare_baseline_xy(val_df, next_step_only=True)

    best_c = c_candidates[0]
    best_val_auc = -1.0
    best_pipeline = None
    tuning_results: list[dict[str, float]] = []

    for c_val in c_candidates:
        pipe = build_baseline_pipeline(
            c_value=c_val, random_state=Settings.RANDOM_SEED
        )
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        val_auc = float(roc_auc_score(y_val, val_probs))
        val_loss = float(log_loss(y_val, val_probs))
        tuning_results.append(
            {"C": c_val, "val_roc_auc": val_auc, "val_log_loss": val_loss}
        )
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_c = c_val
            best_pipeline = pipe

    model_path = out_dir / "baseline_logreg.joblib"
    save_baseline_model(best_pipeline, model_path)

    summary = {
        "best_C": best_c,
        "best_val_roc_auc": best_val_auc,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "tuning_results": tuning_results,
        "model_path": str(model_path),
    }
    with open(out_dir / "baseline_val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = train_baseline()
    print("=== Logistic Regression Baseline Training Complete ===")
    print(f"Best C: {res['best_C']} (Val ROC-AUC: {res['best_val_roc_auc']:.4f})")
    print(f"Saved model to: {res['model_path']}")
