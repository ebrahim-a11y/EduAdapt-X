"""Evaluate trained Baseline and DKT models on the held-out test set and generate plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tensorflow import keras

from src.config import Settings
from src.models.baseline import load_baseline_model, prepare_baseline_xy
from src.models.dkt_model import TargetSkillGather  # noqa: F401 - registers custom layer
from src.models.train_dkt import load_sequence_split


def compute_classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float | None]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, and Log Loss safely."""
    y_true_int = np.asarray(y_true, dtype=int)
    y_prob_clipped = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob_clipped >= threshold).astype(int)

    roc_auc: float | None = None
    if len(np.unique(y_true_int)) > 1:
        roc_auc = float(roc_auc_score(y_true_int, y_prob_clipped))

    return {
        "accuracy": float(accuracy_score(y_true_int, y_pred)),
        "precision": float(precision_score(y_true_int, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_int, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_int, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "log_loss": float(log_loss(y_true_int, y_prob_clipped, labels=[0, 1])),
        "n_samples": int(len(y_true_int)),
    }


def _plot_training_curves(history: dict[str, list[float]], figures_dir: Path) -> None:
    epochs = range(1, len(history["loss"]) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history["loss"], marker="o", label="Train Loss")
    ax.plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    ax.set_title("DKT-LSTM Training vs Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked Binary Cross-Entropy")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "dkt_training_loss.png", dpi=150)
    plt.close(fig)

    if "auc" in history and "val_auc" in history:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(epochs, history["auc"], marker="o", label="Train ROC-AUC")
        ax.plot(epochs, history["val_auc"], marker="s", label="Val ROC-AUC")
        ax.set_title("DKT-LSTM Training vs Validation ROC-AUC")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("ROC-AUC")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "dkt_training_auc.png", dpi=150)
        plt.close(fig)


def _plot_confusion_matrices(
    y_true_lr: np.ndarray,
    y_prob_lr: np.ndarray,
    y_true_dkt: np.ndarray,
    y_prob_dkt: np.ndarray,
    figures_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, y_t, y_p, title in [
        (axes[0], y_true_lr, y_prob_lr, "Logistic Regression (Test)"),
        (axes[1], y_true_dkt, y_prob_dkt, "DKT-LSTM (Test)"),
    ]:
        cm = confusion_matrix(y_t, (y_p >= 0.5).astype(int), labels=[0, 1])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(figures_dir / "test_confusion_matrices.png", dpi=150)
    plt.close(fig)


def _plot_roc_curves(
    y_true_lr: np.ndarray,
    y_prob_lr: np.ndarray,
    y_true_dkt: np.ndarray,
    y_prob_dkt: np.ndarray,
    auc_lr: float,
    auc_dkt: float,
    figures_dir: Path,
) -> None:
    fpr_lr, tpr_lr, _ = roc_curve(y_true_lr, y_prob_lr)
    fpr_dkt, tpr_dkt, _ = roc_curve(y_true_dkt, y_prob_dkt)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {auc_lr:.4f})", linewidth=2)
    ax.plot(fpr_dkt, tpr_dkt, label=f"DKT-LSTM (AUC = {auc_dkt:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess")
    ax.set_title("Test Set ROC Curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "test_roc_curves.png", dpi=150)
    plt.close(fig)


def _plot_model_comparison(
    metrics_lr: dict[str, Any], metrics_dkt: dict[str, Any], figures_dir: Path
) -> None:
    metric_names = ["accuracy", "f1", "roc_auc", "log_loss"]
    labels = ["Accuracy", "F1-Score", "ROC-AUC", "Log Loss"]
    lr_vals = [metrics_lr[m] for m in metric_names]
    dkt_vals = [metrics_dkt[m] for m in metric_names]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar(x - width / 2, lr_vals, width, label="Logistic Regression", color="#5bc0de")
    b2 = ax.bar(x + width / 2, dkt_vals, width, label="DKT-LSTM", color="#337ab7")
    ax.set_title("Test Set Model Performance Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(max(lr_vals), max(dkt_vals)) * 1.18)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=150)
    plt.close(fig)


def evaluate_all(
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
    figures_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate Baseline and DKT on the held-out test set and save metrics & plots."""
    proc_dir = processed_dir or Settings.PROCESSED_DATA_DIR
    m_dir = models_dir or Settings.SAVED_MODELS_DIR
    fig_dir = figures_dir or Settings.FIGURES_DIR
    rep_dir = reports_dir or Settings.REPORTS_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    with open(proc_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    num_skills = int(meta["num_skills_vocab"])

    # 1. Baseline evaluation on test set (next-step interactions: prior_attempts > 0)
    test_df = pd.read_csv(proc_dir / "test_interactions.csv")
    X_test_lr, y_test_lr = prepare_baseline_xy(test_df, next_step_only=True)
    lr_model = load_baseline_model(m_dir / "baseline_logreg.joblib")
    y_prob_lr = lr_model.predict_proba(X_test_lr)[:, 1]
    metrics_lr = compute_classification_metrics(y_test_lr.to_numpy(), y_prob_lr)

    # 2. DKT evaluation on masked test sequences
    X_test_dkt, y_test_dkt, mask_test = load_sequence_split(
        proc_dir / "sequences_test.npz", num_skills
    )
    dkt_model = keras.models.load_model(m_dir / "dkt_lstm.keras")
    y_pred_dkt_seq = np.squeeze(
        dkt_model.predict(X_test_dkt, batch_size=Settings.BATCH_SIZE, verbose=0),
        axis=-1,
    )

    valid_mask = mask_test > 0.5
    y_true_dkt_valid = np.squeeze(y_test_dkt, axis=-1)[valid_mask].astype(int)
    y_prob_dkt_valid = y_pred_dkt_seq[valid_mask]
    metrics_dkt = compute_classification_metrics(y_true_dkt_valid, y_prob_dkt_valid)

    # 3. Generate figures
    with open(m_dir / "dkt_history.json", "r", encoding="utf-8") as f:
        history = json.load(f)
    _plot_training_curves(history, fig_dir)
    _plot_confusion_matrices(
        y_test_lr.to_numpy(), y_prob_lr, y_true_dkt_valid, y_prob_dkt_valid, fig_dir
    )
    _plot_roc_curves(
        y_test_lr.to_numpy(),
        y_prob_lr,
        y_true_dkt_valid,
        y_prob_dkt_valid,
        metrics_lr["roc_auc"] or 0.0,
        metrics_dkt["roc_auc"] or 0.0,
        fig_dir,
    )
    _plot_model_comparison(metrics_lr, metrics_dkt, fig_dir)

    results = {
        "logistic_regression": metrics_lr,
        "dkt_lstm": metrics_dkt,
    }
    with open(rep_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    res = evaluate_all()
    print("=== Test Set Evaluation Complete ===")
    for name, m in res.items():
        print(f"{name}: {m}")
