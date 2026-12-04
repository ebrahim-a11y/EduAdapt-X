"""Evaluate SAKT on the held-out test set and generate 3-model comparison plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve
from tensorflow import keras

from src.config import Settings
from src.models.baseline import load_baseline_model, prepare_baseline_xy
from src.models.dkt_model import TargetSkillGather  # noqa: F401
from src.models.evaluate import compute_classification_metrics
from src.models.sakt_model import (  # noqa: F401
    CausalPaddingAttentionMask,
    PositionalEmbedding,
)
from src.models.train_dkt import load_sequence_split


def _plot_sakt_training_curves(
    history: dict[str, list[float]], figures_dir: Path
) -> None:
    epochs = range(1, len(history["loss"]) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history["loss"], marker="o", label="Train Loss")
    ax.plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    ax.set_title("SAKT Training vs Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked Binary Cross-Entropy")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "sakt_training_loss.png", dpi=150)
    plt.close(fig)

    if "auc" in history and "val_auc" in history:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(epochs, history["auc"], marker="o", label="Train ROC-AUC")
        ax.plot(epochs, history["val_auc"], marker="s", label="Val ROC-AUC")
        ax.set_title("SAKT Training vs Validation ROC-AUC")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("ROC-AUC")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "sakt_training_auc.png", dpi=150)
        plt.close(fig)


def _plot_three_model_confusion_matrices(
    y_true_lr: np.ndarray,
    y_prob_lr: np.ndarray,
    y_true_seq: np.ndarray,
    y_prob_dkt: np.ndarray,
    y_prob_sakt: np.ndarray,
    figures_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, y_t, y_p, title in [
        (axes[0], y_true_lr, y_prob_lr, "Logistic Regression"),
        (axes[1], y_true_seq, y_prob_dkt, "DKT-LSTM"),
        (axes[2], y_true_seq, y_prob_sakt, "SAKT"),
    ]:
        cm = confusion_matrix(y_t, (y_p >= 0.5).astype(int), labels=[0, 1])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{title} (Test)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(figures_dir / "test_confusion_matrices_3models.png", dpi=150)
    plt.close(fig)


def _plot_three_model_roc_curves(
    y_true_lr: np.ndarray,
    y_prob_lr: np.ndarray,
    y_true_seq: np.ndarray,
    y_prob_dkt: np.ndarray,
    y_prob_sakt: np.ndarray,
    metrics: dict[str, dict[str, Any]],
    figures_dir: Path,
) -> None:
    fpr_lr, tpr_lr, _ = roc_curve(y_true_lr, y_prob_lr)
    fpr_dkt, tpr_dkt, _ = roc_curve(y_true_seq, y_prob_dkt)
    fpr_sakt, tpr_sakt, _ = roc_curve(y_true_seq, y_prob_sakt)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        fpr_lr,
        tpr_lr,
        label=f"Logistic Regression (AUC = {metrics['logistic_regression']['roc_auc']:.4f})",
        linewidth=2,
    )
    ax.plot(
        fpr_dkt,
        tpr_dkt,
        label=f"DKT-LSTM (AUC = {metrics['dkt_lstm']['roc_auc']:.4f})",
        linewidth=2,
    )
    ax.plot(
        fpr_sakt,
        tpr_sakt,
        label=f"SAKT (AUC = {metrics['sakt']['roc_auc']:.4f})",
        linewidth=2,
    )
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess")
    ax.set_title("Test Set ROC Curves (3 Models)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "test_roc_curves_3models.png", dpi=150)
    plt.close(fig)


def _plot_three_model_comparison(
    metrics: dict[str, dict[str, Any]], figures_dir: Path
) -> None:
    metric_names = ["accuracy", "f1", "roc_auc", "log_loss"]
    labels = ["Accuracy", "F1-Score", "ROC-AUC", "Log Loss"]
    lr_vals = [metrics["logistic_regression"][m] for m in metric_names]
    dkt_vals = [metrics["dkt_lstm"][m] for m in metric_names]
    sakt_vals = [metrics["sakt"][m] for m in metric_names]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - width, lr_vals, width, label="Logistic Regression", color="#5bc0de")
    b2 = ax.bar(x, dkt_vals, width, label="DKT-LSTM", color="#337ab7")
    b3 = ax.bar(x + width, sakt_vals, width, label="SAKT", color="#5cb85c")

    ax.set_title("Test Set 3-Model Performance Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(max(lr_vals), max(dkt_vals), max(sakt_vals)) * 1.18)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison_3models.png", dpi=150)
    plt.close(fig)


def evaluate_sakt_and_compare(
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
    figures_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate SAKT on the held-out test set and update 3-model comparison."""
    proc_dir = processed_dir or Settings.PROCESSED_DATA_DIR
    m_dir = models_dir or Settings.SAVED_MODELS_DIR
    fig_dir = figures_dir or Settings.FIGURES_DIR
    rep_dir = reports_dir or Settings.REPORTS_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    with open(proc_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    num_skills = int(meta["num_skills_vocab"])

    # Load test data
    test_df = pd.read_csv(proc_dir / "test_interactions.csv")
    X_test_lr, y_test_lr = prepare_baseline_xy(test_df, next_step_only=True)
    lr_model = load_baseline_model(m_dir / "baseline_logreg.joblib")
    y_prob_lr = lr_model.predict_proba(X_test_lr)[:, 1]

    X_test_seq, y_test_seq, mask_test = load_sequence_split(
        proc_dir / "sequences_test.npz", num_skills
    )
    valid_mask = mask_test > 0.5
    y_true_seq_valid = np.squeeze(y_test_seq, axis=-1)[valid_mask].astype(int)

    dkt_model = keras.models.load_model(m_dir / "dkt_lstm.keras")
    y_prob_dkt_valid = np.squeeze(
        dkt_model.predict(X_test_seq, batch_size=Settings.BATCH_SIZE, verbose=0),
        axis=-1,
    )[valid_mask]

    sakt_model = keras.models.load_model(m_dir / "sakt.keras")
    y_prob_sakt_valid = np.squeeze(
        sakt_model.predict(X_test_seq, batch_size=Settings.BATCH_SIZE, verbose=0),
        axis=-1,
    )[valid_mask]

    metrics_lr = compute_classification_metrics(y_test_lr.to_numpy(), y_prob_lr)
    metrics_dkt = compute_classification_metrics(y_true_seq_valid, y_prob_dkt_valid)
    metrics_sakt = compute_classification_metrics(y_true_seq_valid, y_prob_sakt_valid)

    results = {
        "logistic_regression": metrics_lr,
        "dkt_lstm": metrics_dkt,
        "sakt": metrics_sakt,
    }

    with open(m_dir / "sakt_history.json", "r", encoding="utf-8") as f:
        sakt_history = json.load(f)

    _plot_sakt_training_curves(sakt_history, fig_dir)
    _plot_three_model_confusion_matrices(
        y_test_lr.to_numpy(),
        y_prob_lr,
        y_true_seq_valid,
        y_prob_dkt_valid,
        y_prob_sakt_valid,
        fig_dir,
    )
    _plot_three_model_roc_curves(
        y_test_lr.to_numpy(),
        y_prob_lr,
        y_true_seq_valid,
        y_prob_dkt_valid,
        y_prob_sakt_valid,
        results,
        fig_dir,
    )
    _plot_three_model_comparison(results, fig_dir)

    with open(rep_dir / "test_metrics_3models.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    res = evaluate_sakt_and_compare()
    print("=== 3-Model Test Set Evaluation Complete ===")
    for name, m in res.items():
        print(f"{name}: {m}")
