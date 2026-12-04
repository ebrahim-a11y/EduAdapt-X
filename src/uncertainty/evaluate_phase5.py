"""Evaluate Phase 5: Temperature Scaling, MC Dropout Uncertainty, and Integrated Gradients."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras

from src.config import Settings
from src.explainability.integrated_gradients import compute_integrated_gradients
from src.models.dkt_model import TargetSkillGather  # noqa: F401
from src.models.train_dkt import load_sequence_split
from src.uncertainty.calibration import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    fit_temperature,
    probs_to_logits,
    save_temperature_config,
)
from src.uncertainty.mc_dropout import mc_dropout_predict


def _plot_reliability_diagram(
    y_true: np.ndarray,
    prob_raw: np.ndarray,
    prob_cal: np.ndarray,
    figures_dir: Path,
    n_bins: int = 10,
) -> None:
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    def _bin_stats(probs: np.ndarray):
        confs, accs = [], []
        for i in range(n_bins):
            in_bin = (
                (probs >= bin_edges[i]) & (probs <= bin_edges[i + 1])
                if i == n_bins - 1
                else (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
            )
            if np.sum(in_bin) > 0:
                confs.append(float(np.mean(probs[in_bin])))
                accs.append(float(np.mean(y_true[in_bin])))
        return confs, accs

    c_raw, a_raw = _bin_stats(prob_raw)
    c_cal, a_cal = _bin_stats(prob_cal)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(c_raw, a_raw, marker="o", label="Original DKT-LSTM")
    ax.plot(c_cal, a_cal, marker="s", label="Temperature-Scaled DKT-LSTM")
    ax.set_title("Reliability Diagram (Test Set)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "phase5_reliability_diagram.png", dpi=150)
    plt.close(fig)


def _plot_calibration_comparison(
    raw_metrics: dict[str, float],
    cal_metrics: dict[str, float],
    figures_dir: Path,
) -> None:
    keys = ["log_loss", "brier_score", "ece"]
    labels = ["Log Loss", "Brier Score", "ECE"]
    raw_vals = [raw_metrics[k] for k in keys]
    cal_vals = [cal_metrics[k] for k in keys]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    b1 = ax.bar(x - width / 2, raw_vals, width, label="Original DKT-LSTM", color="#5bc0de")
    b2 = ax.bar(x + width / 2, cal_vals, width, label="Temperature-Scaled", color="#5cb85c")
    ax.set_title("Calibration Metrics Comparison (Test Set, Lower is Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(max(raw_vals), max(cal_vals)) * 1.2)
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
    fig.savefig(figures_dir / "phase5_calibration_comparison.png", dpi=150)
    plt.close(fig)


def _plot_mc_uncertainty(
    std_valid: np.ndarray, ent_valid: np.ndarray, figures_dir: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.hist(std_valid, bins=35, color="#337ab7", edgecolor="white")
    ax1.set_title("MC Dropout Std. Dev. (Test Set)")
    ax1.set_xlabel("Prediction Std. Dev.")
    ax1.set_ylabel("Count")

    ax2.hist(ent_valid, bins=35, color="#f0ad4e", edgecolor="white")
    ax2.set_title("MC Predictive Entropy (Test Set)")
    ax2.set_xlabel("Entropy (nats)")
    ax2.set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(figures_dir / "phase5_mc_uncertainty_dist.png", dpi=150)
    plt.close(fig)


def _plot_integrated_gradients(ig_res: dict[str, Any], figures_dir: Path) -> None:
    top = ig_res["top_contributions"][:10][::-1]
    labels = [
        f"t={d['position']} | {d['skill_name'][:18]} ({'✓' if d['correct'] == 1 else '✗'})"
        for d in top
    ]
    vals = [d["attribution"] for d in top]
    colors = ["#5cb85c" if v >= 0 else "#d9534f" for v in vals]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.barh(labels, vals, color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_title("Integrated Gradients: Top Historical Contributions (Example Student)")
    ax.set_xlabel("Attribution Score (Model Sensitivity)")
    fig.tight_layout()
    fig.savefig(figures_dir / "phase5_integrated_gradients.png", dpi=150)
    plt.close(fig)


def run_phase5_evaluation(
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
    figures_dir: Path | None = None,
    reports_dir: Path | None = None,
    n_mc_passes: int = 30,
) -> dict[str, Any]:
    """Fit temperature on val, evaluate calibration & MC Dropout on test, and run IG example."""
    proc_dir = processed_dir or Settings.PROCESSED_DATA_DIR
    m_dir = models_dir or Settings.SAVED_MODELS_DIR
    fig_dir = figures_dir or Settings.FIGURES_DIR
    rep_dir = reports_dir or Settings.REPORTS_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    with open(proc_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    num_skills = int(meta["num_skills_vocab"])

    dkt_model = keras.models.load_model(m_dir / "dkt_lstm.keras")

    # 1. Fit Temperature Scaling on VALIDATION set ONLY
    X_val, y_val, w_val = load_sequence_split(proc_dir / "sequences_val.npz", num_skills)
    val_probs = np.squeeze(
        dkt_model.predict(X_val, batch_size=Settings.BATCH_SIZE, verbose=0), axis=-1
    )
    val_logits = probs_to_logits(val_probs)
    val_valid = w_val > 0.5
    if not np.any(val_valid):
        raise ValueError("Validation split has no valid (unmasked) targets.")
    y_val_valid = np.squeeze(y_val, axis=-1)[val_valid].astype(int)
    val_probs_valid = val_probs[val_valid]

    temperature = fit_temperature(
        val_logits, np.squeeze(y_val, axis=-1), val_mask=w_val
    )
    val_cal_probs_valid = apply_temperature_scaling(
        val_logits[val_valid], temperature
    )
    val_metrics_before = compute_calibration_metrics(y_val_valid, val_probs_valid)
    val_metrics_after = compute_calibration_metrics(y_val_valid, val_cal_probs_valid)
    save_temperature_config(
        temperature, val_metrics_before, val_metrics_after, m_dir / "dkt_temperature.json"
    )

    # 2. Evaluate Calibration on TEST set
    X_test, y_test, w_test = load_sequence_split(proc_dir / "sequences_test.npz", num_skills)
    test_probs = np.squeeze(
        dkt_model.predict(X_test, batch_size=Settings.BATCH_SIZE, verbose=0), axis=-1
    )
    test_logits = probs_to_logits(test_probs)
    test_valid = w_test > 0.5
    if not np.any(test_valid):
        raise ValueError("Test split has no valid (unmasked) targets.")
    y_test_valid = np.squeeze(y_test, axis=-1)[test_valid].astype(int)
    test_probs_raw = test_probs[test_valid]
    test_probs_cal = apply_temperature_scaling(test_logits[test_valid], temperature)

    test_cal_before = compute_calibration_metrics(y_test_valid, test_probs_raw)
    test_cal_after = compute_calibration_metrics(y_test_valid, test_probs_cal)

    # 3. Monte Carlo Dropout on TEST set
    mc_res = mc_dropout_predict(
        dkt_model, X_test[0], X_test[1], n_passes=n_mc_passes, batch_size=64, seed=42
    )
    std_valid = mc_res["std_prob"][test_valid]
    ent_valid = mc_res["predictive_entropy"][test_valid]
    mi_valid = mc_res["mutual_information"][test_valid]
    if std_valid.size == 0 or not np.all(np.isfinite(std_valid)):
        raise ValueError("MC Dropout produced empty or non-finite uncertainty estimates.")

    mc_summary = {
        "n_passes": n_mc_passes,
        "n_test_targets": int(len(std_valid)),
        "mean_std_prob": float(np.mean(std_valid)),
        "max_std_prob": float(np.max(std_valid)),
        "mean_predictive_entropy": float(np.mean(ent_valid)),
        "mean_mutual_information": float(np.mean(mi_valid)),
    }

    # 4. Integrated Gradients on an example test sequence
    seq_lens = np.sum(w_test, axis=1).astype(int)
    eligible = np.where(seq_lens >= 10)[0]
    if eligible.size > 0:
        ex_idx = int(eligible[0])
        ex_step = min(int(seq_lens[ex_idx]) - 1, 15)
        ig_res = compute_integrated_gradients(
            model=dkt_model,
            interaction_tokens=X_test[0][ex_idx : ex_idx + 1],
            target_skills=X_test[1][ex_idx : ex_idx + 1],
            target_step=ex_step,
            n_steps=50,
            metadata=meta,
        )
        _plot_integrated_gradients(ig_res, fig_dir)
        ig_example = {
            "sequence_index": ex_idx,
            "target_step": ex_step,
            "prediction_actual": ig_res["prediction_actual"],
            "prediction_baseline": ig_res["prediction_baseline"],
            "completeness_error": ig_res["completeness_error"],
            "top_5_contributions": ig_res["top_contributions"][:5],
        }
    else:
        ig_example = None

    # 5. Generate plots
    _plot_reliability_diagram(y_test_valid, test_probs_raw, test_probs_cal, fig_dir)
    _plot_calibration_comparison(test_cal_before, test_cal_after, fig_dir)
    _plot_mc_uncertainty(std_valid, ent_valid, fig_dir)

    results = {
        "temperature": temperature,
        "val_samples": int(len(y_val_valid)),
        "test_samples": int(len(y_test_valid)),
        "val_calibration_before": val_metrics_before,
        "val_calibration_after": val_metrics_after,
        "test_calibration_before": test_cal_before,
        "test_calibration_after": test_cal_after,
        "mc_dropout": mc_summary,
        "ig_example": ig_example,
    }
    with open(rep_dir / "phase5_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    res = run_phase5_evaluation()
    print("=== Phase 5 Evaluation Complete ===")
    print(f"Fitted Temperature (Val): {res['temperature']:.4f}")
    print(f"Test Calibration Before: {res['test_calibration_before']}")
    print(f"Test Calibration After:  {res['test_calibration_after']}")
    print(f"MC Dropout Summary:      {res['mc_dropout']}")
    print(f"IG Completeness Error:   {res['ig_example']['completeness_error']:.6f}")
