"""Temperature scaling probability calibration and calibration metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import warnings

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss, log_loss

from src.config import Settings

TEMP_LOWER_BOUND = 0.05
TEMP_UPPER_BOUND = 10.0


def _validate_binary_targets(y_true: np.ndarray) -> np.ndarray:
    """Validate that targets are finite and contain only binary values (0 or 1)."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    if y_arr.size == 0:
        raise ValueError("Targets array must not be empty.")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("Targets contain NaN or infinite values.")
    if not np.all((y_arr == 0.0) | (y_arr == 1.0)):
        raise ValueError("Targets must contain only binary values (0 or 1).")
    return y_arr


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    """Convert sigmoid probabilities to logits safely."""
    p_arr = np.asarray(probs, dtype=np.float64)
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("Probabilities contain NaN or infinite values.")
    p = np.clip(p_arr, 1e-7, 1.0 - 1e-7)
    return np.log(p / (1.0 - p))


def apply_temperature_scaling(
    logits: np.ndarray, temperature: float
) -> np.ndarray:
    """Apply positive scalar temperature scaling to logits and return probabilities."""
    if isinstance(temperature, bool) or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be a finite, strictly positive scalar.")
    logits_arr = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(logits_arr)):
        raise ValueError("Logits contain NaN or infinite values.")
    scaled = np.clip(logits_arr / float(temperature), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-scaled))


def fit_temperature(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    val_mask: np.ndarray | None = None,
) -> float:
    """Fit scalar temperature on validation logits only by minimizing log loss."""
    logits_arr = np.asarray(val_logits, dtype=np.float64)
    targets_arr = np.asarray(val_targets, dtype=np.float64)

    if logits_arr.shape != targets_arr.shape:
        raise ValueError(
            f"Shape mismatch: val_logits {logits_arr.shape} != val_targets {targets_arr.shape}."
        )

    if val_mask is not None:
        mask_arr = np.asarray(val_mask, dtype=np.float64)
        if mask_arr.shape != logits_arr.shape:
            raise ValueError(
                f"Shape mismatch: val_mask {mask_arr.shape} != val_logits {logits_arr.shape}."
            )
        if not np.all(np.isfinite(mask_arr)):
            raise ValueError("val_mask contains NaN or infinite values.")
        valid = mask_arr > 0.5
        logits_v = logits_arr[valid]
        targets_v = targets_arr[valid]
    else:
        logits_v = logits_arr.ravel()
        targets_v = targets_arr.ravel()

    if logits_v.size == 0:
        raise ValueError("No valid validation targets remain after applying mask.")
    if not np.all(np.isfinite(logits_v)):
        raise ValueError("Validation logits contain NaN or infinite values.")
    targets_v = _validate_binary_targets(targets_v)

    def _objective(temp: float) -> float:
        probs = apply_temperature_scaling(logits_v, temp)
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        return float(
            -np.mean(targets_v * np.log(probs) + (1.0 - targets_v) * np.log(1.0 - probs))
        )

    res = minimize_scalar(
        _objective, bounds=(TEMP_LOWER_BOUND, TEMP_UPPER_BOUND), method="bounded"
    )
    temp_opt = float(res.x)
    if not np.isfinite(temp_opt) or temp_opt <= 0.0:
        raise ValueError(f"Temperature optimization returned invalid value: {temp_opt}")

    if temp_opt <= TEMP_LOWER_BOUND * 1.1 or temp_opt >= TEMP_UPPER_BOUND * 0.99:
        warnings.warn(
            f"Fitted temperature {temp_opt:.4f} is near optimization boundary "
            f"[{TEMP_LOWER_BOUND}, {TEMP_UPPER_BOUND}].",
            UserWarning,
            stacklevel=2,
        )

    return temp_opt


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")

    y_t = _validate_binary_targets(np.asarray(y_true).ravel())
    y_p = np.asarray(y_prob, dtype=np.float64).ravel()
    if y_t.shape != y_p.shape:
        raise ValueError(
            f"Length mismatch: y_true ({len(y_t)}) != y_prob ({len(y_p)})."
        )
    if not np.all(np.isfinite(y_p)):
        raise ValueError("Probabilities contain NaN or infinite values.")

    y_p = np.clip(y_p, 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            in_bin = (y_p >= low) & (y_p <= high)
        else:
            in_bin = (y_p >= low) & (y_p < high)
        count = int(np.sum(in_bin))
        if count > 0:
            acc_bin = float(np.mean(y_t[in_bin]))
            conf_bin = float(np.mean(y_p[in_bin]))
            ece += (count / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_calibration_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> dict[str, float]:
    """Compute Log Loss, Brier Score, and Expected Calibration Error (ECE)."""
    ece = compute_ece(y_true, y_prob, n_bins=n_bins)
    y_t = np.asarray(y_true, dtype=int).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7)
    return {
        "log_loss": float(log_loss(y_t, y_p, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_t, y_p)),
        "ece": ece,
    }


def save_temperature_config(
    temperature: float,
    val_metrics_before: dict[str, float],
    val_metrics_after: dict[str, float],
    path: Path | None = None,
) -> Path:
    """Save fitted temperature and validation calibration summary."""
    if isinstance(temperature, bool) or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be a finite, strictly positive scalar.")
    out_path = path or (Settings.SAVED_MODELS_DIR / "dkt_temperature.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "temperature": float(temperature),
        "fitted_on": "validation_split_only",
        "val_metrics_before": val_metrics_before,
        "val_metrics_after": val_metrics_after,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


def load_temperature_config(path: Path | None = None) -> float:
    """Load saved scalar temperature from disk."""
    in_path = path or (Settings.SAVED_MODELS_DIR / "dkt_temperature.json")
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    temp = float(data["temperature"])
    if not np.isfinite(temp) or temp <= 0:
        raise ValueError(f"Loaded invalid temperature {temp} from {in_path}")
    return temp
