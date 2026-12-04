"""Monte Carlo Dropout uncertainty estimation for DKT-LSTM."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras


def _binary_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute numerically stable binary entropy H(p) in nats."""
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def mc_dropout_predict(
    model: keras.Model,
    interaction_tokens: np.ndarray,
    target_skills: np.ndarray,
    n_passes: int = 30,
    batch_size: int = 64,
    seed: int | None = 42,
) -> dict[str, np.ndarray]:
    """Run stochastic forward passes with dropout active (training=True) without updating weights.

    Note: When `seed` is provided, `tf.keras.utils.set_random_seed(seed)` is called for
    reproducible stochastic dropout passes; pass `seed=None` to leave global RNG untouched.
    """
    if isinstance(n_passes, bool) or not isinstance(n_passes, int) or n_passes < 2:
        raise ValueError("n_passes must be an integer >= 2 to estimate uncertainty.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    tokens_arr = np.asarray(interaction_tokens)
    targets_arr = np.asarray(target_skills)
    if tokens_arr.ndim != 2 or targets_arr.ndim != 2:
        raise ValueError("interaction_tokens and target_skills must be 2D arrays (batch, seq_len).")
    if tokens_arr.shape != targets_arr.shape:
        raise ValueError(
            f"Shape mismatch: interaction_tokens {tokens_arr.shape} != target_skills {targets_arr.shape}."
        )
    if tokens_arr.shape[0] == 0 or tokens_arr.shape[1] == 0:
        raise ValueError("Input arrays must be non-empty.")

    if seed is not None:
        tf.keras.utils.set_random_seed(seed)

    n_samples, seq_len = tokens_arr.shape
    all_passes = np.zeros((n_passes, n_samples, seq_len), dtype=np.float32)

    for p_idx in range(n_passes):
        pass_preds = []
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            out = model(
                [tokens_arr[start:end], targets_arr[start:end]],
                training=True,
            )
            pass_preds.append(np.squeeze(out.numpy(), axis=-1))
        all_passes[p_idx] = np.concatenate(pass_preds, axis=0)

    mean_prob = np.mean(all_passes, axis=0)
    std_prob = np.std(all_passes, axis=0)
    predictive_entropy = _binary_entropy(mean_prob)
    mean_entropy = np.mean(_binary_entropy(all_passes), axis=0)
    mutual_information = np.maximum(predictive_entropy - mean_entropy, 0.0)

    return {
        "mean_prob": mean_prob,
        "std_prob": std_prob,
        "predictive_entropy": predictive_entropy,
        "mean_entropy": mean_entropy,
        "mutual_information": mutual_information,
        "all_passes": all_passes,
    }
