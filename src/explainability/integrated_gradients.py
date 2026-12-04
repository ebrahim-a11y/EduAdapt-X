"""Integrated Gradients explainability for DKT-LSTM."""

from __future__ import annotations

from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow import keras


def compute_integrated_gradients(
    model: keras.Model,
    interaction_tokens: np.ndarray,
    target_skills: np.ndarray,
    target_step: int,
    n_steps: int = 50,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Integrated Gradients attributions w.r.t. continuous interaction embeddings."""
    if interaction_tokens.shape[0] != 1:
        raise ValueError("Integrated Gradients expects a single sequence (batch_size=1).")
    if not (0 <= target_step < interaction_tokens.shape[1]):
        raise ValueError(f"target_step {target_step} out of bounds.")

    emb_layer = model.get_layer("interaction_embedding")
    lstm_layer = model.get_layer("dkt_lstm")
    dense_layer = model.get_layer("skill_probs")
    gather_layer = model.get_layer("target_skill_prob")

    tokens_tf = tf.convert_to_tensor(interaction_tokens, dtype=tf.int32)
    tgt_tf = tf.convert_to_tensor(target_skills, dtype=tf.int32)

    input_emb = emb_layer(tokens_tf)  # (1, T, D)
    baseline_emb = tf.zeros_like(input_emb)
    delta_emb = input_emb - baseline_emb

    def _forward_from_emb(emb: tf.Tensor) -> tf.Tensor:
        lstm_out = lstm_layer(emb, training=False)
        probs = dense_layer(lstm_out)
        gathered = gather_layer([probs, tgt_tf])
        return gathered[0, target_step, 0]

    alphas = tf.linspace(0.0, 1.0, n_steps + 1)
    grads_list = []
    for alpha in alphas:
        interp_emb = baseline_emb + alpha * delta_emb
        with tf.GradientTape() as tape:
            tape.watch(interp_emb)
            pred = _forward_from_emb(interp_emb)
        grad = tape.gradient(pred, interp_emb)
        grads_list.append(grad[0])  # (T, D)

    grads_stack = tf.stack(grads_list, axis=0)  # (n_steps+1, T, D)
    avg_grads = tf.reduce_mean(
        (grads_stack[:-1] + grads_stack[1:]) / 2.0, axis=0
    )  # (T, D)
    attributions_emb = delta_emb[0] * avg_grads  # (T, D)
    step_attributions = tf.reduce_sum(attributions_emb, axis=-1).numpy()  # (T,)

    # Completeness check before masking
    pred_actual = float(_forward_from_emb(input_emb).numpy())
    pred_baseline = float(_forward_from_emb(baseline_emb).numpy())
    completeness_diff = abs(float(np.sum(step_attributions)) - (pred_actual - pred_baseline))

    # Zero out padded positions and future positions (> target_step)
    valid_mask = (interaction_tokens[0] > 0) & (
        np.arange(interaction_tokens.shape[1]) <= target_step
    )
    masked_attributions = np.where(valid_mask, step_attributions, 0.0)

    # Map tokens back to (skill_id, skill_name, correct)
    explanations: list[dict[str, Any]] = []
    if metadata is not None:
        num_skills = int(metadata["num_skills_vocab"])
        idx_to_skill: dict[str, str] = metadata.get("idx_to_skill", {})
        skill_id_to_name: dict[str, str] = metadata.get("skill_id_to_name", {})
        for pos in range(target_step + 1):
            tok = int(interaction_tokens[0, pos])
            if tok == 0:
                continue
            correct = 1 if tok > num_skills else 0
            skill_idx = tok - num_skills if correct == 1 else tok
            skill_id = idx_to_skill.get(str(skill_idx), str(skill_idx))
            skill_name = skill_id_to_name.get(skill_id, f"Skill {skill_id}")
            explanations.append(
                {
                    "position": pos,
                    "skill_id": skill_id,
                    "skill_name": skill_name,
                    "correct": correct,
                    "attribution": float(masked_attributions[pos]),
                }
            )
    else:
        for pos in range(target_step + 1):
            if interaction_tokens[0, pos] > 0:
                explanations.append(
                    {
                        "position": pos,
                        "token": int(interaction_tokens[0, pos]),
                        "attribution": float(masked_attributions[pos]),
                    }
                )

    explanations_sorted = sorted(
        explanations, key=lambda d: abs(d["attribution"]), reverse=True
    )

    return {
        "target_step": target_step,
        "prediction_actual": pred_actual,
        "prediction_baseline": pred_baseline,
        "completeness_error": completeness_diff,
        "attributions": masked_attributions,
        "top_contributions": explanations_sorted,
        "note": "Attributions reflect model sensitivity to historical interactions, not causal proof.",
    }
