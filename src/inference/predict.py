"""Inference module for predicting next-question correctness using the trained DKT-LSTM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from tensorflow import keras

from src.config import Settings
from src.models.dkt_model import TargetSkillGather, encode_interactions  # noqa: F401
from src.models.sakt_model import (  # noqa: F401
    CausalPaddingAttentionMask,
    PositionalEmbedding,
)


def load_dkt_artifacts(
    models_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> tuple[keras.Model, dict[str, Any]]:
    """Load the saved DKT-LSTM model and Phase 2 metadata."""
    m_dir = models_dir or Settings.SAVED_MODELS_DIR
    p_dir = processed_dir or Settings.PROCESSED_DATA_DIR

    model = keras.models.load_model(m_dir / "dkt_lstm.keras")
    with open(p_dir / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def load_sakt_artifacts(
    models_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> tuple[keras.Model, dict[str, Any]]:
    """Load the saved SAKT model and Phase 2 metadata."""
    m_dir = models_dir or Settings.SAVED_MODELS_DIR
    p_dir = processed_dir or Settings.PROCESSED_DATA_DIR

    model = keras.models.load_model(m_dir / "sakt.keras")
    with open(p_dir / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def predict_next_correctness_sakt(
    history: list[tuple[str, int]],
    next_skill_id: str,
    model: keras.Model | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict correctness probability for next_skill_id using SAKT."""
    if model is None or metadata is None:
        model, metadata = load_sakt_artifacts()
    res = predict_next_correctness(
        history=history,
        next_skill_id=next_skill_id,
        model=model,
        metadata=metadata,
    )
    res["model_name"] = "SAKT"
    return res


def predict_next_correctness(
    history: list[tuple[str, int]],
    next_skill_id: str,
    model: keras.Model | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict correctness probability for next_skill_id given chronological (skill_id, correct) history."""
    if model is None or metadata is None:
        model, metadata = load_dkt_artifacts()

    skill_to_idx: dict[str, int] = metadata["skill_to_idx"]
    skill_id_to_name: dict[str, str] = metadata.get("skill_id_to_name", {})
    num_skills = int(metadata["num_skills_vocab"])
    max_seq_len = int(metadata["max_seq_len"])

    next_skill_str = str(next_skill_id)
    next_skill_name = skill_id_to_name.get(next_skill_str, f"Skill {next_skill_str}")
    next_skill_idx = skill_to_idx.get(next_skill_str, 0)

    if len(history) == 0:
        return {
            "next_skill_id": next_skill_str,
            "next_skill_name": next_skill_name,
            "predicted_probability": 0.5,
            "predicted_label": 1,
            "history_length": 0,
            "cold_start": True,
            "message": "Insufficient interaction history (cold start); returning neutral 0.50 prior.",
        }

    recent = history[-max_seq_len:]
    seq_len = len(recent)

    in_skills = np.zeros((1, max_seq_len), dtype=np.int32)
    in_correct = np.zeros((1, max_seq_len), dtype=np.int32)
    tgt_skills = np.zeros((1, max_seq_len), dtype=np.int32)

    for i, (sid, corr) in enumerate(recent):
        in_skills[0, i] = skill_to_idx.get(str(sid), 0)
        in_correct[0, i] = int(corr)

    # Place target skill at the final active timestep (seq_len - 1)
    tgt_skills[0, seq_len - 1] = next_skill_idx

    tokens = encode_interactions(in_skills, in_correct, num_skills=num_skills)
    preds = model.predict([tokens, tgt_skills], verbose=0)
    prob = float(np.clip(preds[0, seq_len - 1, 0], 0.0, 1.0))

    return {
        "next_skill_id": next_skill_str,
        "next_skill_name": next_skill_name,
        "predicted_probability": round(prob, 4),
        "predicted_label": int(prob >= 0.5),
        "history_length": len(history),
        "cold_start": False,
        "message": (
            f"Predicted {prob * 100:.1f}% probability of answering '{next_skill_name}' correctly."
        ),
    }


if __name__ == "__main__":
    loaded_model, loaded_meta = load_dkt_artifacts()
    sample_skills = list(loaded_meta["skill_to_idx"].keys())[:2]
    sample_history = [
        (sample_skills[0], 1),
        (sample_skills[0], 1),
        (sample_skills[1], 0),
    ]
    result = predict_next_correctness(
        history=sample_history,
        next_skill_id=sample_skills[1],
        model=loaded_model,
        metadata=loaded_meta,
    )
    print("=== DKT Inference Example ===")
    for k, v in result.items():
        print(f"  {k}: {v}")

    sakt_model, _ = load_sakt_artifacts()
    sakt_result = predict_next_correctness_sakt(
        history=sample_history,
        next_skill_id=sample_skills[1],
        model=sakt_model,
        metadata=loaded_meta,
    )
    print("=== SAKT Inference Example ===")
    for k, v in sakt_result.items():
        print(f"  {k}: {v}")
