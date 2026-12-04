"""Automated tests for Phase 3 baseline, DKT-LSTM, masking, saving/loading, evaluation, and inference."""

import json
import numpy as np
import pandas as pd

from src.models.baseline import (
    build_baseline_pipeline,
    load_baseline_model,
    prepare_baseline_xy,
    save_baseline_model,
)
from src.models.dkt_model import (
    build_dkt_model,
    encode_interactions,
    masked_binary_crossentropy,
)
from src.models.evaluate import compute_classification_metrics
from src.inference.predict import predict_next_correctness


def test_baseline_init_train_save_load(tmp_path):
    df = pd.DataFrame({
        "skill_idx": [1, 2, 1, 2, 1, 2, 1, 2],
        "prior_attempts": [0, 1, 2, 3, 1, 2, 3, 4],
        "prior_correct_rate": [0.5, 1.0, 0.5, 0.67, 0.0, 0.5, 0.67, 0.75],
        "prior_skill_attempts": [0, 0, 1, 1, 0, 1, 2, 2],
        "prior_skill_correct_rate": [0.5, 0.5, 1.0, 0.0, 0.5, 1.0, 1.0, 0.5],
        "correct": [1, 0, 1, 1, 0, 1, 1, 0],
    })
    X, y = prepare_baseline_xy(df, next_step_only=True)
    assert len(X) == 7  # prior_attempts == 0 excluded

    pipe = build_baseline_pipeline(c_value=1.0, random_state=42)
    pipe.fit(X, y)
    probs = pipe.predict_proba(X)[:, 1]
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    save_path = tmp_path / "baseline.joblib"
    save_baseline_model(pipe, save_path)
    loaded = load_baseline_model(save_path)
    np.testing.assert_allclose(probs, loaded.predict_proba(X)[:, 1])


def test_dkt_model_shapes_and_output_range():
    num_skills = 10
    seq_len = 8
    model = build_dkt_model(
        num_skills=num_skills,
        max_seq_len=seq_len,
        embedding_dim=16,
        lstm_units=16,
    )
    in_skills = np.array([[1, 2, 3, 0, 0, 0, 0, 0]], dtype=np.int32)
    in_correct = np.array([[1, 0, 1, 0, 0, 0, 0, 0]], dtype=np.int32)
    tgt_skills = np.array([[2, 3, 4, 0, 0, 0, 0, 0]], dtype=np.int32)

    tokens = encode_interactions(in_skills, in_correct, num_skills=num_skills)
    assert tokens.shape == (1, seq_len)
    assert tokens[0, 3] == 0  # padding stays 0

    preds = model.predict([tokens, tgt_skills], verbose=0)
    assert preds.shape == (1, seq_len, 1)
    assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_padding_mask_excludes_padded_positions_from_loss():
    y_true = np.array([[1.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    y_pred_a = np.array([[0.8, 0.2, 0.9, 0.99]], dtype=np.float32)
    y_pred_b = np.array([[0.8, 0.2, 0.1, 0.01]], dtype=np.float32)
    mask = np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float32)

    loss_a = masked_binary_crossentropy(y_true, y_pred_a, mask)
    loss_b = masked_binary_crossentropy(y_true, y_pred_b, mask)
    assert np.isclose(loss_a, loss_b, atol=1e-6)


def test_dkt_save_load_and_inference(tmp_path):
    from tensorflow import keras
    from src.models.dkt_model import TargetSkillGather  # noqa: F401

    num_skills = 5
    seq_len = 6
    model = build_dkt_model(
        num_skills=num_skills,
        max_seq_len=seq_len,
        embedding_dim=8,
        lstm_units=8,
    )
    model_path = tmp_path / "dkt_test.keras"
    model.save(model_path)
    loaded = keras.models.load_model(model_path)

    metadata = {
        "num_skills_vocab": num_skills,
        "max_seq_len": seq_len,
        "skill_to_idx": {"1": 1, "2": 2, "3": 3},
        "skill_id_to_name": {"1": "Skill A", "2": "Skill B", "3": "Skill C"},
    }

    res = predict_next_correctness(
        history=[("1", 1), ("2", 0)],
        next_skill_id="3",
        model=loaded,
        metadata=metadata,
    )
    assert 0.0 <= res["predicted_probability"] <= 1.0
    assert res["cold_start"] is False
    assert res["next_skill_name"] == "Skill C"

    cold = predict_next_correctness(
        history=[],
        next_skill_id="1",
        model=loaded,
        metadata=metadata,
    )
    assert cold["cold_start"] is True
    assert cold["predicted_probability"] == 0.5


def test_evaluation_metrics_calculation():
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.4, 0.8])
    metrics = compute_classification_metrics(y_true, y_prob)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["log_loss"] < 0.3

    single_class = compute_classification_metrics(np.array([1, 1]), np.array([0.8, 0.7]))
    assert single_class["roc_auc"] is None
