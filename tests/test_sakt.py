"""Automated tests for Phase 4 SAKT architecture, causal/padding masking, leakage prevention, and inference."""

import numpy as np
from tensorflow import keras

from src.inference.predict import predict_next_correctness_sakt
from src.models.dkt_model import encode_interactions, masked_binary_crossentropy
from src.models.sakt_model import (
    CausalPaddingAttentionMask,
    PositionalEmbedding,  # noqa: F401
    build_sakt_model,
)


def test_sakt_model_shapes_and_output_range():
    num_skills = 10
    seq_len = 8
    model = build_sakt_model(
        num_skills=num_skills,
        max_seq_len=seq_len,
        d_model=16,
        num_heads=2,
        dropout_rate=0.0,
    )
    in_skills = np.array([[1, 2, 3, 4, 0, 0, 0, 0]], dtype=np.int32)
    in_correct = np.array([[1, 0, 1, 0, 0, 0, 0, 0]], dtype=np.int32)
    tgt_skills = np.array([[2, 3, 4, 5, 0, 0, 0, 0]], dtype=np.int32)

    tokens = encode_interactions(in_skills, in_correct, num_skills=num_skills)
    preds = model.predict([tokens, tgt_skills], verbose=0)
    assert preds.shape == (1, seq_len, 1)
    assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_causal_and_padding_mask_matrix():
    layer = CausalPaddingAttentionMask()
    tokens = np.array([[5, 12, 0, 0]], dtype=np.int32)
    mask = layer(tokens).numpy()[0]  # (4, 4)

    # Row 0 (t=0): can attend only to key 0
    assert mask[0].tolist() == [True, False, False, False]
    # Row 1 (t=1): can attend to keys 0, 1
    assert mask[1].tolist() == [True, True, False, False]
    # Row 2 (t=2): key 2 is padding (0), so only keys 0, 1 are accessible
    assert mask[2].tolist() == [True, True, False, False]
    # Row 3 (t=3): keys 2, 3 are padding (0), so only keys 0, 1 are accessible
    assert mask[3].tolist() == [True, True, False, False]


def test_no_future_information_leakage():
    """Changing future interaction tokens (t > t0) must not alter predictions at t <= t0."""
    num_skills = 10
    seq_len = 6
    model = build_sakt_model(
        num_skills=num_skills,
        max_seq_len=seq_len,
        d_model=16,
        num_heads=2,
        dropout_rate=0.0,
    )

    tokens_a = np.array([[1, 12, 3, 14, 5, 16]], dtype=np.int32)
    tokens_b = np.array([[1, 12, 3, 19, 8, 11]], dtype=np.int32)  # changed at t >= 3
    tgt_skills = np.array([[2, 3, 4, 5, 6, 7]], dtype=np.int32)

    preds_a = model.predict([tokens_a, tgt_skills], verbose=0)[0, :, 0]
    preds_b = model.predict([tokens_b, tgt_skills], verbose=0)[0, :, 0]

    # Predictions at t = 0, 1, 2 must be identical
    np.testing.assert_allclose(preds_a[:3], preds_b[:3], atol=1e-5)


def test_sakt_masked_loss_ignores_padding():
    y_true = np.array([[1.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    y_pred_a = np.array([[0.85, 0.15, 0.95, 0.99]], dtype=np.float32)
    y_pred_b = np.array([[0.85, 0.15, 0.05, 0.01]], dtype=np.float32)
    mask = np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float32)

    loss_a = masked_binary_crossentropy(y_true, y_pred_a, mask)
    loss_b = masked_binary_crossentropy(y_true, y_pred_b, mask)
    assert np.isclose(loss_a, loss_b, atol=1e-6)


def test_sakt_save_load_and_inference(tmp_path):
    num_skills = 5
    seq_len = 6
    model = build_sakt_model(
        num_skills=num_skills,
        max_seq_len=seq_len,
        d_model=16,
        num_heads=2,
        dropout_rate=0.0,
    )
    model_path = tmp_path / "sakt_test.keras"
    model.save(model_path)
    loaded = keras.models.load_model(model_path)

    metadata = {
        "num_skills_vocab": num_skills,
        "max_seq_len": seq_len,
        "skill_to_idx": {"1": 1, "2": 2, "3": 3},
        "skill_id_to_name": {"1": "Skill A", "2": "Skill B", "3": "Skill C"},
    }

    res = predict_next_correctness_sakt(
        history=[("1", 1), ("2", 0)],
        next_skill_id="3",
        model=loaded,
        metadata=metadata,
    )
    assert res["model_name"] == "SAKT"
    assert 0.0 <= res["predicted_probability"] <= 1.0
    assert res["cold_start"] is False

    cold = predict_next_correctness_sakt(
        history=[],
        next_skill_id="999",
        model=loaded,
        metadata=metadata,
    )
    assert cold["cold_start"] is True
    assert cold["predicted_probability"] == 0.5
