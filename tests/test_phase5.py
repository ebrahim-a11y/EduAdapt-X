"""Automated tests for Phase 5: MC Dropout, Temperature Scaling, Integrated Gradients, and inference."""

import numpy as np

from src.explainability.integrated_gradients import compute_integrated_gradients
from src.inference.predict import predict_dkt_with_uncertainty_and_explanation
from src.models.dkt_model import build_dkt_model, encode_interactions
from src.uncertainty.calibration import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    fit_temperature,
    load_temperature_config,
    probs_to_logits,
    save_temperature_config,
)
from src.uncertainty.mc_dropout import mc_dropout_predict


def _make_tiny_dkt(num_skills: int = 6, seq_len: int = 8):
    model = build_dkt_model(
        num_skills=num_skills,
        max_seq_len=seq_len,
        embedding_dim=16,
        lstm_units=16,
        dropout_rate=0.3,
    )
    in_skills = np.array([[1, 2, 3, 4, 0, 0, 0, 0]], dtype=np.int32)
    in_correct = np.array([[1, 0, 1, 0, 0, 0, 0, 0]], dtype=np.int32)
    tgt_skills = np.array([[2, 3, 4, 5, 0, 0, 0, 0]], dtype=np.int32)
    tokens = encode_interactions(in_skills, in_correct, num_skills=num_skills)
    return model, tokens, tgt_skills


def test_mc_dropout_stochastic_variation_and_no_weight_change():
    model, tokens, tgt_skills = _make_tiny_dkt()
    weights_before = [w.copy() for w in model.get_weights()]

    res = mc_dropout_predict(model, tokens, tgt_skills, n_passes=10, batch_size=1, seed=42)
    assert res["mean_prob"].shape == (1, 8)
    assert res["std_prob"].shape == (1, 8)
    assert res["all_passes"].shape == (10, 1, 8)
    assert np.all((res["mean_prob"] >= 0.0) & (res["mean_prob"] <= 1.0))
    # Genuine stochastic variation across passes
    assert np.max(res["std_prob"][0, :4]) > 1e-6

    # Second run with same seed stays close in mean
    res2 = mc_dropout_predict(model, tokens, tgt_skills, n_passes=10, batch_size=1, seed=42)
    np.testing.assert_allclose(res["mean_prob"], res2["mean_prob"], atol=1e-2)

    # No model weight updates
    for wb, wa in zip(weights_before, model.get_weights()):
        np.testing.assert_array_equal(wb, wa)


def test_temperature_scaling_properties_and_save_load(tmp_path):
    logits = np.array([-2.0, -0.5, 0.5, 2.0])
    # Temperature == 1.0 reproduces original sigmoid
    p1 = apply_temperature_scaling(logits, temperature=1.0)
    p_sig = 1.0 / (1.0 + np.exp(-logits))
    np.testing.assert_allclose(p1, p_sig, atol=1e-7)

    # Fit temperature on synthetic validation logits
    targets = np.array([0.0, 0.0, 1.0, 1.0])
    mask = np.array([1.0, 1.0, 1.0, 1.0])
    temp = fit_temperature(logits, targets, val_mask=mask)
    assert temp > 0.0

    cal_probs = apply_temperature_scaling(logits, temp)
    assert np.all((cal_probs >= 0.0) & (cal_probs <= 1.0))

    metrics = compute_calibration_metrics(targets, cal_probs)
    assert metrics["log_loss"] >= 0.0
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0

    cfg_path = save_temperature_config(temp, metrics, metrics, tmp_path / "temp.json")
    loaded_temp = load_temperature_config(cfg_path)
    assert np.isclose(temp, loaded_temp)


def test_integrated_gradients_completeness_and_padding():
    model, tokens, tgt_skills = _make_tiny_dkt(num_skills=6, seq_len=8)
    metadata = {
        "num_skills_vocab": 6,
        "max_seq_len": 8,
        "idx_to_skill": {"1": "10", "2": "20", "3": "30", "4": "40", "5": "50"},
        "skill_id_to_name": {"10": "Algebra", "20": "Geometry", "30": "Fractions", "40": "Ratios"},
    }
    ig = compute_integrated_gradients(
        model=model,
        interaction_tokens=tokens,
        target_skills=tgt_skills,
        target_step=3,
        n_steps=50,
        metadata=metadata,
    )
    assert ig["attributions"].shape == (8,)
    assert np.all(np.isfinite(ig["attributions"]))
    # Padded positions (indices 4..7) must have zero attribution
    np.testing.assert_allclose(ig["attributions"][4:], 0.0, atol=1e-7)
    # Completeness property
    assert ig["completeness_error"] < 1e-2
    assert len(ig["top_contributions"]) == 4


def test_integrated_inference_with_uncertainty_and_explanation():
    model, _, _ = _make_tiny_dkt(num_skills=6, seq_len=8)
    metadata = {
        "num_skills_vocab": 6,
        "max_seq_len": 8,
        "skill_to_idx": {"10": 1, "20": 2, "30": 3},
        "idx_to_skill": {"1": "10", "2": "20", "3": "30"},
        "skill_id_to_name": {"10": "Algebra", "20": "Geometry", "30": "Fractions"},
    }
    res = predict_dkt_with_uncertainty_and_explanation(
        history=[("10", 1), ("20", 0)],
        next_skill_id="30",
        model=model,
        metadata=metadata,
        temperature=1.1,
        n_mc_passes=5,
        include_explanation=True,
        ig_steps=20,
    )
    assert 0.0 <= res["predicted_probability"] <= 1.0
    assert 0.0 <= res["calibrated_probability"] <= 1.0
    assert res["uncertainty"]["n_passes"] == 5
    assert len(res["explanation"]["top_contributions"]) == 2


def test_calibration_validation_errors():
    import pytest
    from src.uncertainty.calibration import compute_ece

    logits = np.array([0.1, 0.2, 0.3])
    targets = np.array([0.0, 1.0, 1.0])

    # Empty validation mask
    with pytest.raises(ValueError, match="No valid validation targets"):
        fit_temperature(logits, targets, val_mask=np.array([0.0, 0.0, 0.0]))

    # Mismatched shapes
    with pytest.raises(ValueError, match="Shape mismatch"):
        fit_temperature(logits, np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="Shape mismatch"):
        fit_temperature(logits, targets, val_mask=np.array([1.0, 1.0]))

    # Non-finite logits / probs
    with pytest.raises(ValueError, match="NaN or infinite"):
        fit_temperature(np.array([0.1, np.nan, 0.3]), targets)
    with pytest.raises(ValueError, match="NaN or infinite"):
        probs_to_logits(np.array([0.5, np.inf]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        apply_temperature_scaling(np.array([0.1, np.nan]), 1.0)

    # Invalid binary targets
    with pytest.raises(ValueError, match="binary"):
        fit_temperature(logits, np.array([0.0, 2.0, 1.0]))
    with pytest.raises(ValueError, match="binary"):
        compute_calibration_metrics(np.array([0, 2]), np.array([0.2, 0.8]))

    # Invalid temperature values
    for bad_t in (0.0, -1.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="Temperature"):
            apply_temperature_scaling(logits, bad_t)

    # Invalid ECE bin counts & empty metric inputs
    for bad_bins in (0, -2, True):
        with pytest.raises(ValueError, match="n_bins"):
            compute_ece(np.array([0, 1]), np.array([0.2, 0.8]), n_bins=bad_bins)
    with pytest.raises(ValueError, match="empty"):
        compute_calibration_metrics(np.array([]), np.array([]))


def test_mc_dropout_input_validation():
    import pytest

    model, tokens, tgt_skills = _make_tiny_dkt()
    with pytest.raises(ValueError, match="n_passes"):
        mc_dropout_predict(model, tokens, tgt_skills, n_passes=1)
    with pytest.raises(ValueError, match="batch_size"):
        mc_dropout_predict(model, tokens, tgt_skills, n_passes=2, batch_size=0)
    with pytest.raises(ValueError, match="non-empty"):
        mc_dropout_predict(
            model,
            np.zeros((0, 8), dtype=np.int32),
            np.zeros((0, 8), dtype=np.int32),
            n_passes=2,
        )
    with pytest.raises(ValueError, match="Shape mismatch"):
        mc_dropout_predict(
            model,
            tokens,
            np.zeros((1, 4), dtype=np.int32),
            n_passes=2,
        )


def test_evaluate_phase5_val_only_fitting_and_short_ig_fallback(tmp_path, monkeypatch):
    import json
    import src.uncertainty.evaluate_phase5 as eval_p5

    proc_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    fig_dir = tmp_path / "figures"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    models_dir.mkdir()

    num_skills, seq_len = 6, 8
    model, tokens, tgt_skills = _make_tiny_dkt(num_skills=num_skills, seq_len=seq_len)
    model.save(models_dir / "dkt_lstm.keras")

    meta = {
        "num_skills_vocab": num_skills,
        "max_seq_len": seq_len,
        "skill_to_idx": {"10": 1, "20": 2, "30": 3, "40": 4, "50": 5},
        "idx_to_skill": {"1": "10", "2": "20", "3": "30", "4": "40", "5": "50"},
        "skill_id_to_name": {"10": "A", "20": "B", "30": "C", "40": "D", "50": "E"},
    }
    (proc_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    # Val has 2 sequences; Test has 2 sequences with only 4 valid steps (< 10, so no IG example)
    in_s = np.array([[1, 2, 3, 4, 0, 0, 0, 0], [2, 3, 4, 5, 0, 0, 0, 0]], dtype=np.int32)
    in_c = np.array([[1, 0, 1, 0, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0, 0, 0]], dtype=np.int32)
    tgt_s = np.array([[2, 3, 4, 5, 0, 0, 0, 0], [3, 4, 5, 1, 0, 0, 0, 0]], dtype=np.int32)
    tgt_c_val = np.array([[1, 0, 1, 1, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0, 0, 0]], dtype=np.float32)
    tgt_c_test = np.array([[0, 1, 0, 0, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0, 0, 0]], dtype=np.float32)
    mask = np.array([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]], dtype=np.float32)

    np.savez_compressed(
        proc_dir / "sequences_val.npz",
        input_skills=in_s, input_correct=in_c, target_skills=tgt_s, target_correct=tgt_c_val, mask=mask,
    )
    np.savez_compressed(
        proc_dir / "sequences_test.npz",
        input_skills=in_s, input_correct=in_c, target_skills=tgt_s, target_correct=tgt_c_test, mask=mask,
    )

    fitted_targets_seen = []
    orig_fit = eval_p5.fit_temperature

    def _spy_fit(val_logits, val_targets, val_mask=None):
        fitted_targets_seen.append(val_targets.copy())
        return orig_fit(val_logits, val_targets, val_mask=val_mask)

    monkeypatch.setattr(eval_p5, "fit_temperature", _spy_fit)

    res = eval_p5.run_phase5_evaluation(
        processed_dir=proc_dir,
        models_dir=models_dir,
        figures_dir=fig_dir,
        reports_dir=rep_dir,
        n_mc_passes=3,
    )
    assert len(fitted_targets_seen) == 1
    np.testing.assert_array_equal(fitted_targets_seen[0], tgt_c_val)
    assert res["ig_example"] is None
