"""Tests for Phase 2 ASSISTments preprocessing, splitting, sequences, and leakage checks."""

import json
import numpy as np
import pandas as pd

from src.config import Settings
from src.data.preprocess import (
    add_causal_features,
    build_sequences,
    build_vocabularies,
    clean_interactions,
    split_students,
    verify_no_leakage,
)


def _make_synthetic_df() -> pd.DataFrame:
    rows = []
    # 10 students, 4-6 interactions each, intentionally unsorted order_id
    for uid in range(1, 11):
        n_items = 4 + (uid % 3)
        for step in range(n_items, 0, -1):
            rows.append({
                "user_id": uid,
                "order_id": step * 10,
                "problem_id": 100 + step,
                "skill_id": f"{1 + (step % 2)}",
                "skill_name": "Algebra" if step % 2 == 0 else "Geometry",
                "correct": 1 if (uid + step) % 2 == 0 else 0,
            })
    # Add 1 single-interaction student (should be filtered out) and 1 null skill_id row
    rows.append({
        "user_id": 999,
        "order_id": 1,
        "problem_id": 200,
        "skill_id": "1",
        "skill_name": "Geometry",
        "correct": 1,
    })
    rows.append({
        "user_id": 1,
        "order_id": 999,
        "problem_id": 201,
        "skill_id": None,
        "skill_name": None,
        "correct": 1,
    })
    return pd.DataFrame(rows)


def test_clean_and_chronological_sort():
    raw = _make_synthetic_df()
    cleaned, stats = clean_interactions(raw)
    assert 999 not in cleaned["user_id"].values
    assert cleaned["skill_id"].isna().sum() == 0
    assert stats["unique_students_cleaned"] == 10
    for _, grp in cleaned.groupby("user_id"):
        assert grp["order_id"].is_monotonic_increasing


def test_student_split_and_no_leakage():
    raw = _make_synthetic_df()
    cleaned, _ = clean_interactions(raw)
    train_df, val_df, test_df = split_students(cleaned, seed=42)
    checks = verify_no_leakage(train_df, val_df, test_df)
    assert all(checks.values())


def test_causal_features_have_no_future_leakage():
    df = pd.DataFrame({
        "user_id": [1, 1, 1],
        "order_id": [10, 20, 30],
        "problem_id": [1, 2, 3],
        "skill_id": ["A", "A", "B"],
        "correct": [1, 0, 1],
    })
    out = add_causal_features(df)
    assert out["prior_attempts"].tolist() == [0, 1, 2]
    assert np.allclose(out["prior_correct_rate"].tolist(), [0.5, 1.0, 0.5])
    assert out["prior_skill_attempts"].tolist() == [0, 1, 0]
    assert np.allclose(out["prior_skill_correct_rate"].tolist(), [0.5, 1.0, 0.5])


def test_sequence_generation_shapes_and_next_step_shift():
    df = pd.DataFrame({
        "user_id": [1, 1, 1, 1],
        "order_id": [1, 2, 3, 4],
        "problem_id": [10, 11, 12, 13],
        "skill_id": ["S1", "S2", "S1", "S2"],
        "correct": [1, 0, 1, 1],
    })
    vocab, _, _ = build_vocabularies(df)
    seqs = build_sequences(df, vocab, max_seq_len=5)
    assert seqs["input_skills"].shape == (1, 5)
    assert seqs["mask"].sum() == 3.0
    assert seqs["target_correct"][0, :3].tolist() == [0.0, 1.0, 1.0]


def test_processed_artifacts_exist_and_are_valid():
    proc_dir = Settings.PROCESSED_DATA_DIR
    meta_path = proc_dir / "metadata.json"
    assert meta_path.is_file(), "Run preprocessing pipeline first"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert all(meta["leakage_checks"].values())
    for split in ("train", "val", "test"):
        assert (proc_dir / f"{split}_interactions.csv").is_file()
        assert (proc_dir / f"sequences_{split}.npz").is_file()

    assert (Settings.REPORTS_DIR / "dataset_report.md").is_file()
    for fig_name in (
        "eda_correctness_distribution.png",
        "eda_sequence_length_distribution.png",
        "eda_top_skills.png",
        "eda_split_summary.png",
    ):
        assert (Settings.FIGURES_DIR / fig_name).is_file()
