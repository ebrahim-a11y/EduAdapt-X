"""ASSISTments 2009-2010 preprocessing, splitting, and sequence generation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Settings


def load_raw_dataset(csv_path: Path | None = None) -> tuple[pd.DataFrame, str]:
    """Load the raw ASSISTments CSV with encoding fallback, preserving the source file."""
    path = csv_path or Settings.RAW_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {path}")

    try:
        df = pd.read_csv(path, low_memory=False, encoding="utf-8")
        encoding_used = "utf-8"
    except UnicodeDecodeError:
        df = pd.read_csv(path, low_memory=False, encoding="latin-1")
        encoding_used = "latin-1"

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    return df, encoding_used


def analyze_missing_and_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Compute exact missing-value and duplicate statistics prior to cleaning."""
    total_rows = int(len(df))
    missing_counts = {
        col: int(cnt) for col, cnt in df.isna().sum().items() if int(cnt) > 0
    }
    exact_duplicates = int(df.duplicated().sum())
    key_cols = [c for c in ["user_id", "order_id", "problem_id"] if c in df.columns]
    key_duplicates = int(df.duplicated(subset=key_cols).sum()) if key_cols else 0

    return {
        "total_rows": total_rows,
        "total_columns": int(df.shape[1]),
        "missing_counts": missing_counts,
        "exact_duplicate_rows": exact_duplicates,
        "key_duplicate_rows": key_duplicates,
    }


def clean_interactions(
    df: pd.DataFrame, min_interactions_per_student: int = 2
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean raw interactions, enforce types, sort chronologically, and filter short histories."""
    stats: dict[str, int] = {"raw_rows": int(len(df))}

    cleaned = df.drop_duplicates().copy()
    stats["after_exact_dedup"] = int(len(cleaned))

    required_cols = ["user_id", "order_id", "problem_id", "skill_id", "correct"]
    cleaned = cleaned.dropna(subset=required_cols).copy()
    stats["after_required_notnull"] = int(len(cleaned))

    cleaned["user_id"] = cleaned["user_id"].astype(np.int64)
    cleaned["order_id"] = cleaned["order_id"].astype(np.int64)
    cleaned["problem_id"] = cleaned["problem_id"].astype(np.int64)
    cleaned["skill_id"] = cleaned["skill_id"].astype(str).str.strip()
    cleaned["correct"] = cleaned["correct"].astype(np.int8)
    cleaned = cleaned[cleaned["correct"].isin([0, 1])].copy()
    stats["after_binary_correct_filter"] = int(len(cleaned))

    # Remove duplicate (user_id, order_id, problem_id) if any remain
    cleaned = cleaned.drop_duplicates(
        subset=["user_id", "order_id", "problem_id"], keep="first"
    ).copy()
    stats["after_key_dedup"] = int(len(cleaned))

    # Sort each student's interactions chronologically by order_id
    cleaned = cleaned.sort_values(
        by=["user_id", "order_id", "problem_id"], ascending=True
    ).reset_index(drop=True)

    # Filter students with fewer than min_interactions_per_student interactions
    user_counts = cleaned.groupby("user_id")["order_id"].transform("count")
    cleaned = cleaned[user_counts >= min_interactions_per_student].copy()
    cleaned = cleaned.reset_index(drop=True)
    stats["after_min_seq_filter"] = int(len(cleaned))
    stats["unique_students_cleaned"] = int(cleaned["user_id"].nunique())
    stats["unique_skills_cleaned"] = int(cleaned["skill_id"].nunique())
    stats["unique_problems_cleaned"] = int(cleaned["problem_id"].nunique())

    return cleaned, stats


def split_students(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset at the student (user_id) level to prevent any student leakage."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    unique_users = np.array(sorted(df["user_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_users)

    n_users = len(unique_users)
    n_train = int(round(n_users * train_ratio))
    n_val = int(round(n_users * val_ratio))

    train_users = set(unique_users[:n_train].tolist())
    val_users = set(unique_users[n_train : n_train + n_val].tolist())
    test_users = set(unique_users[n_train + n_val :].tolist())

    train_df = df[df["user_id"].isin(train_users)].copy().reset_index(drop=True)
    val_df = df[df["user_id"].isin(val_users)].copy().reset_index(drop=True)
    test_df = df[df["user_id"].isin(test_users)].copy().reset_index(drop=True)

    return train_df, val_df, test_df


def build_vocabularies(
    train_df: pd.DataFrame,
) -> tuple[dict[str, int], dict[int, str], dict[str, str]]:
    """Build skill vocabulary strictly from training split (0 reserved for <UNK>/padding)."""
    unique_skills = sorted(train_df["skill_id"].unique().tolist())
    skill_to_idx: dict[str, int] = {
        skill: idx + 1 for idx, skill in enumerate(unique_skills)
    }
    idx_to_skill: dict[int, str] = {0: "<PAD_OR_UNK>"}
    idx_to_skill.update({idx: skill for skill, idx in skill_to_idx.items()})

    skill_id_to_name: dict[str, str] = {}
    if "skill_name" in train_df.columns:
        valid_names = train_df.dropna(subset=["skill_name"])[
            ["skill_id", "skill_name"]
        ].drop_duplicates(subset=["skill_id"])
        for row in valid_names.itertuples(index=False):
            skill_id_to_name[str(row.skill_id)] = str(row.skill_name)

    return skill_to_idx, idx_to_skill, skill_id_to_name


def add_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal historical features per student (only past interactions t' < t)."""
    out = df.sort_values(
        by=["user_id", "order_id", "problem_id"], ascending=True
    ).reset_index(drop=True)

    # Student-level prior attempts and prior correctness rate
    out["prior_attempts"] = out.groupby("user_id").cumcount().astype(np.int32)
    prior_correct_sum = (
        out.groupby("user_id")["correct"].cumsum() - out["correct"]
    )
    out["prior_correct_rate"] = np.where(
        out["prior_attempts"] > 0,
        prior_correct_sum / np.maximum(out["prior_attempts"], 1),
        0.5,
    ).astype(np.float32)

    # Student-skill-level prior attempts and prior correctness rate
    out["prior_skill_attempts"] = (
        out.groupby(["user_id", "skill_id"]).cumcount().astype(np.int32)
    )
    prior_skill_correct_sum = (
        out.groupby(["user_id", "skill_id"])["correct"].cumsum() - out["correct"]
    )
    out["prior_skill_correct_rate"] = np.where(
        out["prior_skill_attempts"] > 0,
        prior_skill_correct_sum / np.maximum(out["prior_skill_attempts"], 1),
        0.5,
    ).astype(np.float32)

    return out


def build_sequences(
    df: pd.DataFrame, skill_to_idx: dict[str, int], max_seq_len: int = 50
) -> dict[str, np.ndarray]:
    """Convert chronological student histories into padded next-step prediction sequences."""
    ordered = df.sort_values(
        by=["user_id", "order_id", "problem_id"], ascending=True
    )

    input_skills_list: list[np.ndarray] = []
    input_correct_list: list[np.ndarray] = []
    target_skills_list: list[np.ndarray] = []
    target_correct_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []

    for _, group in ordered.groupby("user_id", sort=False):
        skills = np.array(
            [skill_to_idx.get(s, 0) for s in group["skill_id"].tolist()],
            dtype=np.int32,
        )
        corrects = group["correct"].to_numpy(dtype=np.int32)
        n_items = len(skills)
        if n_items < 2:
            continue

        # Slice into windows of up to max_seq_len transitions (max_seq_len + 1 events)
        start = 0
        while start < n_items - 1:
            end = min(start + max_seq_len + 1, n_items)
            window_skills = skills[start:end]
            window_corrects = corrects[start:end]
            seq_len = len(window_skills) - 1  # number of (t -> t+1) transitions

            in_s = np.zeros(max_seq_len, dtype=np.int32)
            in_c = np.zeros(max_seq_len, dtype=np.int32)
            tgt_s = np.zeros(max_seq_len, dtype=np.int32)
            tgt_c = np.zeros(max_seq_len, dtype=np.float32)
            msk = np.zeros(max_seq_len, dtype=np.float32)

            in_s[:seq_len] = window_skills[:-1]
            in_c[:seq_len] = window_corrects[:-1]
            tgt_s[:seq_len] = window_skills[1:]
            tgt_c[:seq_len] = window_corrects[1:].astype(np.float32)
            msk[:seq_len] = 1.0

            input_skills_list.append(in_s)
            input_correct_list.append(in_c)
            target_skills_list.append(tgt_s)
            target_correct_list.append(tgt_c)
            mask_list.append(msk)

            start += max_seq_len

    return {
        "input_skills": np.stack(input_skills_list, axis=0),
        "input_correct": np.stack(input_correct_list, axis=0),
        "target_skills": np.stack(target_skills_list, axis=0),
        "target_correct": np.stack(target_correct_list, axis=0),
        "mask": np.stack(mask_list, axis=0),
    }


def verify_no_leakage(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> dict[str, bool]:
    """Run explicit data leakage and chronological ordering checks across splits."""
    train_users = set(train_df["user_id"].unique())
    val_users = set(val_df["user_id"].unique())
    test_users = set(test_df["user_id"].unique())

    disjoint_train_val = len(train_users & val_users) == 0
    disjoint_train_test = len(train_users & test_users) == 0
    disjoint_val_test = len(val_users & test_users) == 0

    def _is_chronological(split_df: pd.DataFrame) -> bool:
        for _, grp in split_df.groupby("user_id", sort=False):
            if not grp["order_id"].is_monotonic_increasing:
                return False
        return True

    chronological_train = _is_chronological(train_df)
    chronological_val = _is_chronological(val_df)
    chronological_test = _is_chronological(test_df)

    checks = {
        "disjoint_train_val": disjoint_train_val,
        "disjoint_train_test": disjoint_train_test,
        "disjoint_val_test": disjoint_val_test,
        "chronological_train": chronological_train,
        "chronological_val": chronological_val,
        "chronological_test": chronological_test,
    }
    if not all(checks.values()):
        raise AssertionError(f"Leakage/ordering check failed: {checks}")
    return checks


def run_preprocessing_pipeline(
    raw_csv_path: Path | None = None,
    output_dir: Path | None = None,
    max_seq_len: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Execute the full Phase 2 preprocessing pipeline and save processed artifacts."""
    out_dir = output_dir or Settings.PROCESSED_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_len = max_seq_len or Settings.MAX_SEQ_LEN
    rng_seed = seed if seed is not None else Settings.RANDOM_SEED

    raw_df, encoding_used = load_raw_dataset(raw_csv_path)
    raw_audit = analyze_missing_and_duplicates(raw_df)
    cleaned_df, clean_stats = clean_interactions(raw_df)
    del raw_df  # Free memory promptly for 8 GB RAM constraint

    train_df, val_df, test_df = split_students(cleaned_df, seed=rng_seed)
    del cleaned_df

    skill_to_idx, idx_to_skill, skill_id_to_name = build_vocabularies(train_df)

    train_df = add_causal_features(train_df)
    val_df = add_causal_features(val_df)
    test_df = add_causal_features(test_df)

    for split_df in (train_df, val_df, test_df):
        split_df["skill_idx"] = (
            split_df["skill_id"].map(skill_to_idx).fillna(0).astype(np.int32)
        )

    leakage_checks = verify_no_leakage(train_df, val_df, test_df)

    # Save tabular splits (selecting essential columns to keep disk & RAM light)
    keep_cols = [
        "user_id",
        "order_id",
        "problem_id",
        "skill_id",
        "skill_idx",
        "skill_name",
        "correct",
        "attempt_count",
        "ms_first_response",
        "hint_count",
        "prior_attempts",
        "prior_correct_rate",
        "prior_skill_attempts",
        "prior_skill_correct_rate",
    ]
    existing_keep_cols = [c for c in keep_cols if c in train_df.columns]
    train_df[existing_keep_cols].to_csv(out_dir / "train_interactions.csv", index=False)
    val_df[existing_keep_cols].to_csv(out_dir / "val_interactions.csv", index=False)
    test_df[existing_keep_cols].to_csv(out_dir / "test_interactions.csv", index=False)

    # Save padded sequence arrays for deep models (DKT / SAKT)
    train_seqs = build_sequences(train_df, skill_to_idx, max_seq_len=seq_len)
    val_seqs = build_sequences(val_df, skill_to_idx, max_seq_len=seq_len)
    test_seqs = build_sequences(test_df, skill_to_idx, max_seq_len=seq_len)

    np.savez_compressed(out_dir / "sequences_train.npz", **train_seqs)
    np.savez_compressed(out_dir / "sequences_val.npz", **val_seqs)
    np.savez_compressed(out_dir / "sequences_test.npz", **test_seqs)

    def _split_summary(sdf: pd.DataFrame, seqs: dict[str, np.ndarray]) -> dict[str, Any]:
        return {
            "students": int(sdf["user_id"].nunique()),
            "interactions": int(len(sdf)),
            "correct_rate": round(float(sdf["correct"].mean()), 4),
            "sequences": int(seqs["input_skills"].shape[0]),
            "valid_targets": int(seqs["mask"].sum()),
            "unseen_skill_rows": int((sdf["skill_idx"] == 0).sum()),
        }

    metadata = {
        "encoding_used": encoding_used,
        "max_seq_len": seq_len,
        "random_seed": rng_seed,
        "raw_audit": raw_audit,
        "clean_stats": clean_stats,
        "num_skills_vocab": len(skill_to_idx),
        "leakage_checks": leakage_checks,
        "splits": {
            "train": _split_summary(train_df, train_seqs),
            "val": _split_summary(val_df, val_seqs),
            "test": _split_summary(test_df, test_seqs),
        },
        "skill_to_idx": skill_to_idx,
        "idx_to_skill": {str(k): v for k, v in idx_to_skill.items()},
        "skill_id_to_name": skill_id_to_name,
    }

    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    meta = run_preprocessing_pipeline()
    print("=== Phase 2 Preprocessing Complete ===")
    print(f"Cleaned rows: {meta['clean_stats']['after_min_seq_filter']:,}")
    print(f"Unique students: {meta['clean_stats']['unique_students_cleaned']:,}")
    print(f"Skill vocabulary size (train): {meta['num_skills_vocab']}")
    print(f"Leakage checks: {meta['leakage_checks']}")
    for name, info in meta["splits"].items():
        print(f"  {name}: {info}")
