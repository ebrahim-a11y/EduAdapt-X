"""Inspect the raw ASSISTments CSV without modifying it."""

from pathlib import Path
import pandas as pd
from src.config import Settings


def inspect_csv(csv_path: Path | None = None) -> dict:
    """Load the raw CSV and return actual structural and summary statistics."""
    path = csv_path or Settings.RAW_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    try:
        df = pd.read_csv(path, low_memory=False, encoding="utf-8")
        encoding_used = "utf-8"
    except UnicodeDecodeError:
        df = pd.read_csv(path, low_memory=False, encoding="latin-1")
        encoding_used = "latin-1"

    missing_counts = df.isna().sum()
    missing_nonzero = {
        col: int(cnt) for col, cnt in missing_counts.items() if cnt > 0
    }

    summary = {
        "path": str(path),
        "encoding": encoding_used,
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "unique_users": int(df["user_id"].nunique(dropna=True))
        if "user_id" in df.columns
        else None,
        "unique_problems": int(df["problem_id"].nunique(dropna=True))
        if "problem_id" in df.columns
        else None,
        "unique_skills": int(df["skill_id"].nunique(dropna=True))
        if "skill_id" in df.columns
        else None,
        "unique_skill_names": int(df["skill_name"].nunique(dropna=True))
        if "skill_name" in df.columns
        else None,
        "correct_values": df["correct"].value_counts(dropna=False).to_dict()
        if "correct" in df.columns
        else None,
        "missing_values": missing_nonzero,
    }
    return summary


if __name__ == "__main__":
    info = inspect_csv()
    print("=== ASSISTments Raw Dataset Inspection ===")
    print(f"Path: {info['path']} ({info['file_size_mb']} MB, encoding={info['encoding']})")
    print(f"Shape: {info['rows']:,} rows x {info['columns']} columns")
    print(f"Columns: {info['column_names']}")
    print(f"Unique students (user_id): {info['unique_users']:,}")
    print(f"Unique questions (problem_id): {info['unique_problems']:,}")
    print(f"Unique skill_id tags: {info['unique_skills']:,}")
    print(f"Unique skill_name values: {info['unique_skill_names']:,}")
    print(f"Correctness distribution: {info['correct_values']}")
    print("Columns with missing values:")
    for col, cnt in info["missing_values"].items():
        pct = (cnt / info["rows"]) * 100
        print(f"  - {col}: {cnt:,} ({pct:.2f}%)")
