"""Logistic Regression baseline model for next-step knowledge tracing."""

from __future__ import annotations

import joblib
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASELINE_CATEGORICAL_FEATURES = ["skill_idx"]
BASELINE_NUMERIC_FEATURES = [
    "prior_attempts",
    "prior_correct_rate",
    "prior_skill_attempts",
    "prior_skill_correct_rate",
]
BASELINE_FEATURES = BASELINE_CATEGORICAL_FEATURES + BASELINE_NUMERIC_FEATURES


def build_baseline_pipeline(
    c_value: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 42,
) -> Pipeline:
    """Create a scikit-learn Pipeline using only pre-attempt causal features."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "skill_ohe",
                OneHotEncoder(handle_unknown="ignore"),
                BASELINE_CATEGORICAL_FEATURES,
            ),
            (
                "num_scaler",
                StandardScaler(),
                BASELINE_NUMERIC_FEATURES,
            ),
        ],
        remainder="drop",
    )
    classifier = LogisticRegression(
        C=c_value,
        max_iter=max_iter,
        random_state=random_state,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def prepare_baseline_xy(
    df: pd.DataFrame, next_step_only: bool = True
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract causal feature matrix X and binary target y from processed interactions."""
    subset = df[df["prior_attempts"] > 0] if next_step_only else df
    X = subset[BASELINE_FEATURES].copy()
    y = subset["correct"].astype(int).copy()
    return X, y


def save_baseline_model(pipeline: Pipeline, path: Path) -> None:
    """Persist trained baseline pipeline to disk via joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load_baseline_model(path: Path) -> Pipeline:
    """Load a persisted baseline pipeline from disk."""
    return joblib.load(path)
