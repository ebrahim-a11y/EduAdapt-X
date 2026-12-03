"""Basic environment and project foundation tests for Phase 1."""

import importlib
from pathlib import Path
from src.config import Settings


def test_project_directories_exist():
    """Verify core modular project directories exist."""
    expected_dirs = [
        "app",
        "app/blueprints",
        "app/templates",
        "app/static",
        "data/raw",
        "data/processed",
        "docs",
        "models/saved",
        "notebooks",
        "reports/figures",
        "src/config",
        "src/data",
        "src/models",
        "src/explainability",
        "src/uncertainty",
        "src/recommender",
        "src/utils",
        "tests",
    ]
    for rel_dir in expected_dirs:
        assert (Settings.BASE_DIR / rel_dir).is_dir(), f"Missing directory: {rel_dir}"


def test_core_files_exist():
    """Verify Phase 1 configuration and documentation files exist."""
    expected_files = [
        ".gitignore",
        ".env.example",
        "requirements.txt",
        "README.md",
    ]
    for rel_file in expected_files:
        assert (Settings.BASE_DIR / rel_file).is_file(), f"Missing file: {rel_file}"


def test_raw_dataset_present():
    """Verify the raw ASSISTments CSV is placed in data/raw/."""
    assert Settings.RAW_DATA_PATH.is_file(), (
        f"Raw dataset missing at {Settings.RAW_DATA_PATH}"
    )


def test_essential_packages_importable():
    """Verify essential Phase 1 dependencies import cleanly."""
    packages = [
        "numpy",
        "pandas",
        "sklearn",
        "matplotlib",
        "tensorflow",
        "flask",
        "flask_sqlalchemy",
        "flask_login",
        "flask_wtf",
        "dotenv",
        "pytest",
    ]
    for pkg in packages:
        mod = importlib.import_module(pkg)
        assert mod is not None
