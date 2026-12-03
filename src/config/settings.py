"""Configuration module for EduAdapt-X."""

from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    """Centralized project settings with CPU/8GB-RAM-safe defaults."""

    BASE_DIR: Path = BASE_DIR
    RAW_DATA_PATH: Path = BASE_DIR / os.getenv(
        "RAW_DATA_PATH", "data/raw/skill_builder_data_corrected_collapsed.csv"
    )
    PROCESSED_DATA_DIR: Path = BASE_DIR / os.getenv("PROCESSED_DATA_DIR", "data/processed")
    SAVED_MODELS_DIR: Path = BASE_DIR / os.getenv("SAVED_MODELS_DIR", "models/saved")
    REPORTS_DIR: Path = BASE_DIR / "reports"
    FIGURES_DIR: Path = BASE_DIR / "reports" / "figures"

    MAX_SEQ_LEN: int = int(os.getenv("MAX_SEQ_LEN", "50"))
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "32"))
    RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))
