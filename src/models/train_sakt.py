"""Train the Self-Attentive Knowledge Tracing (SAKT) model on processed sequences."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tensorflow as tf
from tensorflow import keras

from src.config import Settings
from src.models.sakt_model import build_sakt_model
from src.models.train_dkt import load_sequence_split


def train_sakt(
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
    d_model: int = 64,
    num_heads: int = 4,
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
    batch_size: int | None = None,
    epochs: int = 20,
    patience: int = 3,
) -> dict[str, Any]:
    """Train SAKT with early stopping and save the best checkpoint."""
    proc_dir = processed_dir or Settings.PROCESSED_DATA_DIR
    out_dir = models_dir or Settings.SAVED_MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    tf.keras.utils.set_random_seed(Settings.RANDOM_SEED)

    with open(proc_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    num_skills = int(meta["num_skills_vocab"])
    max_seq_len = int(meta["max_seq_len"])
    bs = batch_size or Settings.BATCH_SIZE

    X_train, y_train, w_train = load_sequence_split(
        proc_dir / "sequences_train.npz", num_skills
    )
    X_val, y_val, w_val = load_sequence_split(
        proc_dir / "sequences_val.npz", num_skills
    )

    model = build_sakt_model(
        num_skills=num_skills,
        max_seq_len=max_seq_len,
        d_model=d_model,
        num_heads=num_heads,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate,
    )

    checkpoint_path = out_dir / "sakt.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        x=X_train,
        y=y_train,
        sample_weight=w_train,
        validation_data=(X_val, y_val, w_val),
        batch_size=bs,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    history_dict = {
        k: [float(v) for v in vals] for k, vals in history.history.items()
    }
    with open(out_dir / "sakt_history.json", "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)

    config_summary = {
        "num_skills": num_skills,
        "max_seq_len": max_seq_len,
        "d_model": d_model,
        "num_heads": num_heads,
        "dropout_rate": dropout_rate,
        "learning_rate": learning_rate,
        "batch_size": bs,
        "epochs_requested": epochs,
        "epochs_run": len(history_dict.get("loss", [])),
        "best_val_loss": min(history_dict.get("val_loss", [float("inf")])),
        "best_val_auc": max(history_dict.get("val_auc", [0.0])),
        "model_path": str(checkpoint_path),
    }
    with open(out_dir / "sakt_config.json", "w", encoding="utf-8") as f:
        json.dump(config_summary, f, indent=2)

    return config_summary


if __name__ == "__main__":
    res = train_sakt()
    print("=== SAKT Training Complete ===")
    print(f"Epochs run: {res['epochs_run']} / {res['epochs_requested']}")
    print(f"Best Val Loss: {res['best_val_loss']:.4f} | Best Val AUC: {res['best_val_auc']:.4f}")
    print(f"Saved model to: {res['model_path']}")
