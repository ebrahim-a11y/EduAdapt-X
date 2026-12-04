"""Deep Knowledge Tracing (DKT) LSTM model definition using TensorFlow/Keras."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras


def encode_interactions(
    input_skills: np.ndarray, input_correct: np.ndarray, num_skills: int
) -> np.ndarray:
    """Encode (skill_idx, correct) pairs into interaction tokens (0 reserved for padding)."""
    tokens = np.where(
        input_skills > 0,
        input_skills + num_skills * input_correct,
        0,
    )
    return tokens.astype(np.int32)


@keras.utils.register_keras_serializable(package="eduadapt")
class TargetSkillGather(keras.layers.Layer):
    """Gather next-step predicted probability for each target skill index as (batch, seq_len, 1)."""

    def call(self, inputs: list[tf.Tensor]) -> tf.Tensor:
        skill_probs, target_skills = inputs
        gathered = tf.gather(skill_probs, target_skills, batch_dims=2)
        return tf.expand_dims(gathered, axis=-1)


def masked_binary_crossentropy(
    y_true: np.ndarray | tf.Tensor,
    y_pred: np.ndarray | tf.Tensor,
    mask: np.ndarray | tf.Tensor,
) -> float:
    """Compute binary cross-entropy strictly over unmasked (valid) target positions."""
    y_true_f = tf.cast(y_true, tf.float32)
    y_pred_f = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-7, 1.0 - 1e-7)
    mask_f = tf.cast(mask, tf.float32)

    bce = -(
        y_true_f * tf.math.log(y_pred_f)
        + (1.0 - y_true_f) * tf.math.log(1.0 - y_pred_f)
    )
    masked_sum = tf.reduce_sum(bce * mask_f)
    valid_count = tf.maximum(tf.reduce_sum(mask_f), 1.0)
    return float((masked_sum / valid_count).numpy())


def build_dkt_model(
    num_skills: int,
    max_seq_len: int = 50,
    embedding_dim: int = 64,
    lstm_units: int = 64,
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build and compile a CPU-friendly DKT-LSTM model."""
    interaction_vocab_size = 2 * num_skills + 1

    interaction_input = keras.Input(
        shape=(max_seq_len,), dtype="int32", name="interaction_tokens"
    )
    target_skill_input = keras.Input(
        shape=(max_seq_len,), dtype="int32", name="target_skills"
    )

    x = keras.layers.Embedding(
        input_dim=interaction_vocab_size,
        output_dim=embedding_dim,
        name="interaction_embedding",
    )(interaction_input)

    x = keras.layers.LSTM(
        units=lstm_units,
        return_sequences=True,
        dropout=dropout_rate,
        name="dkt_lstm",
    )(x)

    all_skill_probs = keras.layers.Dense(
        units=num_skills + 1,
        activation="sigmoid",
        name="skill_probs",
    )(x)

    target_prob = TargetSkillGather(name="target_skill_prob")(
        [all_skill_probs, target_skill_input]
    )

    model = keras.Model(
        inputs=[interaction_input, target_skill_input],
        outputs=target_prob,
        name="DKT_LSTM",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        weighted_metrics=[
            keras.metrics.AUC(name="auc"),
            keras.metrics.BinaryAccuracy(name="accuracy"),
        ],
    )
    return model
