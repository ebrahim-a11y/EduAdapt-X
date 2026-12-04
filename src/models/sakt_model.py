"""Self-Attentive Knowledge Tracing (SAKT) model using TensorFlow/Keras."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable(package="eduadapt")
class PositionalEmbedding(keras.layers.Layer):
    """Learnable positional embedding for sequence order."""

    def __init__(self, max_seq_len: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.pos_emb = keras.layers.Embedding(
            input_dim=max_seq_len, output_dim=d_model
        )

    def call(self, x: tf.Tensor) -> tf.Tensor:
        seq_len = tf.shape(x)[1]
        positions = tf.range(start=0, limit=seq_len, delta=1)
        return self.pos_emb(positions)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"max_seq_len": self.max_seq_len, "d_model": self.d_model})
        return config


@keras.utils.register_keras_serializable(package="eduadapt")
class CausalPaddingAttentionMask(keras.layers.Layer):
    """Build combined lower-triangular causal mask and non-padding key mask."""

    def call(self, interaction_tokens: tf.Tensor) -> tf.Tensor:
        seq_len = tf.shape(interaction_tokens)[1]
        # Lower-triangular causal mask: query t can only attend to keys <= t
        causal = tf.linalg.band_part(
            tf.ones((seq_len, seq_len), dtype=tf.bool), -1, 0
        )
        causal = tf.expand_dims(causal, axis=0)  # (1, T, T)

        # Padding mask: padded keys (token == 0) are blocked
        key_valid = tf.not_equal(interaction_tokens, 0)  # (B, T)
        key_valid = tf.expand_dims(key_valid, axis=1)  # (B, 1, T)

        return tf.logical_and(causal, key_valid)  # (B, T, T)


def build_sakt_model(
    num_skills: int,
    max_seq_len: int = 50,
    d_model: int = 64,
    num_heads: int = 4,
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build and compile a CPU-friendly SAKT model with causal & padding masking."""
    interaction_vocab_size = 2 * num_skills + 1
    skill_vocab_size = num_skills + 1
    key_dim = d_model // num_heads

    interaction_input = keras.Input(
        shape=(max_seq_len,), dtype="int32", name="interaction_tokens"
    )
    target_skill_input = keras.Input(
        shape=(max_seq_len,), dtype="int32", name="target_skills"
    )

    # Keys & Values: historical (skill_t, correct_t) interactions + position
    kv_emb = keras.layers.Embedding(
        input_dim=interaction_vocab_size,
        output_dim=d_model,
        name="interaction_embedding",
    )(interaction_input)
    pos_layer = PositionalEmbedding(
        max_seq_len=max_seq_len, d_model=d_model, name="positional_embedding"
    )
    pos_emb = pos_layer(interaction_input)
    kv = keras.layers.Dropout(dropout_rate, name="kv_dropout")(kv_emb + pos_emb)

    # Queries: target/next skill s_{t+1} + position (never sees target correctness)
    q_emb = keras.layers.Embedding(
        input_dim=skill_vocab_size,
        output_dim=d_model,
        name="exercise_embedding",
    )(target_skill_input)
    q = keras.layers.Dropout(dropout_rate, name="q_dropout")(q_emb + pos_emb)

    # Combined causal + padding attention mask (B, T, T)
    attn_mask = CausalPaddingAttentionMask(name="causal_padding_mask")(
        interaction_input
    )

    attn_out = keras.layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=dropout_rate,
        name="sakt_mha",
    )(query=q, key=kv, value=kv, attention_mask=attn_mask)

    x = keras.layers.LayerNormalization(epsilon=1e-6, name="attn_norm")(
        q + attn_out
    )

    # Point-wise Feed-Forward Network
    ffn = keras.layers.Dense(d_model * 2, activation="relu", name="ffn_1")(x)
    ffn = keras.layers.Dropout(dropout_rate, name="ffn_dropout")(ffn)
    ffn = keras.layers.Dense(d_model, name="ffn_2")(ffn)

    x = keras.layers.LayerNormalization(epsilon=1e-6, name="ffn_norm")(x + ffn)

    out = keras.layers.Dense(1, activation="sigmoid", name="pred_prob")(x)

    model = keras.Model(
        inputs=[interaction_input, target_skill_input],
        outputs=out,
        name="SAKT",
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
