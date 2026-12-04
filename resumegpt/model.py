"""Decoder adapted from the ResumeGPT notebook; see THIRD_PARTY_NOTICES.md."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="ResumeGPT")
class PositionalEncoding(layers.Layer):
    def __init__(self, max_seq_length, embedding_dim, **kwargs):
        super().__init__(**kwargs)
        self.max_seq_length = max_seq_length
        self.embedding_dim = embedding_dim
        positions = np.arange(max_seq_length)[:, None]
        dimensions = np.arange(embedding_dim)[None, :]
        angles = positions / np.power(10000, 2 * (dimensions // 2) / embedding_dim)
        angles[:, 0::2] = np.sin(angles[:, 0::2])
        angles[:, 1::2] = np.cos(angles[:, 1::2])
        self.encoding = tf.constant(angles[None, ...], dtype=tf.float32)

    def call(self, inputs):
        return inputs + self.encoding[:, :tf.shape(inputs)[1], :]

    def get_config(self):
        return {**super().get_config(), "max_seq_length": self.max_seq_length,
                "embedding_dim": self.embedding_dim}


def build_model(vocab_size, context=64, embedding_dim=96, num_heads=2,
                ff_dim=384, blocks=2, dropout=0.25):
    if min(vocab_size, context, embedding_dim, num_heads, ff_dim, blocks) < 1:
        raise ValueError("Model dimensions must be positive.")
    if embedding_dim % num_heads:
        raise ValueError("embedding_dim must be divisible by num_heads.")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1).")
    inputs = layers.Input(shape=(None,), dtype="int32", name="tokens")
    x = layers.Embedding(vocab_size, embedding_dim)(inputs)
    x = PositionalEncoding(context, embedding_dim)(x)
    x = layers.Dropout(dropout)(x)
    for _ in range(blocks):
        attention = layers.MultiHeadAttention(num_heads=num_heads,
                                              key_dim=embedding_dim // num_heads)(
            x, x, use_causal_mask=True)
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout)(attention))
        feedforward = layers.Dense(ff_dim, activation="gelu")(x)
        feedforward = layers.Dense(embedding_dim)(feedforward)
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout)(feedforward))
    logits = layers.Dense(vocab_size, name="next_token_logits")(x)
    return tf.keras.Model(inputs, logits, name="resume_gpt")
