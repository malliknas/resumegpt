import numpy as np
import pytest

from resumegpt.data import Vocabulary, prepare, windows
from resumegpt.sampling import generate, sample_token


def test_windows_shift_targets_and_reject_short_data():
    x, y = windows(list(range(8)), 3)
    np.testing.assert_array_equal(x[0], [0, 1, 2])
    np.testing.assert_array_equal(y[0], [1, 2, 3])
    assert x.shape == y.shape == (5, 3)
    with pytest.raises(ValueError):
        windows([1, 2], 3)


def test_validation_is_split_before_windowing_and_vocabulary_fit():
    text = " ".join(f"word{i}" for i in range(40))
    vocab, train, val, stats = prepare(text, context=4, validation_fraction=0.25)
    assert "word29" in vocab.lookup and "word30" not in vocab.lookup
    assert stats["train_tokens"] == 30 and stats["validation_tokens"] == 10
    assert len(train[0]) == 26 and len(val[0]) == 6
    assert np.all(val[0] == 0)


def test_vocabulary_round_trip(tmp_path):
    vocab = Vocabulary.fit(["python", "sql", "python", "café"])
    path = tmp_path / "vocabulary.json"
    vocab.save(path)
    assert Vocabulary.load(path).encode(["python", "missing"]) == [vocab.lookup["python"], 0]


def test_sampling_is_stable_and_never_emits_unknown():
    rng = np.random.default_rng(4)
    assert sample_token([1e6, 1000, -1000], rng, top_k=1) == 1
    with pytest.raises(ValueError):
        sample_token([0, 1], rng, temperature=0)
    with pytest.raises(ValueError):
        sample_token([0, np.nan], rng)


@pytest.mark.parametrize("embedding_dim, heads, blocks", [(16, 2, 1), (15, 3, 2)])
def test_causal_attention_and_keras_round_trip(tmp_path, embedding_dim, heads, blocks):
    import tensorflow as tf
    from resumegpt.model import build_model
    tf.keras.utils.set_random_seed(42)
    model = build_model(12, context=8, embedding_dim=embedding_dim, num_heads=heads,
                        ff_dim=32, blocks=blocks, dropout=0)
    original = np.array([[1, 2, 3, 4, 5]], dtype=np.int32)
    changed_future = np.array([[1, 2, 3, 9, 10]], dtype=np.int32)
    expected = model(original, training=False).numpy()
    np.testing.assert_allclose(expected[:, :3], model(changed_future, training=False).numpy()[:, :3], atol=1e-6)
    path = tmp_path / "model.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path, compile=False)
    np.testing.assert_allclose(expected, restored(original, training=False), atol=1e-6)
    assert restored(np.array([[1, 2]], dtype=np.int32)).shape == (1, 2, 12)


@pytest.mark.parametrize("top_k", [0, 1, 20])
def test_sampling_handles_tiny_positive_temperature(top_k):
    with np.errstate(all="raise"):
        token = sample_token([0.0, 1.0, 2.0], np.random.default_rng(42),
                             temperature=1e-320, top_k=top_k)
    assert token == 2


def test_sampling_rejects_penalty_overflow_with_clear_error():
    with np.errstate(all="raise"), pytest.raises(ValueError, match="smaller value"):
        sample_token([0.0, -2.0, -3.0], np.random.default_rng(42),
                     repetition_penalty=1e308, recent=[1, 2])


def test_generation_limits_context_and_is_reproducible():
    vocab = Vocabulary(["<unk>", "my", "skills", "python"])
    contexts = []

    def model(tokens, training=False):
        contexts.append(tokens.copy())
        assert not training and tokens.shape[1] <= 3
        return np.tile([0.0, 1.0, 2.0, 3.0], (*tokens.shape, 1))

    prompt = "my skills python my skills"
    first = generate(model, vocab, prompt, context=3, num_tokens=6, top_k=0, seed=42)
    second = generate(model, vocab, prompt, context=3, num_tokens=6, top_k=0, seed=42)
    assert first == second and len(first.split()) == len(prompt.split()) + 6
    np.testing.assert_array_equal(contexts[0], [[3, 1, 2]])
    assert "<unk>" not in first


@pytest.mark.parametrize("prompt", ["", "unseenword"])
def test_generation_rejects_prompts_without_known_tokens(prompt):
    def model(*args, **kwargs):
        pytest.fail("Invalid prompts should be rejected before model inference.")

    with pytest.raises(ValueError, match="training vocabulary"):
        generate(model, Vocabulary(["<unk>", "python"]), prompt, context=3)


def test_sinusoidal_positions_match_reference_values():
    import tensorflow as tf
    from resumegpt.model import PositionalEncoding
    layer = PositionalEncoding(max_seq_length=8, embedding_dim=4)
    actual = layer(tf.zeros((1, 3, 4))).numpy()[0]
    expected = [[0, 1, 0, 1],
                [np.sin(1), np.cos(1), np.sin(0.01), np.cos(0.01)],
                [np.sin(2), np.cos(2), np.sin(0.02), np.cos(0.02)]]
    np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_positional_encoding_rejects_context_overflow():
    import tensorflow as tf
    from resumegpt.model import PositionalEncoding
    with pytest.raises(tf.errors.InvalidArgumentError, match="context length"):
        PositionalEncoding(max_seq_length=4, embedding_dim=3)(tf.zeros((1, 5, 3)))
