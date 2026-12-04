"""Deterministic word tokenization and disjoint corpus partitions."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


def words(text):
    return re.findall(r"[\w]+(?:[+#.'-][\w]+)*|[^\w\s]", text.lower())


class Vocabulary:
    """ID 0 is unknown; no padding is needed with variable-length inference."""

    def __init__(self, tokens):
        if (not isinstance(tokens, (list, tuple)) or len(tokens) < 2
                or any(not isinstance(token, str) or not token for token in tokens)
                or tokens[0] != "<unk>" or len(set(tokens)) != len(tokens)):
            raise ValueError("Vocabulary must be a list of at least two unique nonempty strings starting with <unk>.")
        self.tokens = list(tokens)
        self.lookup = {token: i for i, token in enumerate(tokens)}

    @classmethod
    def fit(cls, tokens, max_vocab=1200):
        if max_vocab < 2:
            raise ValueError("max_vocab must be at least 2.")
        ranked = sorted(Counter(tokens).items(), key=lambda pair: (-pair[1], pair[0]))
        return cls(["<unk>"] + [token for token, _ in ranked[:max_vocab - 1]])

    def encode(self, tokens):
        return [self.lookup.get(token, 0) for token in tokens]

    def save(self, path):
        Path(path).write_text(json.dumps(self.tokens, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


def windows(ids, context):
    if context < 2 or len(ids) <= context:
        raise ValueError("Each corpus partition needs more tokens than the context (minimum 2).")
    rows = np.lib.stride_tricks.sliding_window_view(np.asarray(ids, dtype=np.int32), context + 1)
    return rows[:, :-1].copy(), rows[:, 1:].copy()


def prepare(text, context=64, validation_fraction=0.2, max_vocab=1200):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    tokens = words(text)
    boundary = int(len(tokens) * (1 - validation_fraction))
    train_tokens, val_tokens = tokens[:boundary], tokens[boundary:]
    vocab = Vocabulary.fit(train_tokens, max_vocab)
    train = windows(vocab.encode(train_tokens), context)
    validation = windows(vocab.encode(val_tokens), context)
    stats = {
        "tokens": len(tokens), "split_token": boundary,
        "train_tokens": len(train_tokens), "validation_tokens": len(val_tokens),
        "train_windows": len(train[0]), "validation_windows": len(validation[0]),
        "vocabulary_size": len(vocab.tokens),
        "validation_unknown_fraction": sum(t not in vocab.lookup for t in val_tokens) / len(val_tokens),
    }
    return vocab, train, validation, stats
