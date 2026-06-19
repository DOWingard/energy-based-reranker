"""Shared test fixtures: tiny synthetic corpus/queries/qrels, toy scorer, tiny
encoder + tokenizer, fixed score tensors, and an autouse seed.

Everything here is hermetic and offline. No model or dataset is downloaded; the
tiny encoder is constructed from a small config and the tokenizer from a
hand-written vocab in a temp dir.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn as nn

from src.seeding import seed_everything


# A small word list chosen so BM25 lexical ordering over the corpus is predictable.
_VOCAB_WORDS = [
    "the", "a", "cat", "cats", "dog", "dogs", "sat", "on", "mat", "mats",
    "red", "warm", "pets", "love", "quantum", "physics", "mechanics", "hard",
    "and", "are", "is", "of", "to", "in", "fish", "bird", "tree", "water",
    "sky", "blue", "green", "fast", "slow", "big", "small", "run", "jump",
]

# WordPiece special tokens must lead the vocab file.
_SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


@pytest.fixture(autouse=True)
def seed_all():
    """Seed every RNG before each test for reproducibility."""
    seed_everything(0)


@pytest.fixture
def tiny_corpus():
    """~6 docs with hand-chosen lexical overlap so BM25 ordering is predictable."""
    return {
        "d1": {"title": "cats", "text": "the cat sat on the mat"},
        "d2": {"title": "pets", "text": "dogs and cats are pets"},
        "d3": {"title": "physics", "text": "quantum physics is hard"},
        "d4": {"title": "mat", "text": "the mat was red"},
        "d5": {"title": "warm", "text": "cats love warm mats"},
        "d6": {"title": "mechanics", "text": "physics quantum mechanics"},
    }


@pytest.fixture
def tiny_queries():
    """~3 queries."""
    return {
        "q1": "cats on the mat",
        "q2": "quantum physics",
        "q3": "red mat",
    }


@pytest.fixture
def tiny_qrels():
    """Relevance labels chosen so nDCG@10 has a known closed form on q1.

    q1 has two relevant docs (d1 graded 2, d5 graded 1); the remainder are
    non-relevant, giving a computable ideal DCG.
    """
    return {
        "q1": {"d1": 2, "d5": 1},
        "q2": {"d3": 1, "d6": 1},
        "q3": {"d4": 1},
    }


@pytest.fixture
def fixed_scores():
    """Hand-set score tensors for analytic loss checks."""
    return {
        "pos_scores": torch.tensor([2.0]),
        "neg_scores": torch.tensor([[1.0, 0.0]]),
    }


class _ToyScorer(nn.Module):
    """Deterministic 2-layer module mapping a tiny feature vector to a scalar.

    Used wherever only the objective math is under test, so no transformer is
    needed and tests stay sub-second.
    """

    def __init__(self, in_dim: int = 4, hidden: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.Tanh()
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x))).squeeze(-1)


@pytest.fixture
def toy_scorer():
    """Seeded 2-layer scorer (feature vector -> scalar)."""
    seed_everything(0)
    return _ToyScorer()


def _write_vocab(tmp_path) -> str:
    vocab = _SPECIAL_TOKENS + _VOCAB_WORDS
    vocab_path = os.path.join(str(tmp_path), "vocab.txt")
    with open(vocab_path, "w", encoding="utf-8") as f:
        f.write("\n".join(vocab) + "\n")
    return vocab_path


@pytest.fixture
def tiny_vocab_size():
    return len(_SPECIAL_TOKENS) + len(_VOCAB_WORDS)


@pytest.fixture
def tiny_tokenizer(tmp_path):
    """A real fast tokenizer built from a hand-written vocab in a temp dir."""
    from transformers import BertTokenizerFast

    vocab_path = _write_vocab(tmp_path)
    return BertTokenizerFast(vocab_file=vocab_path)


@pytest.fixture
def tiny_encoder(tiny_vocab_size):
    """A genuinely tiny random-init AutoModelForSequenceClassification (num_labels=1).

    hidden 32, 2 layers, 2 heads. CPU only; for model-plumbing tests that need a
    real forward pass shape.
    """
    from transformers import AutoModelForSequenceClassification, BertConfig

    seed_everything(0)
    config = BertConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        vocab_size=tiny_vocab_size,
        max_position_embeddings=64,
        type_vocab_size=2,
        pad_token_id=0,
    )
    config.num_labels = 1
    return AutoModelForSequenceClassification.from_config(config=config)
