"""Tests for deterministic seeding."""

import random

import numpy as np
import pytest
import torch

from src.seeding import seed_everything


@pytest.mark.cpu
def test_torch_determinism():
    seed_everything(0)
    a = torch.randn(5)
    seed_everything(0)
    b = torch.randn(5)
    assert torch.equal(a, b)


@pytest.mark.cpu
def test_numpy_determinism():
    seed_everything(0)
    a = np.random.rand(5)
    seed_everything(0)
    b = np.random.rand(5)
    assert np.array_equal(a, b)


@pytest.mark.cpu
def test_python_random_determinism():
    seed_everything(0)
    a = [random.random() for _ in range(5)]
    seed_everything(0)
    b = [random.random() for _ in range(5)]
    assert a == b


@pytest.mark.cpu
def test_different_seeds_differ():
    seed_everything(0)
    a = torch.randn(5)
    seed_everything(1)
    b = torch.randn(5)
    assert not torch.equal(a, b)
