"""Deterministic seeding for random / numpy / torch."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and Torch RNGs and request deterministic algorithms.

    cuDNN nondeterminism flags are set defensively; they are inert on CPU.
    Determinism is requested in a warn-only mode so ops without a deterministic
    implementation degrade gracefully rather than aborting the process.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
