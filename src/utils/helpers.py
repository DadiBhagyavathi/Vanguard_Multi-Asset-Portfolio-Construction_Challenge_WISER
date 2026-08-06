"""
Shared Helpers
==============
General-purpose utility functions used across multiple modules.
"""

from __future__ import annotations

import json
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def set_global_seed(seed: int) -> None:
    """Set random seeds for numpy and Python's random module for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def save_json(data: dict, path: str | Path) -> None:
    """Save a dictionary to a JSON file, creating parent directories if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str | Path) -> dict:
    """Load a JSON file and return as a dictionary."""
    with open(path) as f:
        return json.load(f)


@contextmanager
def timer(label: str = ""):
    """Context manager that prints elapsed time for a code block."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    print(f"[{label}] elapsed: {elapsed:.4f}s")


def validate_weights(weights: np.ndarray, tol: float = 1e-6) -> bool:
    """
    Check that portfolio weights are valid: sum to 1 and all non-negative.

    Parameters
    ----------
    weights : ndarray (n_assets,)
    tol : float — numerical tolerance for sum-to-one check

    Returns
    -------
    bool — True if valid

    Raises
    ------
    ValueError if weights are negative or do not sum to 1.
    """
    if np.any(weights < -tol):
        raise ValueError(f"Weights contain negative values: min={weights.min():.6f}")
    total = weights.sum()
    if abs(total - 1.0) > tol:
        raise ValueError(f"Weights do not sum to 1: sum={total:.6f}")
    return True
