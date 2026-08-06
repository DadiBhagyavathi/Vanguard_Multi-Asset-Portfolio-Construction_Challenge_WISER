"""
Portfolio Constraints
=====================
Modular constraint definitions for portfolio optimization.
Each constraint encodes both the classical (CVXPY) form and the
QUBO penalty term, enabling reuse across classical and quantum solvers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseConstraint(ABC):
    """Abstract base class for all portfolio constraints."""

    @abstractmethod
    def to_cvxpy(self, w) -> list:
        """Return list of CVXPY constraint expressions."""
        raise NotImplementedError

    @abstractmethod
    def to_qubo_penalty(self, n_assets: int, n_bits: int = 1) -> np.ndarray:
        """Return the penalty matrix contribution to the QUBO Q matrix."""
        raise NotImplementedError


class BudgetConstraint(BaseConstraint):
    """
    Enforces that portfolio weights sum to 1.
    QUBO penalty: A * (Σ x_i - 1)^2
    """

    def __init__(self, penalty: float = 10.0) -> None:
        self.penalty = penalty

    def to_cvxpy(self, w) -> list:
        import cvxpy as cp
        return [cp.sum(w) == 1]

    def to_qubo_penalty(self, n_assets: int, n_bits: int = 1) -> np.ndarray:
        N = n_assets * n_bits
        # (Σ x_i - 1)^2 = x^T (11^T) x - 2*1^T x + 1
        # QUBO: Q[j,k] = 1 for j!=k, Q[k,k] = 1 - 2 = -1
        Q = np.ones((N, N))
        np.fill_diagonal(Q, -1.0)
        return self.penalty * Q


class CardinalityConstraint(BaseConstraint):
    """
    Enforces that exactly K assets are selected.
    QUBO penalty: B * (Σ z_i - K)^2
    """

    def __init__(self, k: int, penalty: float = 10.0) -> None:
        self.k = k
        self.penalty = penalty

    def to_cvxpy(self, w) -> list:
        # Relaxed: cardinality is approximated via L1 norm in continuous MVO
        # True cardinality requires mixed-integer programming
        return []

    def to_qubo_penalty(self, n_assets: int, n_bits: int = 1) -> np.ndarray:
        N = n_assets * n_bits
        # Selection indicator: MSB of each asset
        s = np.zeros(N)
        for i in range(n_assets):
            s[i * n_bits] = 1.0
        # (s^T x - K)^2 = x^T (ss^T) x - 2K s^T x + K^2
        Q = np.outer(s, s)
        np.fill_diagonal(Q, np.diag(Q) - 2.0 * self.k * s)
        return self.penalty * Q


class MaxWeightConstraint(BaseConstraint):
    """
    Enforces per-asset maximum weight: w_i <= w_max.
    QUBO penalty: C * Σ_i (w_i - w_max)^2
    """

    def __init__(self, max_weight: float = 0.20, penalty: float = 5.0) -> None:
        self.max_weight = max_weight
        self.penalty = penalty

    def to_cvxpy(self, w) -> list:
        return [w <= self.max_weight]

    def to_qubo_penalty(self, n_assets: int, n_bits: int = 1) -> np.ndarray:
        from src.quantum.qubo import binary_weight_matrix
        N = n_assets * n_bits
        W = binary_weight_matrix(n_assets, n_bits)
        Q = np.zeros((N, N))
        for i in range(n_assets):
            wi = W[i, :]
            Q += np.outer(wi, wi)
            np.fill_diagonal(Q, np.diag(Q) - 2.0 * self.max_weight * wi)
        return self.penalty * Q


class LongOnlyConstraint(BaseConstraint):
    """Enforces non-negative weights: w_i >= 0."""

    def to_cvxpy(self, w) -> list:
        return [w >= 0]

    def to_qubo_penalty(self, n_assets: int, n_bits: int = 1) -> np.ndarray:
        # Binary variables are naturally non-negative — no penalty needed
        return np.zeros((n_assets * n_bits, n_assets * n_bits))
