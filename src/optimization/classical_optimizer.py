"""
Classical Portfolio Optimizer
==============================
Solves the mean-variance portfolio optimization problem using CVXPY.
Serves as the classical baseline for benchmarking against QAOA.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np

from src.optimization.portfolio_model import PortfolioInput, PortfolioSolution


class BaseOptimizer(ABC):
    """Abstract base class for all portfolio optimizers."""

    @abstractmethod
    def solve(self, problem: PortfolioInput) -> PortfolioSolution:
        """Solve the portfolio optimization problem and return a solution."""
        raise NotImplementedError


class MeanVarianceOptimizer(BaseOptimizer):
    """
    Solves the continuous mean-variance problem:
        minimize  w^T Σ w  −  λ μ^T w
        subject to  Σ w_i = 1,  w_i ≥ 0,  w_i ≤ max_weight
    """

    def __init__(self, max_weight: float = 1.0, risk_free_rate: float = 0.04) -> None:
        self.max_weight = max_weight
        self.risk_free_rate = risk_free_rate

    def solve(self, problem: PortfolioInput) -> PortfolioSolution:
        import cvxpy as cp
        import time

        n = problem.n_assets
        mu = problem.expected_returns
        sigma = problem.covariance_matrix
        lam = problem.risk_aversion

        w = cp.Variable(n)
        objective = cp.Minimize(lam * cp.quad_form(w, sigma) - mu @ w)
        constraints = [cp.sum(w) == 1, w >= 0, w <= self.max_weight]
        prob = cp.Problem(objective, constraints)

        t0 = time.perf_counter()
        prob.solve(solver=cp.CLARABEL, verbose=False)
        elapsed = time.perf_counter() - t0

        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w.value is None:
            weights = np.full(n, 1.0 / n)
        else:
            weights = np.clip(w.value, 0.0, self.max_weight)
            total = weights.sum()
            weights = weights / total if total > 1e-9 else np.full(n, 1.0 / n)

        exp_return = float(mu @ weights)
        variance = float(weights @ sigma @ weights)
        volatility = float(np.sqrt(max(variance, 0.0)))
        sharpe = (exp_return - self.risk_free_rate) / volatility if volatility > 1e-12 else 0.0

        return PortfolioSolution(
            assets=problem.assets,
            weights=weights,
            expected_return=exp_return,
            volatility=volatility,
            sharpe_ratio=sharpe,
            solver="MeanVariance",
            metadata={"status": prob.status, "elapsed_sec": elapsed, "risk_aversion": lam},
        )


class EfficientFrontierOptimizer(BaseOptimizer):
    """
    Computes the efficient frontier by sweeping over risk-aversion values.
    Returns a list of PortfolioSolution objects, one per lambda value.
    """

    def __init__(self, n_points: int = 50, max_weight: float = 1.0) -> None:
        self.n_points = n_points
        self.max_weight = max_weight

    def solve(self, problem: PortfolioInput) -> list[PortfolioSolution]:
        lambdas = np.logspace(-2, 2, self.n_points)
        solutions = []
        for lam in lambdas:
            p = PortfolioInput(
                assets=problem.assets,
                expected_returns=problem.expected_returns,
                covariance_matrix=problem.covariance_matrix,
                risk_aversion=float(lam),
            )
            sol = MeanVarianceOptimizer(max_weight=self.max_weight).solve(p)
            solutions.append(sol)
        return solutions


# ---------------------------------------------------------------------------
# Subset allocation & exact brute-force baseline (Task 3)
# ---------------------------------------------------------------------------

def _resolve_subset_indices(
    problem: PortfolioInput,
    subset: Sequence[int | str] | np.ndarray,
) -> list[int]:
    """Convert a sequence of asset indices or ticker names into validated indices."""
    items = list(subset)
    if not items:
        raise ValueError("subset must contain at least one asset")

    n = problem.n_assets
    indices: list[int] = []
    for item in items:
        if isinstance(item, str):
            if item not in problem.assets:
                raise ValueError(f"Unknown asset ticker '{item}'")
            idx = problem.assets.index(item)
        else:
            idx = int(item)
            if idx < 0 or idx >= n:
                raise ValueError(f"Asset index {idx} out of range [0, {n - 1}]")
        if idx in indices:
            raise ValueError(f"Duplicate asset index {idx} in subset")
        indices.append(idx)
    return indices


def compute_portfolio_stats(
    problem: PortfolioInput,
    weights: np.ndarray,
    risk_free_rate: float = 0.04,
) -> dict[str, float]:
    """
    Compute Markowitz utility, return, volatility, and Sharpe ratio for weights.

    Utility is defined as:  U(w) = mu^T w - lam * (w^T Sigma w),
    which equals the negative of the minimization objective.
    """
    mu = problem.expected_returns
    sigma = problem.covariance_matrix
    lam = problem.risk_aversion

    exp_return = float(mu @ weights)
    variance = float(weights @ sigma @ weights)
    volatility = float(np.sqrt(max(variance, 0.0)))
    utility = exp_return - lam * variance
    sharpe = (exp_return - risk_free_rate) / volatility if volatility > 1e-12 else 0.0
    return {
        "expected_return": exp_return,
        "volatility": volatility,
        "sharpe_ratio": sharpe,
        "utility": utility,
    }


def allocate_subset(
    problem: PortfolioInput,
    subset: Sequence[int | str] | np.ndarray,
    max_weight: float = 0.40,
) -> np.ndarray:
    """
    Solve exact continuous mean-variance optimization on a chosen asset subset.

    Why separate selection from allocation?
    --------------------------------------
    Quantum hardware/QAOA only needs 1 qubit per asset to pick WHICH K assets
    to hold. Once the K assets are chosen, the weight allocation problem is a
    tiny K-variable convex quadratic program that CVXPY solves to global
    optimality in <1 ms while strictly respecting sum(w) == 1 and w <= max_weight.

    Returns
    -------
    ndarray of shape (n_assets,) with zeros outside ``subset``.
    """
    import cvxpy as cp

    problem.validate()
    indices = _resolve_subset_indices(problem, subset)
    k = len(indices)

    if max_weight <= 0.0 or max_weight > 1.0:
        raise ValueError(f"max_weight must be in (0, 1], got {max_weight}")
    if k * max_weight < 1.0 - 1e-9:
        raise ValueError(
            f"Infeasible: {k} assets with max_weight={max_weight} cannot sum to 1.0"
        )

    mu_sub = problem.expected_returns[indices]
    sigma_sub = problem.covariance_matrix[np.ix_(indices, indices)]
    sigma_sub = 0.5 * (sigma_sub + sigma_sub.T)
    lam = problem.risk_aversion

    w_sub = cp.Variable(k)
    objective = cp.Minimize(lam * cp.quad_form(w_sub, sigma_sub) - mu_sub @ w_sub)
    constraints = [cp.sum(w_sub) == 1, w_sub >= 0, w_sub <= max_weight]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w_sub.value is None:
        w_opt = np.full(k, 1.0 / k)
    else:
        w_opt = np.clip(np.asarray(w_sub.value, dtype=float), 0.0, max_weight)
        total = float(w_opt.sum())
        w_opt = w_opt / total if total > 1e-12 else np.full(k, 1.0 / k)

    full_weights = np.zeros(problem.n_assets, dtype=float)
    full_weights[indices] = w_opt
    return full_weights


def brute_force_best_subset(
    problem: PortfolioInput,
    K: int,
    max_weight: float = 0.40,
    risk_free_rate: float = 0.04,
) -> list[dict[str, Any]]:
    """
    Enumerate all C(n, K) asset subsets, allocate each with CVXPY, and rank by utility.

    Why we need this baseline:
    --------------------------
    Continuous Markowitz has NO cardinality constraint, so comparing a K-asset
    solver against continuous Markowitz mixes two different feasible sets.
    Enumerating all C(n, K) subsets gives the TRUE exact optimal K-asset
    benchmark for small universes (e.g., C(10, 3) = 120 subsets).
    """
    problem.validate()
    n = problem.n_assets
    if K < 1 or K > n:
        raise ValueError(f"K must be in [1, {n}], got {K}")
    if K * max_weight < 1.0 - 1e-9:
        raise ValueError(
            f"Infeasible: K={K} assets with max_weight={max_weight} cannot sum to 1.0"
        )

    ranked: list[dict[str, Any]] = []
    for subset in itertools.combinations(range(n), K):
        weights = allocate_subset(problem, subset, max_weight=max_weight)
        stats = compute_portfolio_stats(problem, weights, risk_free_rate=risk_free_rate)
        ranked.append({
            "rank": 0,
            "indices": subset,
            "assets": [problem.assets[i] for i in subset],
            "weights": weights,
            "utility": stats["utility"],
            "expected_return": stats["expected_return"],
            "volatility": stats["volatility"],
            "sharpe_ratio": stats["sharpe_ratio"],
        })

    # Highest Markowitz utility (mu^T w - lam * w^T Sigma w) comes first
    ranked.sort(key=lambda item: (-item["utility"], -item["sharpe_ratio"], item["indices"]))
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    return ranked
