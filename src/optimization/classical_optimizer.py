"""
Classical Portfolio Optimizer
==============================
Solves the mean-variance portfolio optimization problem using CVXPY.
Serves as the classical baseline for benchmarking against QAOA.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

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
