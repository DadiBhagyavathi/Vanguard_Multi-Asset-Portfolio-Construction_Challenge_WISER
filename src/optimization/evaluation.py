"""
Portfolio Evaluation
====================
Computes performance metrics for any portfolio solution, enabling
standardized comparison between classical and quantum solvers.
"""

from __future__ import annotations

import numpy as np

from src.optimization.portfolio_model import PortfolioInput, PortfolioSolution


def compute_sharpe_ratio(
    weights: np.ndarray,
    expected_returns: np.ndarray,
    covariance_matrix: np.ndarray,
    risk_free_rate: float = 0.04,
) -> float:
    exp_return = float(expected_returns @ weights)
    variance = float(weights @ covariance_matrix @ weights)
    volatility = float(np.sqrt(max(variance, 0.0)))
    return (exp_return - risk_free_rate) / volatility if volatility > 1e-12 else 0.0


def compute_portfolio_variance(
    weights: np.ndarray,
    covariance_matrix: np.ndarray,
) -> float:
    return float(weights @ covariance_matrix @ weights)


def evaluate_solution(
    solution: PortfolioSolution,
    problem: PortfolioInput,
    risk_free_rate: float = 0.04,
) -> dict[str, float]:
    w = solution.weights
    mu = problem.expected_returns
    sigma = problem.covariance_matrix

    exp_return = float(mu @ w)
    variance = compute_portfolio_variance(w, sigma)
    volatility = float(np.sqrt(max(variance, 0.0)))
    sharpe = compute_sharpe_ratio(w, mu, sigma, risk_free_rate)

    asset_vols = np.sqrt(np.diag(sigma))
    weighted_avg_vol = float(w @ asset_vols)
    diversification = weighted_avg_vol / volatility if volatility > 1e-12 else 1.0

    herfindahl = float(np.sum(w ** 2))

    return {
        "expected_return": round(exp_return, 6),
        "volatility": round(volatility, 6),
        "sharpe_ratio": round(sharpe, 6),
        "variance": round(variance, 6),
        "diversification_ratio": round(diversification, 6),
        "herfindahl_index": round(herfindahl, 6),
        "n_assets_selected": int(np.sum(w > 0.01)),
    }
