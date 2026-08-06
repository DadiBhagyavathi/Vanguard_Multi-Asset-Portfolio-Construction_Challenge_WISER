"""
portfolio_metrics.py
====================
Pure mathematical functions for portfolio performance measurement.

All functions are stateless and solver-agnostic — they accept raw NumPy
arrays so they can be called identically from the classical optimizer,
the QUBO evaluator, and the QAOA benchmarker in later phases.

Mathematical definitions
------------------------
Portfolio return  : R_p  = μᵀ w
Portfolio variance: σ²_p = wᵀ Σ w
Portfolio vol     : σ_p  = √(wᵀ Σ w)
Sharpe ratio      : S    = (R_p − r_f) / σ_p
Diversification   : D    = (Σ w_i σ_i) / σ_p   (weighted-avg vol / portfolio vol)
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Core quadratic metrics
# ---------------------------------------------------------------------------

def portfolio_return(weights: np.ndarray, expected_returns: np.ndarray) -> float:
    """Compute expected portfolio return: R_p = μᵀ w."""
    return float(expected_returns @ weights)


def portfolio_variance(weights: np.ndarray, covariance_matrix: np.ndarray) -> float:
    """Compute portfolio variance: σ²_p = wᵀ Σ w."""
    return float(weights @ covariance_matrix @ weights)


def portfolio_volatility(weights: np.ndarray, covariance_matrix: np.ndarray) -> float:
    """Compute portfolio volatility: σ_p = √(wᵀ Σ w)."""
    return float(np.sqrt(portfolio_variance(weights, covariance_matrix)))


# ---------------------------------------------------------------------------
# Risk-adjusted metrics
# ---------------------------------------------------------------------------

def sharpe_ratio(
    weights: np.ndarray,
    expected_returns: np.ndarray,
    covariance_matrix: np.ndarray,
    risk_free_rate: float = 0.04,
) -> float:
    """
    Compute annualised Sharpe ratio: S = (R_p − r_f) / σ_p.

    Returns 0.0 when volatility is effectively zero to avoid division by zero.
    """
    vol = portfolio_volatility(weights, covariance_matrix)
    if vol < 1e-10:
        return 0.0
    return (portfolio_return(weights, expected_returns) - risk_free_rate) / vol


def diversification_ratio(
    weights: np.ndarray,
    covariance_matrix: np.ndarray,
) -> float:
    """
    Compute the diversification ratio: D = (Σ w_i σ_i) / σ_p.

    D = 1  → fully concentrated (single asset).
    D > 1  → diversification benefit present.
    """
    asset_vols = np.sqrt(np.diag(covariance_matrix))
    weighted_avg_vol = float(weights @ asset_vols)
    port_vol = portfolio_volatility(weights, covariance_matrix)
    if port_vol < 1e-10:
        return 1.0
    return weighted_avg_vol / port_vol


# ---------------------------------------------------------------------------
# Transaction-cost and turnover
# ---------------------------------------------------------------------------

def transaction_cost_penalty(
    weights: np.ndarray,
    transaction_costs: np.ndarray,
    reference_weights: np.ndarray | None = None,
) -> float:
    """
    Compute the one-way transaction cost for moving from reference_weights to weights.

    Cost = Σ c_i |w_i − w_i^ref|

    If reference_weights is None, assumes a cash portfolio (all zeros), i.e.
    the cost of building the portfolio from scratch.
    """
    if reference_weights is None:
        reference_weights = np.zeros_like(weights)
    turnover = np.abs(weights - reference_weights)
    return float(transaction_costs @ turnover)


def portfolio_turnover(
    weights: np.ndarray,
    reference_weights: np.ndarray,
) -> float:
    """
    Compute one-way turnover: T = 0.5 × Σ |w_i − w_i^ref|.

    Ranges from 0 (no change) to 1 (complete rebalance).
    """
    return 0.5 * float(np.sum(np.abs(weights - reference_weights)))


# ---------------------------------------------------------------------------
# Constraint validation
# ---------------------------------------------------------------------------

def validate_constraints(
    weights: np.ndarray,
    tickers: list[str],
    max_weight: float = 0.20,
    min_weight: float = 0.0,
    budget_tol: float = 1e-4,
) -> dict[str, object]:
    """
    Check all standard portfolio constraints and return a structured report.

    Returns
    -------
    dict with keys:
        budget_satisfied   : bool   — weights sum to 1 within tolerance
        long_only_satisfied: bool   — all weights ≥ min_weight
        max_weight_satisfied: bool  — all weights ≤ max_weight
        weight_sum         : float  — actual sum of weights
        violations         : list[str] — human-readable violation messages
    """
    violations: list[str] = []
    weight_sum = float(np.sum(weights))

    budget_ok = abs(weight_sum - 1.0) <= budget_tol
    if not budget_ok:
        violations.append(f"Budget: weights sum to {weight_sum:.6f}, expected 1.0 ± {budget_tol}")

    long_only_ok = bool(np.all(weights >= min_weight - budget_tol))
    if not long_only_ok:
        breaches = [tickers[i] for i, w in enumerate(weights) if w < min_weight - budget_tol]
        violations.append(f"Long-only: negative weights in {breaches}")

    max_weight_ok = bool(np.all(weights <= max_weight + budget_tol))
    if not max_weight_ok:
        breaches = [tickers[i] for i, w in enumerate(weights) if w > max_weight + budget_tol]
        violations.append(f"Max-weight ({max_weight:.0%}): exceeded by {breaches}")

    return {
        "budget_satisfied": budget_ok,
        "long_only_satisfied": long_only_ok,
        "max_weight_satisfied": max_weight_ok,
        "weight_sum": weight_sum,
        "violations": violations,
        "all_satisfied": budget_ok and long_only_ok and max_weight_ok,
    }


# ---------------------------------------------------------------------------
# Benchmark comparison
# ---------------------------------------------------------------------------

def equal_weight_portfolio(n_assets: int) -> np.ndarray:
    """Return the 1/N equal-weight portfolio."""
    return np.full(n_assets, 1.0 / n_assets)


def compare_portfolios(
    weights_a: np.ndarray,
    weights_b: np.ndarray,
    labels: tuple[str, str],
    expected_returns: np.ndarray,
    covariance_matrix: np.ndarray,
    risk_free_rate: float = 0.04,
) -> dict[str, dict[str, float]]:
    """
    Return a side-by-side metric comparison for two portfolios.

    Used to compare Equal-Weight vs Optimized in the evaluation report.
    """
    def _metrics(w: np.ndarray) -> dict[str, float]:
        return {
            "expected_return": portfolio_return(w, expected_returns),
            "volatility": portfolio_volatility(w, covariance_matrix),
            "variance": portfolio_variance(w, covariance_matrix),
            "sharpe_ratio": sharpe_ratio(w, expected_returns, covariance_matrix, risk_free_rate),
            "diversification_ratio": diversification_ratio(w, covariance_matrix),
            "max_weight": float(np.max(w)),
        }

    return {labels[0]: _metrics(weights_a), labels[1]: _metrics(weights_b)}
