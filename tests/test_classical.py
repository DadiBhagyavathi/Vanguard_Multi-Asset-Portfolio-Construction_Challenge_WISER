"""
Tests for Classical Portfolio Optimization
==========================================
Tests for src/optimization/classical_optimizer.py, constraints.py, and evaluation.py
"""

import itertools

import cvxpy as cp
import numpy as np
import pytest
from src.optimization.portfolio_model import PortfolioInput
from src.optimization.classical_optimizer import (
    MeanVarianceOptimizer,
    allocate_subset,
    brute_force_best_subset,
    compute_portfolio_stats,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def simple_portfolio_input():
    """Minimal 3-asset portfolio input for testing."""
    return PortfolioInput(
        assets=["AAPL", "MSFT", "GOOGL"],
        expected_returns=np.array([0.15, 0.12, 0.10]),
        covariance_matrix=np.array([
            [0.04, 0.02, 0.015],
            [0.02, 0.03, 0.01],
            [0.015, 0.01, 0.025]
        ]),
        risk_aversion=1.0,
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_mean_variance_weights_sum_to_one(simple_portfolio_input):
    """Optimal weights must sum to 1 (budget constraint)."""
    optimizer = MeanVarianceOptimizer(max_weight=0.5)
    solution = optimizer.solve(simple_portfolio_input)
    assert np.isclose(np.sum(solution.weights), 1.0)


def test_mean_variance_weights_non_negative(simple_portfolio_input):
    """Long-only constraint: all weights must be ≥ 0 and respect max_weight."""
    optimizer = MeanVarianceOptimizer(max_weight=0.5)
    solution = optimizer.solve(simple_portfolio_input)
    assert np.all(solution.weights >= 0.0)
    assert np.all(solution.weights <= 0.51)  # allow tiny float tolerance


def test_sharpe_ratio_positive_for_valid_portfolio(simple_portfolio_input):
    """Sharpe ratio must be positive for a portfolio with positive excess return."""
    optimizer = MeanVarianceOptimizer(max_weight=0.5)
    solution = optimizer.solve(simple_portfolio_input)
    assert solution.sharpe_ratio > 0.0


def test_allocate_subset_respects_cap_sum_and_zeros(simple_portfolio_input):
    """allocate_subset must sum to 1, respect max_weight, and zero unselected assets."""
    w = allocate_subset(simple_portfolio_input, subset=[0, 2], max_weight=0.6)
    assert w.shape == (3,)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert np.all(w >= -1e-9)
    assert w.max() <= 0.6 + 1e-6
    assert w[1] == pytest.approx(0.0, abs=1e-9)


def test_allocate_subset_infeasible_cap_raises(simple_portfolio_input):
    """Cannot sum to 1.0 with 2 assets when max_weight is 0.4."""
    with pytest.raises(ValueError, match="Infeasible"):
        allocate_subset(simple_portfolio_input, subset=[0, 1], max_weight=0.4)


def test_brute_force_agrees_with_independent_loop():
    """brute_force_best_subset must match an independent CVXPY enumeration loop."""
    problem = PortfolioInput(
        assets=["A", "B", "C", "D"],
        expected_returns=np.array([0.22, 0.14, 0.09, 0.02]),
        covariance_matrix=np.array([
            [0.09, 0.02, 0.01, 0.00],
            [0.02, 0.05, 0.01, 0.00],
            [0.01, 0.01, 0.03, 0.00],
            [0.00, 0.00, 0.00, 0.02],
        ]),
        risk_aversion=2.0,
    )
    K = 2
    max_w = 0.60
    ranked = brute_force_best_subset(problem, K=K, max_weight=max_w)
    assert len(ranked) == 6  # C(4, 2) = 6

    # Independent loop using CVXPY directly
    independent = []
    for sub in itertools.combinations(range(4), K):
        idx = list(sub)
        w_var = cp.Variable(K)
        mu_s = problem.expected_returns[idx]
        sig_s = problem.covariance_matrix[np.ix_(idx, idx)]
        prob = cp.Problem(
            cp.Minimize(problem.risk_aversion * cp.quad_form(w_var, sig_s) - mu_s @ w_var),
            [cp.sum(w_var) == 1, w_var >= 0, w_var <= max_w],
        )
        prob.solve(solver=cp.CLARABEL, verbose=False)
        w_full = np.zeros(4)
        w_full[idx] = np.clip(w_var.value, 0.0, max_w)
        st = compute_portfolio_stats(problem, w_full)
        independent.append((sub, st["utility"]))

    independent.sort(key=lambda x: -x[1])
    assert ranked[0]["indices"] == independent[0][0]
    assert ranked[0]["utility"] == pytest.approx(independent[0][1], abs=1e-6)
    for r_item, (ind_sub, ind_util) in zip(ranked, independent):
        assert r_item["indices"] == ind_sub
        assert r_item["utility"] == pytest.approx(ind_util, abs=1e-6)
