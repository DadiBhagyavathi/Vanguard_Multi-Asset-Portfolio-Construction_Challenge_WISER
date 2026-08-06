"""
Tests for Classical Portfolio Optimization
==========================================
Tests for src/optimization/classical_optimizer.py, constraints.py, and evaluation.py
"""

import numpy as np
import pytest
from src.optimization.portfolio_model import PortfolioInput
from src.optimization.classical_optimizer import MeanVarianceOptimizer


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
