"""
Tests for src/quantum/selection_qubo.py (1-qubit-per-asset selection QUBO)
"""

from __future__ import annotations

import numpy as np
import pytest

from src.optimization.portfolio_model import PortfolioInput
from src.quantum.ising import ising_to_qubo, qubo_to_ising
from src.quantum.selection_qubo import (
    build_selection_qubo,
    compute_selection_penalty,
    selection_objective,
    verify_selection_energy_table,
)


@pytest.fixture
def sample_problem() -> PortfolioInput:
    mu = np.array([0.30, 0.20, 0.12, 0.05, -0.02])
    sigma = np.array([
        [0.10, 0.03, 0.01, 0.00, 0.00],
        [0.03, 0.08, 0.02, 0.00, 0.00],
        [0.01, 0.02, 0.05, 0.01, 0.00],
        [0.00, 0.00, 0.01, 0.03, 0.00],
        [0.00, 0.00, 0.00, 0.00, 0.04],
    ])
    return PortfolioInput(
        assets=["A", "B", "C", "D", "E"],
        expected_returns=mu,
        covariance_matrix=sigma,
        risk_aversion=2.0,
    )


def test_selection_qubo_shape_and_symmetry(sample_problem):
    Q = build_selection_qubo(sample_problem, K=3, risk_aversion=2.0)
    assert Q.shape == (5, 5)
    np.testing.assert_allclose(Q, Q.T, atol=1e-12)


def test_ising_round_trip_and_energy_table(sample_problem):
    """QUBO -> Ising -> QUBO round trip and full 2^n energy-table check."""
    Q = build_selection_qubo(sample_problem, K=3, risk_aversion=2.0)
    model = qubo_to_ising(Q)
    Q_back = ising_to_qubo(model)
    np.testing.assert_allclose(Q_back, Q, atol=1e-10)

    report = verify_selection_energy_table(sample_problem, K=3, risk_aversion=2.0)
    assert report["n_states"] == 32
    assert report["max_ising_qubo_diff"] < 1e-10
    assert report["max_no_offset_diff"] < 1e-10
    assert report["max_f_qubo_diff"] < 1e-10
    assert report["min_state_is_feasible"] is True
    assert report["best_cardinality"] == 3
    assert report["passed"] is True


@pytest.mark.parametrize("K", [1, 2, 3, 4])
def test_min_energy_state_feasible_across_K(sample_problem, K):
    report = verify_selection_energy_table(sample_problem, K=K, risk_aversion=2.0)
    assert report["min_state_is_feasible"] is True
    assert report["passed"] is True


def test_penalty_bound_has_no_artificial_floor():
    p = PortfolioInput(
        assets=["A", "B", "C"],
        expected_returns=np.array([0.02, 0.01, 0.005]),
        covariance_matrix=np.eye(3) * 0.01,
        risk_aversion=1.0,
    )
    pen = compute_selection_penalty(p, K=2, risk_aversion=1.0, penalty_mult=2.0)
    expected = 2.0 * (0.02 / 2.0 + 1.0 * 0.01 / 4.0)
    assert pen == pytest.approx(expected, rel=1e-9)
    assert pen < 1.0


def test_selection_objective_matches_qubo_plus_constant(sample_problem):
    K = 3
    Q = build_selection_qubo(sample_problem, K=K, risk_aversion=2.0)
    P = compute_selection_penalty(sample_problem, K=K, risk_aversion=2.0)
    z = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    assert selection_objective(sample_problem, z, K=K, risk_aversion=2.0) == pytest.approx(
        float(z @ Q @ z) + P * (K ** 2), abs=1e-12
    )
