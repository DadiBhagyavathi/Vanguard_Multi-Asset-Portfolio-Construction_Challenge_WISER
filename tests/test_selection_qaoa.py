"""
Tests for src/quantum/selection_qaoa.py (SelectKQAOASolver, XY mixer, CVaR)
"""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector

from src.optimization.portfolio_model import PortfolioInput
from src.quantum.ising import IsingModel, ising_energy, qubo_to_ising
from src.quantum.selection_qaoa import (
    SelectKQAOAConfig,
    SelectKQAOASolver,
    apply_xy_ring_mixer,
    build_selection_qaoa_circuit,
    cvar_energy,
    dicke_statevector,
)
from src.quantum.selection_qubo import build_selection_qubo


@pytest.fixture
def small_problem() -> PortfolioInput:
    mu = np.array([0.30, 0.22, 0.12, 0.04])
    sigma = np.array([
        [0.10, 0.03, 0.01, 0.00],
        [0.03, 0.08, 0.02, 0.00],
        [0.01, 0.02, 0.05, 0.01],
        [0.00, 0.00, 0.01, 0.03],
    ])
    return PortfolioInput(
        assets=["A", "B", "C", "D"],
        expected_returns=mu,
        covariance_matrix=sigma,
        risk_aversion=2.0,
    )


def test_xy_mixer_conserves_hamming_weight(small_problem):
    """Ideal statevector after Dicke init + cost + XY ring mixer must have zero weight != K."""
    K = 2
    n = small_problem.n_assets
    Q = build_selection_qubo(small_problem, K=K, risk_aversion=2.0)
    model = qubo_to_ising(Q)

    gamma = ParameterVector("g", 2)
    beta = ParameterVector("b", 2)
    qc = build_selection_qaoa_circuit(
        model, K=K, gamma=gamma, beta=beta, variant="xy", measure=False
    )
    bound = qc.assign_parameters({
        gamma[0]: 0.43,
        gamma[1]: 0.91,
        beta[0]: 0.37,
        beta[1]: 0.62,
    })

    sv = Statevector.from_instruction(bound)
    probs = sv.probabilities()
    infeasible_prob = sum(
        float(probs[idx]) for idx in range(2 ** n) if idx.bit_count() != K
    )
    assert infeasible_prob < 1e-12
    assert sum(float(probs[idx]) for idx in range(2 ** n) if idx.bit_count() == K) == pytest.approx(1.0, abs=1e-12)


def test_apply_xy_ring_mixer_preserves_weight_from_single_basis_state():
    """Applying XY ring mixer directly to |0101> (weight 2) keeps weight == 2."""
    from qiskit import QuantumCircuit

    n, K = 5, 2
    qc = QuantumCircuit(n)
    qc.x(0)
    qc.x(2)
    apply_xy_ring_mixer(qc, beta_k=0.75, n_qubits=n)
    sv = Statevector.from_instruction(qc)
    probs = sv.probabilities()
    infeasible_prob = sum(float(probs[idx]) for idx in range(2 ** n) if idx.bit_count() != K)
    assert infeasible_prob < 1e-12


def test_cvar_energy_on_hand_made_counts_dict():
    """Verify CVaR energy against exact hand-calculated tail averages."""
    # 2-spin model with zero coupling and fields h = [1.0, 2.0], offset = 0
    # Bitstring (q1 q0) -> spins [s0, s1]:
    #   '00' -> s=[+1, +1] -> E = +1 + 2 = +3.0
    #   '01' -> s=[-1, +1] -> E = -1 + 2 = +1.0
    #   '10' -> s=[+1, -1] -> E = +1 - 2 = -1.0
    #   '11' -> s=[-1, -1] -> E = -1 - 2 = -3.0
    model = IsingModel(h=np.array([1.0, 2.0]), J=np.zeros((2, 2)), offset=0.0, n_spins=2)
    assert ising_energy(model, np.array([-1.0, -1.0])) == pytest.approx(-3.0)

    counts = {
        "11": 2,  # E = -3.0
        "10": 2,  # E = -1.0
        "01": 2,  # E = +1.0
        "00": 2,  # E = +3.0
    }  # 8 shots total

    # alpha = 0.25 -> best 2 shots -> both are -3.0 -> CVaR = -3.0
    assert cvar_energy(counts, model, alpha=0.25) == pytest.approx(-3.0)
    # alpha = 0.50 -> best 4 shots -> two at -3.0 and two at -1.0 -> mean = -2.0
    assert cvar_energy(counts, model, alpha=0.50) == pytest.approx(-2.0)
    # alpha = 1.00 -> all 8 shots -> mean = 0.0
    assert cvar_energy(counts, model, alpha=1.00) == pytest.approx(0.0)


def test_solver_xy_returns_exact_k_assets(small_problem):
    """SelectKQAOASolver with variant='xy' must return exactly K assets and feasible weights."""
    K = 2
    max_w = 0.65
    cfg = SelectKQAOAConfig(
        cardinality=K,
        max_weight=max_w,
        risk_aversion=2.0,
        variant="xy",
        objective="cvar",
        alpha=0.25,
        p_layers=1,
        shots=256,
        max_iter=15,
        n_starts=1,
        top_n=3,
        seed=42,
    )
    sol = SelectKQAOASolver(cfg).solve(small_problem)
    assert sol.metadata["feasible_fraction"] == pytest.approx(1.0)
    assert sol.metadata["raw_feasible"] is True
    assert int(np.sum(sol.weights > 1e-6)) == K
    assert sol.weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert sol.weights.max() <= max_w + 1e-6
    assert len(sol.metadata["shortlist"]) >= 1


def test_solver_penalty_x_and_mean_objective(small_problem):
    """penalty_x with objective='mean' runs end-to-end and populates shortlist."""
    cfg = SelectKQAOAConfig(
        cardinality=2,
        max_weight=0.65,
        risk_aversion=2.0,
        variant="penalty_x",
        objective="mean",
        p_layers=1,
        shots=256,
        max_iter=15,
        n_starts=1,
        top_n=3,
        seed=42,
    )
    sol = SelectKQAOASolver(cfg).solve(small_problem)
    assert 0.0 <= sol.metadata["feasible_fraction"] <= 1.0
    assert sol.weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert sol.weights.max() <= 0.65 + 1e-6
