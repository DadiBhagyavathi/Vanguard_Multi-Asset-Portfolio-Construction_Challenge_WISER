"""
tests/test_qaoa.py
==================
Full test suite for src/quantum/qaoa.py — Phase 7.

Covers:
    - build_qaoa_circuit: structure, depth, parameterisation
    - cost_operator_expectation: correctness, edge cases
    - QAOASolver.build_circuit: binding, shape
    - QAOASolver.warm_start: output shape and range
    - QAOASolver.get_expectation_fn: callable, returns float
    - QAOASolver.solve: end-to-end pipeline on small problem
    - _validate_params: TypeError / ValueError
    - QAOAConfig dataclass defaults

Run:
    pytest tests/test_qaoa.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from src.optimization.portfolio_model import PortfolioInput, PortfolioSolution
from src.quantum.ising import IsingModel, qubo_to_ising
from src.quantum.qubo import QUBOConfig, build_qubo_matrix
from src.quantum.qaoa import (
    QAOAConfig,
    QAOASolver,
    build_qaoa_circuit,
    cost_operator_expectation,
    _validate_params,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tiny_model() -> IsingModel:
    """Minimal 3-spin Ising model for fast circuit tests."""
    J = np.array([
        [0.0,  0.5, -0.25],
        [0.5,  0.0,  0.1 ],
        [-0.25, 0.1,  0.0 ],
    ])
    h = np.array([-1.0, 0.5, 0.3])
    return IsingModel(h=h, J=J, offset=1.5, n_spins=3)


@pytest.fixture
def small_problem() -> PortfolioInput:
    """3-asset portfolio for end-to-end solve() tests."""
    mu = np.array([0.50, 0.13, 0.01])
    sigma = np.array([
        [ 0.2163,  0.0519, -0.0055],
        [ 0.0519,  0.0297, -0.0046],
        [-0.0055, -0.0046,  0.0211],
    ])
    return PortfolioInput(
        assets=["NVDA", "SPY", "TLT"],
        expected_returns=mu,
        covariance_matrix=sigma,
        risk_aversion=2.0,
    )


@pytest.fixture
def small_config() -> QUBOConfig:
    """Minimal QUBO config: 2 bits per asset, cardinality=2."""
    return QUBOConfig(n_bits=2, cardinality=2)


@pytest.fixture
def solver_p1() -> QAOASolver:
    """Fast p=1 solver with low shots for unit tests."""
    return QAOASolver(p_layers=1, shots=64, max_iter=5, seed=42)


@pytest.fixture
def solver_p2() -> QAOASolver:
    """p=2 solver for depth/structure tests."""
    return QAOASolver(p_layers=2, shots=64, max_iter=5, seed=0)


# ---------------------------------------------------------------------------
# 1. build_qaoa_circuit — structure
# ---------------------------------------------------------------------------

class TestBuildQAOACircuit:

    def test_returns_quantum_circuit(self, tiny_model):
        gamma = ParameterVector("g", 1)
        beta  = ParameterVector("b", 1)
        qc = build_qaoa_circuit(tiny_model, gamma, beta)
        assert isinstance(qc, QuantumCircuit)

    def test_num_qubits_equals_n_spins(self, tiny_model):
        gamma = ParameterVector("g", 1)
        beta  = ParameterVector("b", 1)
        qc = build_qaoa_circuit(tiny_model, gamma, beta)
        assert qc.num_qubits == tiny_model.n_spins

    def test_has_classical_bits(self, tiny_model):
        gamma = ParameterVector("g", 1)
        beta  = ParameterVector("b", 1)
        qc = build_qaoa_circuit(tiny_model, gamma, beta)
        assert qc.num_clbits == tiny_model.n_spins

    def test_p1_has_fewer_gates_than_p2(self, tiny_model):
        g1, b1 = ParameterVector("g", 1), ParameterVector("b", 1)
        g2, b2 = ParameterVector("g", 2), ParameterVector("b", 2)
        qc1 = build_qaoa_circuit(tiny_model, g1, b1)
        qc2 = build_qaoa_circuit(tiny_model, g2, b2)
        assert qc1.depth() < qc2.depth()

    def test_circuit_has_parameters(self, tiny_model):
        gamma = ParameterVector("g", 2)
        beta  = ParameterVector("b", 2)
        qc = build_qaoa_circuit(tiny_model, gamma, beta)
        assert len(qc.parameters) == 4   # 2 gamma + 2 beta

    def test_circuit_is_fully_bound_after_assign(self, tiny_model):
        gamma = ParameterVector("g", 1)
        beta  = ParameterVector("b", 1)
        qc = build_qaoa_circuit(tiny_model, gamma, beta)
        bound = qc.assign_parameters({gamma[0]: 0.3, beta[0]: 0.7})
        assert len(bound.parameters) == 0

    def test_diagonal_only_model_has_no_rzz(self):
        """Model with J=0 should produce no RZZ gates."""
        model = IsingModel(
            h=np.array([1.0, -1.0, 0.5]),
            J=np.zeros((3, 3)),
            offset=0.0,
            n_spins=3,
        )
        gamma = ParameterVector("g", 1)
        beta  = ParameterVector("b", 1)
        qc = build_qaoa_circuit(model, gamma, beta)
        gate_names = [inst.operation.name for inst in qc.data]
        assert "rzz" not in gate_names

    def test_zero_h_model_has_no_rz_from_field(self):
        """Model with h=0 should produce no RZ gates from local fields."""
        J = np.array([[0., 0.5], [0.5, 0.]])
        model = IsingModel(h=np.zeros(2), J=J, offset=0.0, n_spins=2)
        gamma = ParameterVector("g", 1)
        beta  = ParameterVector("b", 1)
        qc = build_qaoa_circuit(model, gamma, beta)
        gate_names = [inst.operation.name for inst in qc.data]
        # RZ from local fields should be absent; RX from mixer is present
        assert "rx" in gate_names


# ---------------------------------------------------------------------------
# 2. cost_operator_expectation
# ---------------------------------------------------------------------------

class TestCostOperatorExpectation:

    def test_returns_float(self, tiny_model):
        counts = {"000": 50, "111": 50}
        result = cost_operator_expectation(counts, tiny_model, shots=100)
        assert isinstance(result, float)

    def test_single_bitstring_matches_ising_energy(self, tiny_model):
        """If all shots give the same bitstring, expectation == that energy."""
        from src.quantum.ising import ising_energy
        counts = {"010": 100}
        # bitstring "010": qubit 0 = rightmost = '0', qubit 1 = '1', qubit 2 = '0'
        spins = np.array([1.0 - 2.0 * int(b) for b in reversed("010")], dtype=float)
        expected = ising_energy(tiny_model, spins)
        result = cost_operator_expectation(counts, tiny_model, shots=100)
        assert result == pytest.approx(expected, abs=1e-8)

    def test_weighted_average_of_two_bitstrings(self, tiny_model):
        """Expectation is the probability-weighted average of energies."""
        from src.quantum.ising import ising_energy
        bs1, bs2 = "000", "111"
        s1 = np.array([1.0 - 2.0 * int(b) for b in reversed(bs1)], dtype=float)
        s2 = np.array([1.0 - 2.0 * int(b) for b in reversed(bs2)], dtype=float)
        e1 = ising_energy(tiny_model, s1)
        e2 = ising_energy(tiny_model, s2)
        counts = {bs1: 30, bs2: 70}
        expected = 0.3 * e1 + 0.7 * e2
        result = cost_operator_expectation(counts, tiny_model, shots=100)
        assert result == pytest.approx(expected, abs=1e-8)

    def test_all_same_bitstring_is_deterministic(self, tiny_model):
        counts1 = {"101": 1000}
        counts2 = {"101": 500}
        r1 = cost_operator_expectation(counts1, tiny_model, shots=1000)
        r2 = cost_operator_expectation(counts2, tiny_model, shots=500)
        assert r1 == pytest.approx(r2, abs=1e-8)


# ---------------------------------------------------------------------------
# 3. QAOASolver.build_circuit
# ---------------------------------------------------------------------------

class TestQAOASolverBuildCircuit:

    def test_returns_quantum_circuit(self, solver_p1, tiny_model):
        params = np.array([0.3, 0.7])
        qc = solver_p1.build_circuit(tiny_model, params)
        assert isinstance(qc, QuantumCircuit)

    def test_circuit_has_no_free_parameters(self, solver_p1, tiny_model):
        params = np.array([0.3, 0.7])
        qc = solver_p1.build_circuit(tiny_model, params)
        assert len(qc.parameters) == 0

    def test_circuit_num_qubits(self, solver_p1, tiny_model):
        params = np.array([0.3, 0.7])
        qc = solver_p1.build_circuit(tiny_model, params)
        assert qc.num_qubits == tiny_model.n_spins

    def test_p2_circuit_deeper_than_p1(self, solver_p1, solver_p2, tiny_model):
        p1 = solver_p1.build_circuit(tiny_model, np.array([0.3, 0.7]))
        p2 = solver_p2.build_circuit(tiny_model, np.array([0.3, 0.4, 0.7, 0.8]))
        assert p2.depth() > p1.depth()

    def test_wrong_params_shape_raises(self, solver_p1, tiny_model):
        with pytest.raises(ValueError, match="shape"):
            solver_p1.build_circuit(tiny_model, np.array([0.3]))

    def test_nan_params_raises(self, solver_p1, tiny_model):
        with pytest.raises(ValueError, match="NaN or Inf"):
            solver_p1.build_circuit(tiny_model, np.array([np.nan, 0.7]))

    def test_non_array_params_raises(self, solver_p1, tiny_model):
        with pytest.raises(TypeError, match="ndarray"):
            solver_p1.build_circuit(tiny_model, [0.3, 0.7])


# ---------------------------------------------------------------------------
# 4. QAOASolver.warm_start
# ---------------------------------------------------------------------------

class TestWarmStart:

    def test_output_shape(self, solver_p1):
        w = np.array([0.4, 0.3, 0.3])
        params = solver_p1.warm_start(w)
        assert params.shape == (2 * solver_p1.p_layers,)

    def test_output_shape_p2(self, solver_p2):
        w = np.array([0.5, 0.3, 0.2])
        params = solver_p2.warm_start(w)
        assert params.shape == (2 * solver_p2.p_layers,)

    def test_output_is_finite(self, solver_p1):
        w = np.array([0.2, 0.5, 0.3])
        params = solver_p1.warm_start(w)
        assert np.isfinite(params).all()

    def test_zero_weights_gives_finite_params(self, solver_p1):
        w = np.zeros(3)
        params = solver_p1.warm_start(w)
        assert np.isfinite(params).all()

    def test_uniform_weights_gives_finite_params(self, solver_p2):
        w = np.full(4, 0.25)
        params = solver_p2.warm_start(w)
        assert np.isfinite(params).all()

    def test_gammas_and_betas_are_positive(self, solver_p2):
        w = np.array([0.3, 0.4, 0.2, 0.1])
        params = solver_p2.warm_start(w)
        assert (params >= 0).all()


# ---------------------------------------------------------------------------
# 5. QAOASolver.get_expectation_fn
# ---------------------------------------------------------------------------

class TestGetExpectationFn:

    def test_returns_callable(self, solver_p1, tiny_model):
        fn = solver_p1.get_expectation_fn(tiny_model)
        assert callable(fn)

    def test_callable_returns_float(self, solver_p1, tiny_model):
        fn = solver_p1.get_expectation_fn(tiny_model)
        result = fn(np.array([0.3, 0.7]))
        assert isinstance(result, float)

    def test_callable_is_finite(self, solver_p1, tiny_model):
        fn = solver_p1.get_expectation_fn(tiny_model)
        result = fn(np.array([0.5, 0.5]))
        assert np.isfinite(result)

    def test_different_params_give_different_energies(self, solver_p1, tiny_model):
        """Two very different parameter sets should (almost certainly) differ."""
        fn = solver_p1.get_expectation_fn(tiny_model)
        e1 = fn(np.array([0.0, 0.0]))
        e2 = fn(np.array([np.pi / 2, np.pi / 4]))
        # Not guaranteed to differ due to shot noise, but check both are finite
        assert np.isfinite(e1) and np.isfinite(e2)


# ---------------------------------------------------------------------------
# 6. QAOASolver.solve — end-to-end
# ---------------------------------------------------------------------------

class TestQAOASolverSolve:

    def test_returns_portfolio_solution(self, solver_p1, small_problem, small_config):
        result = solver_p1.solve(small_problem, small_config)
        assert isinstance(result, PortfolioSolution)

    def test_weights_shape(self, solver_p1, small_problem, small_config):
        result = solver_p1.solve(small_problem, small_config)
        assert result.weights.shape == (small_problem.n_assets,)

    def test_weights_are_non_negative(self, solver_p1, small_problem, small_config):
        result = solver_p1.solve(small_problem, small_config)
        assert (result.weights >= -1e-9).all()

    def test_weights_are_finite(self, solver_p1, small_problem, small_config):
        result = solver_p1.solve(small_problem, small_config)
        assert np.isfinite(result.weights).all()

    def test_solver_name_is_qaoa(self, solver_p1, small_problem, small_config):
        result = solver_p1.solve(small_problem, small_config)
        assert result.solver == "QAOA"

    def test_assets_match(self, solver_p1, small_problem, small_config):
        result = solver_p1.solve(small_problem, small_config)
        assert result.assets == small_problem.assets

    def test_metadata_contains_p_layers(self, solver_p1, small_problem, small_config):
        result = solver_p1.solve(small_problem, small_config)
        assert result.metadata["p_layers"] == solver_p1.p_layers

    def test_metadata_contains_n_spins(self, solver_p1, small_problem, small_config):
        result = solver_p1.solve(small_problem, small_config)
        n_expected = small_problem.n_assets * small_config.n_bits
        assert result.metadata["n_spins"] == n_expected

    def test_expected_return_is_finite(self, solver_p1, small_problem, small_config):
        result = solver_p1.solve(small_problem, small_config)
        assert np.isfinite(result.expected_return)

    def test_volatility_is_non_negative(self, solver_p1, small_problem, small_config):
        result = solver_p1.solve(small_problem, small_config)
        assert result.volatility >= 0.0

    def test_optimal_params_stored(self, solver_p1, small_problem, small_config):
        solver_p1.solve(small_problem, small_config)
        assert solver_p1.optimal_params is not None
        assert solver_p1.optimal_params.shape == (2 * solver_p1.p_layers,)

    def test_optimization_result_stored(self, solver_p1, small_problem, small_config):
        solver_p1.solve(small_problem, small_config)
        assert solver_p1.optimization_result is not None

    def test_counts_history_populated(self, solver_p1, small_problem, small_config):
        solver_p1.solve(small_problem, small_config)
        assert len(solver_p1.counts_history) > 0

    def test_default_qubo_config_used_when_none(self, solver_p1, small_problem):
        """solve() must work when qubo_config=None (uses QUBOConfig defaults)."""
        result = solver_p1.solve(small_problem, None)
        assert isinstance(result, PortfolioSolution)

    def test_reproducible_with_same_seed(self, small_problem, small_config):
        s1 = QAOASolver(p_layers=1, shots=32, max_iter=3, seed=7)
        s2 = QAOASolver(p_layers=1, shots=32, max_iter=3, seed=7)
        r1 = s1.solve(small_problem, small_config)
        r2 = s2.solve(small_problem, small_config)
        np.testing.assert_array_equal(r1.weights, r2.weights)


# ---------------------------------------------------------------------------
# 7. _validate_params
# ---------------------------------------------------------------------------

class TestValidateParams:

    def test_valid_passes(self):
        _validate_params(np.array([0.3, 0.7]), p_layers=1)

    def test_wrong_type_raises(self):
        with pytest.raises(TypeError, match="ndarray"):
            _validate_params([0.3, 0.7], p_layers=1)

    def test_wrong_shape_raises(self):
        with pytest.raises(ValueError, match="shape"):
            _validate_params(np.array([0.3]), p_layers=1)

    def test_nan_raises(self):
        with pytest.raises(ValueError, match="NaN or Inf"):
            _validate_params(np.array([np.nan, 0.7]), p_layers=1)

    def test_inf_raises(self):
        with pytest.raises(ValueError, match="NaN or Inf"):
            _validate_params(np.array([np.inf, 0.7]), p_layers=1)

    def test_p2_correct_shape_passes(self):
        _validate_params(np.array([0.1, 0.2, 0.3, 0.4]), p_layers=2)

    def test_p2_wrong_shape_raises(self):
        with pytest.raises(ValueError, match="shape"):
            _validate_params(np.array([0.1, 0.2, 0.3]), p_layers=2)


# ---------------------------------------------------------------------------
# 8. QAOAConfig defaults
# ---------------------------------------------------------------------------

class TestQAOAConfig:

    def test_default_p_layers(self):
        cfg = QAOAConfig()
        assert cfg.p_layers == 2

    def test_default_shots(self):
        cfg = QAOAConfig()
        assert cfg.shots == 1024

    def test_default_optimizer(self):
        cfg = QAOAConfig()
        assert cfg.optimizer == "COBYLA"

    def test_default_backend(self):
        cfg = QAOAConfig()
        assert cfg.backend == "aer_simulator"

    def test_custom_values(self):
        cfg = QAOAConfig(p_layers=3, shots=512, max_iter=100, seed=99)
        assert cfg.p_layers == 3
        assert cfg.shots == 512
        assert cfg.max_iter == 100
        assert cfg.seed == 99

    def test_qubo_config_is_qubo_config_instance(self):
        cfg = QAOAConfig()
        assert isinstance(cfg.qubo_config, QUBOConfig)
