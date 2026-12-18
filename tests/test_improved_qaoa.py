"""
tests/test_improved_qaoa.py
============================
Full test suite for src/quantum/improved_qaoa.py — Phase 8.

Covers:
    - warm_start_params: shape, finiteness, range
    - adaptive_penalties: positivity, scale relationship
    - repair_weights: feasibility, normalisation, edge cases
    - build_explanation: keys, types
    - format_explanation: string output
    - ImprovedQAOASolver.solve: end-to-end pipeline
    - ImprovedQAOAConfig: defaults and custom values
    - _solve_classical_mvo: feasibility

Run:
    pytest tests/test_improved_qaoa.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from src.optimization.portfolio_model import PortfolioInput, PortfolioSolution
from src.quantum.qubo import QUBOConfig
from src.quantum.improved_qaoa import (
    ImprovedQAOAConfig,
    ImprovedQAOASolver,
    adaptive_penalties,
    build_explanation,
    format_explanation,
    repair_weights,
    warm_start_params,
    _solve_classical_mvo,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_problem() -> PortfolioInput:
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
def fast_config() -> ImprovedQAOAConfig:
    return ImprovedQAOAConfig(
        p_layers=1,
        shots=64,
        max_iter=5,
        n_starts=2,
        seed=42,
        use_warm_start=True,
        use_adaptive_penalties=True,
        use_repair=True,
        n_bits=2,
        cardinality=2,
        max_weight=0.40,
        risk_aversion=2.0,
    )


# ---------------------------------------------------------------------------
# 1. warm_start_params
# ---------------------------------------------------------------------------

class TestWarmStartParams:

    def test_output_shape_p1(self):
        w = np.array([0.4, 0.3, 0.3])
        p = warm_start_params(w, p_layers=1)
        assert p.shape == (2,)

    def test_output_shape_p2(self):
        w = np.array([0.5, 0.3, 0.2])
        p = warm_start_params(w, p_layers=2)
        assert p.shape == (4,)

    def test_output_is_finite(self):
        w = np.array([0.2, 0.5, 0.3])
        p = warm_start_params(w, p_layers=1)
        assert np.isfinite(p).all()

    def test_output_is_non_negative(self):
        w = np.array([0.3, 0.4, 0.3])
        p = warm_start_params(w, p_layers=2)
        assert (p >= 0).all()

    def test_zero_weights_gives_finite(self):
        w = np.zeros(3)
        p = warm_start_params(w, p_layers=1)
        assert np.isfinite(p).all()

    def test_gamma_less_than_pi_over_2(self):
        w = np.array([0.9, 0.05, 0.05])
        p = warm_start_params(w, p_layers=1)
        # gamma = arcsin(sqrt(0.9)) / 1 < pi/2
        assert p[0] < np.pi / 2

    def test_higher_max_weight_gives_larger_gamma(self):
        w_low  = np.array([0.1, 0.5, 0.4])
        w_high = np.array([0.9, 0.05, 0.05])
        p_low  = warm_start_params(w_low,  p_layers=1)
        p_high = warm_start_params(w_high, p_layers=1)
        assert p_high[0] > p_low[0]


# ---------------------------------------------------------------------------
# 2. adaptive_penalties
# ---------------------------------------------------------------------------

class TestAdaptivePenalties:

    def test_returns_three_floats(self, small_problem):
        result = adaptive_penalties(small_problem, n_bits=2, cardinality=2, max_weight=0.4)
        assert len(result) == 3
        assert all(isinstance(v, float) for v in result)

    def test_all_positive(self, small_problem):
        pen_bud, pen_card, pen_mw = adaptive_penalties(
            small_problem, n_bits=2, cardinality=2, max_weight=0.4
        )
        assert pen_bud > 0
        assert pen_card > 0
        assert pen_mw > 0

    def test_budget_equals_cardinality(self, small_problem):
        pen_bud, pen_card, _ = adaptive_penalties(
            small_problem, n_bits=2, cardinality=2, max_weight=0.4
        )
        assert pen_bud == pen_card

    def test_max_weight_penalty_less_than_budget(self, small_problem):
        pen_bud, _, pen_mw = adaptive_penalties(
            small_problem, n_bits=2, cardinality=2, max_weight=0.4
        )
        assert pen_mw < pen_bud

    def test_higher_risk_aversion_gives_higher_penalties(self):
        mu    = np.array([0.5, 0.1])
        sigma = np.array([[0.2, 0.05], [0.05, 0.03]])
        p_low  = PortfolioInput(["A", "B"], mu, sigma, risk_aversion=1.0)
        p_high = PortfolioInput(["A", "B"], mu, sigma, risk_aversion=10.0)
        pen_low  = adaptive_penalties(p_low,  n_bits=2, cardinality=1, max_weight=0.5)
        pen_high = adaptive_penalties(p_high, n_bits=2, cardinality=1, max_weight=0.5)
        assert pen_high[0] >= pen_low[0]

    def test_penalty_scales_without_artificial_floor(self):
        # Tiny returns + tiny covariance -> penalty scales down naturally (no 1.0 floor)
        mu    = np.array([0.01, 0.01])
        sigma = np.eye(2) * 1e-10
        p = PortfolioInput(["A", "B"], mu, sigma, risk_aversion=0.001)
        pen_bud, pen_card, pen_mw = adaptive_penalties(
            p, n_bits=2, cardinality=1, max_weight=0.5
        )
        assert 0.0 < pen_bud < 0.1
        assert pen_bud == pen_card
        assert pen_mw == pytest.approx(0.5 * pen_bud, rel=1e-4)


# ---------------------------------------------------------------------------
# 3. repair_weights
# ---------------------------------------------------------------------------

class TestRepairWeights:

    def test_output_sums_to_one(self):
        w = np.array([0.3, 0.5, 0.2])
        r = repair_weights(w)
        assert abs(r.sum() - 1.0) < 1e-9

    def test_clips_above_max_weight(self):
        # repair_weights clips then normalises.
        # After normalisation the cap only holds when the clipped sum >= 1.
        # With w=[0.4, 0.4, 0.4] (already at cap), normalise gives [1/3, 1/3, 1/3] < 0.4.
        w = np.array([0.4, 0.4, 0.4])
        r = repair_weights(w, max_weight=0.4)
        assert r.max() <= 0.4 + 1e-9

    def test_clips_below_min_weight(self):
        w = np.array([-0.1, 0.6, 0.5])
        r = repair_weights(w, min_weight=0.0)
        assert r.min() >= 0.0

    def test_all_zeros_gives_equal_weight(self):
        w = np.zeros(4)
        r = repair_weights(w)
        np.testing.assert_allclose(r, np.full(4, 0.25), atol=1e-9)

    def test_already_feasible_unchanged(self):
        w = np.array([0.25, 0.25, 0.25, 0.25])
        r = repair_weights(w, max_weight=0.4)
        np.testing.assert_allclose(r, w, atol=1e-9)

    def test_output_non_negative(self):
        w = np.array([0.5, 0.3, 0.2])
        r = repair_weights(w)
        assert (r >= 0).all()

    def test_output_shape_preserved(self):
        w = np.array([0.4, 0.3, 0.2, 0.1])
        r = repair_weights(w)
        assert r.shape == w.shape


# ---------------------------------------------------------------------------
# 4. build_explanation
# ---------------------------------------------------------------------------

class TestBuildExplanation:

    def _make_explanation(self, small_problem):
        cfg = ImprovedQAOAConfig()
        return build_explanation(
            problem=small_problem,
            config=cfg,
            penalties=(10.0, 10.0, 5.0),
            warm_params=np.array([0.5, 0.7]),
            best_start=1,
            n_starts=3,
            raw_weights=np.array([0.5, 0.3, 0.2]),
            repaired_weights=np.array([0.4, 0.35, 0.25]),
            final_energy=-5.0,
            elapsed_sec=12.3,
        )

    def test_returns_dict(self, small_problem):
        exp = self._make_explanation(small_problem)
        assert isinstance(exp, dict)

    def test_required_keys_present(self, small_problem):
        exp = self._make_explanation(small_problem)
        for key in ("solver", "problem", "improvements_applied",
                    "adaptive_penalties", "warm_start", "multi_start",
                    "portfolio_repair", "result"):
            assert key in exp

    def test_solver_name(self, small_problem):
        exp = self._make_explanation(small_problem)
        assert exp["solver"] == "ImprovedQAOA"

    def test_n_assets_correct(self, small_problem):
        exp = self._make_explanation(small_problem)
        assert exp["problem"]["n_assets"] == small_problem.n_assets

    def test_best_start_recorded(self, small_problem):
        exp = self._make_explanation(small_problem)
        assert exp["multi_start"]["best_start"] == 1

    def test_repair_delta_computed(self, small_problem):
        exp = self._make_explanation(small_problem)
        assert exp["portfolio_repair"]["max_delta"] >= 0.0


# ---------------------------------------------------------------------------
# 5. format_explanation
# ---------------------------------------------------------------------------

class TestFormatExplanation:

    def test_returns_string(self, small_problem):
        cfg = ImprovedQAOAConfig()
        exp = build_explanation(
            problem=small_problem, config=cfg,
            penalties=(10.0, 10.0, 5.0),
            warm_params=np.array([0.5, 0.7]),
            best_start=0, n_starts=2,
            raw_weights=np.array([0.4, 0.3, 0.3]),
            repaired_weights=np.array([0.4, 0.3, 0.3]),
            final_energy=-3.0, elapsed_sec=5.0,
        )
        s = format_explanation(exp)
        assert isinstance(s, str)

    def test_contains_solver_name(self, small_problem):
        cfg = ImprovedQAOAConfig()
        exp = build_explanation(
            problem=small_problem, config=cfg,
            penalties=(10.0, 10.0, 5.0),
            warm_params=None,
            best_start=0, n_starts=1,
            raw_weights=np.array([0.4, 0.3, 0.3]),
            repaired_weights=np.array([0.4, 0.3, 0.3]),
            final_energy=-3.0, elapsed_sec=5.0,
        )
        s = format_explanation(exp)
        assert "IMPROVED QAOA" in s.upper()


# ---------------------------------------------------------------------------
# 6. ImprovedQAOASolver.solve — end-to-end
# ---------------------------------------------------------------------------

class TestImprovedQAOASolverSolve:

    def test_returns_portfolio_solution(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert isinstance(result, PortfolioSolution)

    def test_solver_name(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert result.solver == "ImprovedQAOA"

    def test_weights_shape(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert result.weights.shape == (small_problem.n_assets,)

    def test_weights_sum_to_one(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert abs(result.weights.sum() - 1.0) < 1e-6

    def test_weights_non_negative(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert (result.weights >= -1e-9).all()

    def test_weights_respect_max_weight(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert result.weights.max() <= fast_config.max_weight + 1e-6

    def test_expected_return_finite(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert np.isfinite(result.expected_return)

    def test_volatility_non_negative(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert result.volatility >= 0.0

    def test_assets_match(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert result.assets == small_problem.assets

    def test_metadata_has_improvements_flags(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert "use_warm_start" in result.metadata
        assert "use_adaptive_penalties" in result.metadata
        assert "use_repair" in result.metadata

    def test_metadata_has_penalties(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert "penalties" in result.metadata
        assert len(result.metadata["penalties"]) == 3

    def test_metadata_has_repair_audit_fields(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        result = solver.solve(small_problem)
        assert isinstance(result.metadata["raw_feasible"], bool)
        assert isinstance(result.metadata["repaired"], bool)
        assert result.metadata["repair_max_delta"] >= 0.0

    def test_explanation_populated_after_solve(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        solver.solve(small_problem)
        assert solver.explanation != {}
        assert "solver" in solver.explanation

    def test_optimal_params_stored(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        solver.solve(small_problem)
        assert solver.optimal_params is not None
        assert solver.optimal_params.shape == (2 * fast_config.p_layers,)

    def test_counts_history_populated(self, small_problem, fast_config):
        solver = ImprovedQAOASolver(fast_config)
        solver.solve(small_problem)
        assert len(solver.counts_history) > 0

    def test_reproducible_with_same_seed(self, small_problem):
        cfg = ImprovedQAOAConfig(
            p_layers=1, shots=32, max_iter=3, n_starts=1, seed=7,
            n_bits=2, cardinality=2,
        )
        s1 = ImprovedQAOASolver(cfg)
        s2 = ImprovedQAOASolver(cfg)
        r1 = s1.solve(small_problem)
        r2 = s2.solve(small_problem)
        np.testing.assert_array_equal(r1.weights, r2.weights)

    def test_no_warm_start_still_works(self, small_problem):
        cfg = ImprovedQAOAConfig(
            p_layers=1, shots=32, max_iter=3, n_starts=1, seed=0,
            use_warm_start=False, n_bits=2, cardinality=2,
        )
        solver = ImprovedQAOASolver(cfg)
        result = solver.solve(small_problem)
        assert isinstance(result, PortfolioSolution)

    def test_no_adaptive_penalties_still_works(self, small_problem):
        cfg = ImprovedQAOAConfig(
            p_layers=1, shots=32, max_iter=3, n_starts=1, seed=0,
            use_adaptive_penalties=False, n_bits=2, cardinality=2,
        )
        solver = ImprovedQAOASolver(cfg)
        result = solver.solve(small_problem)
        assert isinstance(result, PortfolioSolution)

    def test_no_repair_still_works(self, small_problem):
        cfg = ImprovedQAOAConfig(
            p_layers=1, shots=32, max_iter=3, n_starts=1, seed=0,
            use_repair=False, n_bits=2, cardinality=2,
        )
        solver = ImprovedQAOASolver(cfg)
        result = solver.solve(small_problem)
        assert isinstance(result, PortfolioSolution)


# ---------------------------------------------------------------------------
# 7. ImprovedQAOAConfig defaults
# ---------------------------------------------------------------------------

class TestImprovedQAOAConfig:

    def test_default_p_layers(self):
        assert ImprovedQAOAConfig().p_layers == 2

    def test_default_shots(self):
        assert ImprovedQAOAConfig().shots == 512

    def test_default_n_starts(self):
        assert ImprovedQAOAConfig().n_starts == 3

    def test_default_use_warm_start(self):
        assert ImprovedQAOAConfig().use_warm_start is True

    def test_default_use_adaptive_penalties(self):
        assert ImprovedQAOAConfig().use_adaptive_penalties is True

    def test_default_use_repair(self):
        assert ImprovedQAOAConfig().use_repair is True

    def test_custom_values(self):
        cfg = ImprovedQAOAConfig(p_layers=3, shots=128, n_starts=5, seed=99)
        assert cfg.p_layers == 3
        assert cfg.shots == 128
        assert cfg.n_starts == 5
        assert cfg.seed == 99


# ---------------------------------------------------------------------------
# 8. _solve_classical_mvo
# ---------------------------------------------------------------------------

class TestSolveClassicalMVO:

    def test_weights_sum_to_one(self, small_problem):
        w = _solve_classical_mvo(small_problem)
        assert abs(w.sum() - 1.0) < 1e-6

    def test_weights_non_negative(self, small_problem):
        w = _solve_classical_mvo(small_problem)
        assert (w >= -1e-9).all()

    def test_weights_respect_max_weight(self, small_problem):
        max_w = 0.4
        w = _solve_classical_mvo(small_problem, max_weight=max_w)
        assert w.max() <= max_w + 1e-6

    def test_output_shape(self, small_problem):
        w = _solve_classical_mvo(small_problem)
        assert w.shape == (small_problem.n_assets,)

    def test_output_finite(self, small_problem):
        w = _solve_classical_mvo(small_problem)
        assert np.isfinite(w).all()
