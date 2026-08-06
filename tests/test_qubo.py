"""
tests/test_qubo.py
==================
Full test suite for src/quantum/qubo.py — Phase 5.

Covers:
    - Binary encoding (bit_weights, encode_weight, decode_binary_weights,
      binary_weight_matrix)
    - QUBO matrix construction (build_qubo_matrix)
    - Matrix symmetry and shape
    - Constraint penalty behaviour
    - Input validation (TypeError / ValueError)
    - Energy evaluation (qubo_energy, sample_energy)
    - validate_qubo_matrix report

Run:
    pytest tests/test_qubo.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from src.optimization.portfolio_model import PortfolioInput
from src.quantum.qubo import (
    QUBOConfig,
    binary_weight_matrix,
    bit_weights,
    build_qubo_matrix,
    decode_binary_weights,
    encode_weight,
    qubo_energy,
    sample_energy,
    validate_qubo_matrix,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_problem() -> PortfolioInput:
    """3-asset portfolio problem with known values for deterministic tests."""
    mu    = np.array([0.50, 0.13, 0.01])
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
def default_config() -> QUBOConfig:
    """Standard 4-bit config for 3-asset problem (cardinality ≤ 3)."""
    return QUBOConfig(
        n_bits=4,
        cardinality=2,
        penalty_budget=10.0,
        penalty_cardinality=10.0,
        penalty_max_weight=5.0,
        max_weight=0.20,
    )


@pytest.fixture
def Q(small_problem, default_config) -> np.ndarray:
    """Pre-built QUBO matrix for the 3-asset problem (shape 12×12)."""
    return build_qubo_matrix(small_problem, default_config)


# ---------------------------------------------------------------------------
# 1. Binary encoding — bit_weights
# ---------------------------------------------------------------------------

class TestBitWeights:

    def test_length(self):
        assert len(bit_weights(4)) == 4

    def test_values_b4(self):
        expected = np.array([0.5, 0.25, 0.125, 0.0625])
        np.testing.assert_allclose(bit_weights(4), expected)

    def test_values_b1(self):
        np.testing.assert_allclose(bit_weights(1), [0.5])

    def test_values_b8(self):
        bw = bit_weights(8)
        assert bw[0] == 0.5
        assert bw[7] == pytest.approx(2.0 ** -8)

    def test_sum_less_than_one(self):
        # Sum of B bits is always < 1 (max representable = 1 − 2^−B)
        for B in [1, 2, 4, 8]:
            assert bit_weights(B).sum() < 1.0

    def test_strictly_decreasing(self):
        bw = bit_weights(6)
        assert all(bw[i] > bw[i + 1] for i in range(len(bw) - 1))


# ---------------------------------------------------------------------------
# 2. Binary encoding — encode_weight
# ---------------------------------------------------------------------------

class TestEncodeWeight:

    def test_zero(self):
        bits = encode_weight(0.0, 4)
        np.testing.assert_array_equal(bits, [0, 0, 0, 0])

    def test_half(self):
        bits = encode_weight(0.5, 4)
        np.testing.assert_array_equal(bits, [1, 0, 0, 0])

    def test_0_75(self):
        bits = encode_weight(0.75, 4)
        np.testing.assert_array_equal(bits, [1, 1, 0, 0])

    def test_0_9375(self):
        # Maximum representable with B=4
        bits = encode_weight(0.9375, 4)
        np.testing.assert_array_equal(bits, [1, 1, 1, 1])

    def test_output_shape(self):
        assert encode_weight(0.3, 4).shape == (4,)
        assert encode_weight(0.3, 6).shape == (6,)

    def test_output_binary(self):
        bits = encode_weight(0.6, 4)
        assert set(bits).issubset({0.0, 1.0})

    def test_clip_above_one(self):
        # Values > 1 should be clipped to 1 (max representable)
        bits_clipped = encode_weight(1.5, 4)
        bits_one     = encode_weight(1.0, 4)
        np.testing.assert_array_equal(bits_clipped, bits_one)

    def test_clip_below_zero(self):
        bits = encode_weight(-0.5, 4)
        np.testing.assert_array_equal(bits, [0, 0, 0, 0])

    def test_round_trip_accuracy(self):
        """Decoded value should be within 2^(-B) of original."""
        bw = bit_weights(4)
        for w in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9]:
            bits = encode_weight(w, 4)
            decoded = float(bw @ bits)
            assert abs(decoded - w) <= 2 ** -4 + 1e-9, (
                f"Round-trip error too large for w={w}: decoded={decoded}"
            )


# ---------------------------------------------------------------------------
# 3. Binary encoding — decode_binary_weights
# ---------------------------------------------------------------------------

class TestDecodeBinaryWeights:

    def test_all_zeros(self):
        x = np.zeros(8)
        w = decode_binary_weights(x, 2, 4)
        np.testing.assert_array_equal(w, [0.0, 0.0])

    def test_known_values(self):
        # Asset 0: bits [1,1,0,0] → 0.75,  Asset 1: bits [1,0,0,0] → 0.5
        x = np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=float)
        w = decode_binary_weights(x, 2, 4)
        np.testing.assert_allclose(w, [0.75, 0.5])

    def test_output_shape(self):
        x = np.zeros(12)
        w = decode_binary_weights(x, 3, 4)
        assert w.shape == (3,)

    def test_wrong_shape_raises(self):
        x = np.zeros(10)   # wrong: should be 3*4=12
        with pytest.raises(ValueError, match="x shape"):
            decode_binary_weights(x, 3, 4)

    def test_encode_decode_round_trip(self):
        """encode then decode should recover original weight within tolerance."""
        for w_orig in [0.0, 0.25, 0.5, 0.75]:
            bits = encode_weight(w_orig, 4)
            # Wrap in a 1-asset binary vector
            w_decoded = decode_binary_weights(bits, 1, 4)
            assert abs(w_decoded[0] - w_orig) <= 2 ** -4 + 1e-9


# ---------------------------------------------------------------------------
# 4. Binary encoding — binary_weight_matrix
# ---------------------------------------------------------------------------

class TestBinaryWeightMatrix:

    def test_shape(self):
        W = binary_weight_matrix(3, 4)
        assert W.shape == (3, 12)

    def test_block_diagonal_structure(self):
        W = binary_weight_matrix(3, 4)
        bw = bit_weights(4)
        # Each row i should have bw at columns [i*4, (i+1)*4) and 0 elsewhere
        for i in range(3):
            np.testing.assert_allclose(W[i, i * 4:(i + 1) * 4], bw)
            # All other columns in this row must be zero
            mask = np.ones(12, dtype=bool)
            mask[i * 4:(i + 1) * 4] = False
            np.testing.assert_array_equal(W[i, mask], 0.0)

    def test_w_at_x_recovers_weights(self):
        """w = W @ x must recover decoded weights."""
        W = binary_weight_matrix(3, 4)
        x = np.array([1, 1, 0, 0,   1, 0, 0, 0,   0, 0, 1, 0], dtype=float)
        w_via_matrix = W @ x
        w_via_decode = decode_binary_weights(x, 3, 4)
        np.testing.assert_allclose(w_via_matrix, w_via_decode)

    def test_single_asset(self):
        W = binary_weight_matrix(1, 4)
        assert W.shape == (1, 4)
        np.testing.assert_allclose(W[0], bit_weights(4))


# ---------------------------------------------------------------------------
# 5. QUBO matrix — shape and symmetry
# ---------------------------------------------------------------------------

class TestQUBOMatrixShapeAndSymmetry:

    def test_shape(self, Q, small_problem, default_config):
        n = small_problem.n_assets
        B = default_config.n_bits
        assert Q.shape == (n * B, n * B), (
            f"Expected ({n*B}, {n*B}), got {Q.shape}"
        )

    def test_symmetric(self, Q):
        np.testing.assert_allclose(
            Q, Q.T, atol=1e-10,
            err_msg="QUBO matrix is not symmetric"
        )

    def test_finite(self, Q):
        assert np.isfinite(Q).all(), "QUBO matrix contains NaN or Inf"

    def test_is_2d_square(self, Q):
        assert Q.ndim == 2
        assert Q.shape[0] == Q.shape[1]

    def test_different_n_bits_gives_different_size(self, small_problem):
        cfg2 = QUBOConfig(n_bits=2, cardinality=2)
        cfg4 = QUBOConfig(n_bits=4, cardinality=2)
        Q2 = build_qubo_matrix(small_problem, cfg2)
        Q4 = build_qubo_matrix(small_problem, cfg4)
        assert Q2.shape == (6, 6)
        assert Q4.shape == (12, 12)


# ---------------------------------------------------------------------------
# 6. QUBO matrix — penalty behaviour
# ---------------------------------------------------------------------------

class TestConstraintPenalties:

    def test_higher_budget_penalty_increases_diagonal_magnitude(self, small_problem):
        cfg_low  = QUBOConfig(n_bits=2, cardinality=2, penalty_budget=1.0)
        cfg_high = QUBOConfig(n_bits=2, cardinality=2, penalty_budget=100.0)
        Q_low  = build_qubo_matrix(small_problem, cfg_low)
        Q_high = build_qubo_matrix(small_problem, cfg_high)
        # Higher penalty → larger absolute values overall
        assert np.abs(Q_high).sum() > np.abs(Q_low).sum()

    def test_higher_cardinality_penalty_changes_matrix(self, small_problem):
        cfg_low  = QUBOConfig(n_bits=2, cardinality=2, penalty_cardinality=1.0)
        cfg_high = QUBOConfig(n_bits=2, cardinality=2, penalty_cardinality=50.0)
        Q_low  = build_qubo_matrix(small_problem, cfg_low)
        Q_high = build_qubo_matrix(small_problem, cfg_high)
        assert not np.allclose(Q_low, Q_high)

    def test_zero_risk_aversion_removes_risk_term(self, small_problem):
        """With λ≈0 and negligible penalties, only the return diagonal remains."""
        eps = 1e-9   # smallest positive value that passes validation
        cfg = QUBOConfig(n_bits=2, cardinality=2, risk_aversion=0.0,
                         penalty_budget=eps, penalty_cardinality=eps,
                         penalty_max_weight=eps)
        Q = build_qubo_matrix(small_problem, cfg)
        # With λ=0 and negligible penalties, off-diagonal entries are ~0
        off_diag = Q - np.diag(np.diag(Q))
        np.testing.assert_allclose(off_diag, 0.0, atol=1e-6)

    def test_budget_penalty_satisfied_x_has_lower_energy(self, small_problem):
        """
        A binary vector whose decoded weights sum to 1 should have lower
        budget-penalty energy than one whose weights sum to 0.
        """
        eps = 1e-9
        cfg = QUBOConfig(n_bits=4, cardinality=2,
                         penalty_budget=50.0,
                         penalty_cardinality=eps,
                         penalty_max_weight=eps,
                         risk_aversion=0.0)
        Q = build_qubo_matrix(small_problem, cfg)

        # x_good: NVDA=0.5, SPY=0.25, TLT=0.25 → sum = 1.0
        x_good = np.array([1, 0, 0, 0,   0, 1, 0, 0,   0, 1, 0, 0], dtype=float)
        # x_bad:  all zeros → sum = 0.0
        x_bad  = np.zeros(12)

        e_good = qubo_energy(Q, x_good)
        e_bad  = qubo_energy(Q, x_bad)
        assert e_good < e_bad, (
            f"Budget-satisfying x should have lower energy: {e_good:.4f} vs {e_bad:.4f}"
        )

    def test_max_weight_penalty_increases_energy_for_overweight(self, small_problem):
        """
        Allocating 0.5 to one asset (> w_max=0.20) should cost more than 0.125.
        """
        eps = 1e-9
        cfg = QUBOConfig(n_bits=4, cardinality=2,
                         penalty_budget=eps,
                         penalty_cardinality=eps,
                         penalty_max_weight=50.0,
                         max_weight=0.20,
                         risk_aversion=0.0)
        Q = build_qubo_matrix(small_problem, cfg)

        # x_over: NVDA bit0=1 → w_NVDA=0.5 (exceeds 0.20)
        x_over = np.zeros(12); x_over[0] = 1.0
        # x_ok:   NVDA bit2=1 → w_NVDA=0.125 (within 0.20)
        x_ok   = np.zeros(12); x_ok[2]   = 1.0

        e_over = qubo_energy(Q, x_over)
        e_ok   = qubo_energy(Q, x_ok)
        assert e_over > e_ok, (
            f"Overweight allocation should have higher energy: {e_over:.4f} vs {e_ok:.4f}"
        )


# ---------------------------------------------------------------------------
# 7. Input validation — TypeError
# ---------------------------------------------------------------------------

class TestTypeErrors:

    def test_wrong_problem_type(self, default_config):
        with pytest.raises(TypeError, match="PortfolioInput"):
            build_qubo_matrix("not_a_problem", default_config)

    def test_wrong_config_type(self, small_problem):
        with pytest.raises(TypeError, match="QUBOConfig"):
            build_qubo_matrix(small_problem, {"n_bits": 4})


# ---------------------------------------------------------------------------
# 8. Input validation — ValueError
# ---------------------------------------------------------------------------

class TestValueErrors:

    def test_nan_in_returns(self, default_config):
        mu    = np.array([np.nan, 0.1, 0.05])
        sigma = np.eye(3)
        p = PortfolioInput(assets=["A", "B", "C"],
                           expected_returns=mu,
                           covariance_matrix=sigma)
        with pytest.raises(ValueError, match="NaN or Inf"):
            build_qubo_matrix(p, default_config)

    def test_inf_in_covariance(self, default_config):
        mu    = np.array([0.1, 0.1, 0.1])
        sigma = np.eye(3); sigma[0, 0] = np.inf
        p = PortfolioInput(assets=["A", "B", "C"],
                           expected_returns=mu,
                           covariance_matrix=sigma)
        with pytest.raises(ValueError, match="NaN or Inf"):
            build_qubo_matrix(p, default_config)

    def test_asymmetric_covariance(self, default_config):
        mu    = np.array([0.1, 0.1, 0.1])
        sigma = np.eye(3); sigma[0, 1] = 0.5   # asymmetric
        p = PortfolioInput(assets=["A", "B", "C"],
                           expected_returns=mu,
                           covariance_matrix=sigma)
        with pytest.raises(ValueError, match="not symmetric"):
            build_qubo_matrix(p, default_config)

    def test_wrong_mu_shape(self, default_config):
        mu    = np.array([0.1, 0.1])           # wrong: should be (3,)
        sigma = np.eye(3)
        p = PortfolioInput(assets=["A", "B", "C"],
                           expected_returns=mu,
                           covariance_matrix=sigma)
        with pytest.raises(ValueError, match="shape"):
            build_qubo_matrix(p, default_config)

    def test_wrong_sigma_shape(self, default_config):
        mu    = np.array([0.1, 0.1, 0.1])
        sigma = np.eye(4)                       # wrong: should be (3,3)
        p = PortfolioInput(assets=["A", "B", "C"],
                           expected_returns=mu,
                           covariance_matrix=sigma)
        with pytest.raises(ValueError, match="shape"):
            build_qubo_matrix(p, default_config)

    def test_negative_penalty_budget(self, small_problem):
        cfg = QUBOConfig(n_bits=4, cardinality=2, penalty_budget=-1.0)
        with pytest.raises(ValueError, match="penalty_budget"):
            build_qubo_matrix(small_problem, cfg)

    def test_zero_penalty_cardinality(self, small_problem):
        cfg = QUBOConfig(n_bits=4, cardinality=2, penalty_cardinality=0.0)
        with pytest.raises(ValueError, match="penalty_cardinality"):
            build_qubo_matrix(small_problem, cfg)

    def test_negative_penalty_max_weight(self, small_problem):
        cfg = QUBOConfig(n_bits=4, cardinality=2, penalty_max_weight=-5.0)
        with pytest.raises(ValueError, match="penalty_max_weight"):
            build_qubo_matrix(small_problem, cfg)

    def test_n_bits_zero(self, small_problem):
        cfg = QUBOConfig(n_bits=0, cardinality=2)
        with pytest.raises(ValueError, match="n_bits"):
            build_qubo_matrix(small_problem, cfg)

    def test_n_bits_too_large(self, small_problem):
        cfg = QUBOConfig(n_bits=11, cardinality=2)
        with pytest.raises(ValueError, match="n_bits"):
            build_qubo_matrix(small_problem, cfg)

    def test_cardinality_zero(self, small_problem):
        cfg = QUBOConfig(n_bits=4, cardinality=0)
        with pytest.raises(ValueError, match="cardinality"):
            build_qubo_matrix(small_problem, cfg)

    def test_cardinality_exceeds_n_assets(self, small_problem):
        cfg = QUBOConfig(n_bits=4, cardinality=10)   # 10 > 3 assets
        with pytest.raises(ValueError, match="cardinality"):
            build_qubo_matrix(small_problem, cfg)

    def test_max_weight_zero(self, small_problem):
        cfg = QUBOConfig(n_bits=4, cardinality=2, max_weight=0.0)
        with pytest.raises(ValueError, match="max_weight"):
            build_qubo_matrix(small_problem, cfg)

    def test_max_weight_above_one(self, small_problem):
        cfg = QUBOConfig(n_bits=4, cardinality=2, max_weight=1.5)
        with pytest.raises(ValueError, match="max_weight"):
            build_qubo_matrix(small_problem, cfg)


# ---------------------------------------------------------------------------
# 9. Energy evaluation — qubo_energy
# ---------------------------------------------------------------------------

class TestQUBOEnergy:

    def test_zero_vector_gives_zero_energy(self, Q):
        N = Q.shape[0]
        x = np.zeros(N)
        assert qubo_energy(Q, x) == pytest.approx(0.0)

    def test_energy_is_scalar(self, Q):
        N = Q.shape[0]
        x = np.ones(N)
        result = qubo_energy(Q, x)
        assert isinstance(result, float)

    def test_energy_matches_manual_calculation(self):
        Q = np.array([[2.0, 1.0], [1.0, 3.0]])
        x = np.array([1.0, 1.0])
        # xᵀQx = 2 + 1 + 1 + 3 = 7
        assert qubo_energy(Q, x) == pytest.approx(7.0)

    def test_non_binary_x_raises(self, Q):
        N = Q.shape[0]
        x = np.full(N, 0.5)   # not binary
        with pytest.raises(ValueError, match="binary"):
            qubo_energy(Q, x)

    def test_wrong_x_shape_raises(self, Q):
        x = np.ones(Q.shape[0] + 1)
        with pytest.raises(ValueError, match="incompatible"):
            qubo_energy(Q, x)

    def test_energy_reproducible(self, Q):
        N = Q.shape[0]
        x = np.array([1, 0] * (N // 2), dtype=float)
        e1 = qubo_energy(Q, x)
        e2 = qubo_energy(Q, x)
        assert e1 == e2


# ---------------------------------------------------------------------------
# 10. validate_qubo_matrix
# ---------------------------------------------------------------------------

class TestValidateQUBOMatrix:

    def test_valid_matrix_passes(self, Q):
        report = validate_qubo_matrix(Q)
        assert report["passed"] is True
        assert report["is_symmetric"] is True
        assert report["is_finite"] is True

    def test_report_keys(self, Q):
        report = validate_qubo_matrix(Q)
        expected_keys = {
            "is_symmetric", "is_finite", "shape",
            "min_value", "max_value",
            "diagonal_min", "diagonal_max",
            "frobenius_norm", "passed",
        }
        assert expected_keys.issubset(report.keys())

    def test_shape_reported_correctly(self, Q):
        report = validate_qubo_matrix(Q)
        assert report["shape"] == Q.shape

    def test_asymmetric_matrix_fails(self):
        Q_asym = np.array([[1.0, 2.0], [3.0, 4.0]])
        report = validate_qubo_matrix(Q_asym)
        assert report["is_symmetric"] is False
        assert report["passed"] is False

    def test_nan_matrix_fails(self):
        Q_nan = np.array([[1.0, np.nan], [np.nan, 1.0]])
        report = validate_qubo_matrix(Q_nan)
        assert report["is_finite"] is False
        assert report["passed"] is False

    def test_non_square_raises(self):
        Q_rect = np.ones((3, 4))
        with pytest.raises(ValueError, match="square"):
            validate_qubo_matrix(Q_rect)

    def test_frobenius_norm_positive(self, Q):
        report = validate_qubo_matrix(Q)
        assert report["frobenius_norm"] > 0.0


# ---------------------------------------------------------------------------
# 11. sample_energy
# ---------------------------------------------------------------------------

class TestSampleEnergy:

    def test_returns_expected_keys(self, Q, small_problem, default_config):
        result = sample_energy(Q, small_problem.n_assets, default_config.n_bits,
                               n_samples=100, seed=42)
        assert "min_energy"   in result
        assert "max_energy"   in result
        assert "mean_energy"  in result
        assert "best_x"       in result
        assert "best_weights" in result

    def test_min_le_mean_le_max(self, Q, small_problem, default_config):
        result = sample_energy(Q, small_problem.n_assets, default_config.n_bits,
                               n_samples=200, seed=0)
        assert result["min_energy"] <= result["mean_energy"] <= result["max_energy"]

    def test_best_x_is_binary(self, Q, small_problem, default_config):
        result = sample_energy(Q, small_problem.n_assets, default_config.n_bits,
                               n_samples=100, seed=7)
        x = result["best_x"]
        assert set(x).issubset({0.0, 1.0})

    def test_best_weights_shape(self, Q, small_problem, default_config):
        result = sample_energy(Q, small_problem.n_assets, default_config.n_bits,
                               n_samples=100, seed=7)
        assert result["best_weights"].shape == (small_problem.n_assets,)

    def test_reproducible_with_same_seed(self, Q, small_problem, default_config):
        r1 = sample_energy(Q, small_problem.n_assets, default_config.n_bits,
                           n_samples=100, seed=42)
        r2 = sample_energy(Q, small_problem.n_assets, default_config.n_bits,
                           n_samples=100, seed=42)
        assert r1["min_energy"] == r2["min_energy"]

    def test_different_seeds_may_differ(self, Q, small_problem, default_config):
        r1 = sample_energy(Q, small_problem.n_assets, default_config.n_bits,
                           n_samples=500, seed=1)
        r2 = sample_energy(Q, small_problem.n_assets, default_config.n_bits,
                           n_samples=500, seed=99)
        # Not guaranteed to differ but almost certain with 500 samples
        # Just check both run without error
        assert isinstance(r1["min_energy"], float)
        assert isinstance(r2["min_energy"], float)


# ---------------------------------------------------------------------------
# 12. QUBOConfig — risk_aversion override
# ---------------------------------------------------------------------------

class TestQUBOConfigOverride:

    def test_config_risk_aversion_overrides_problem(self, small_problem):
        cfg_low  = QUBOConfig(n_bits=2, cardinality=2, risk_aversion=0.1)
        cfg_high = QUBOConfig(n_bits=2, cardinality=2, risk_aversion=10.0)
        Q_low  = build_qubo_matrix(small_problem, cfg_low)
        Q_high = build_qubo_matrix(small_problem, cfg_high)
        # Higher λ → larger risk contribution → larger off-diagonal magnitudes
        assert np.abs(Q_high).sum() > np.abs(Q_low).sum()

    def test_none_risk_aversion_uses_problem_default(self, small_problem):
        cfg = QUBOConfig(n_bits=2, cardinality=2, risk_aversion=None)
        Q = build_qubo_matrix(small_problem, cfg)
        assert Q is not None
        assert np.isfinite(Q).all()
