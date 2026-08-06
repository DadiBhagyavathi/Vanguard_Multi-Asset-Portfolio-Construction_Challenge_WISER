"""
tests/test_ising.py
===================
Full test suite for src/quantum/ising.py — Phase 6.

Covers:
    - QUBO -> Ising conversion (qubo_to_ising)
    - Ising -> QUBO inverse conversion (ising_to_qubo)
    - Round-trip consistency (QUBO -> Ising -> QUBO)
    - Energy evaluation (ising_energy, energy_from_qubo_spins)
    - Energy consistency with QUBO energy
    - Matrix symmetry and diagonal-zero checks
    - IsingModel.validate()
    - IsingModel.summary()
    - IsingModel.save() / IsingModel.load()
    - Invalid input handling (TypeError / ValueError)
    - sample_ising_energy

Run:
    pytest tests/test_ising.py -v
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.optimization.portfolio_model import PortfolioInput
from src.quantum.qubo import QUBOConfig, build_qubo_matrix, qubo_energy
from src.quantum.ising import (
    IsingModel,
    ising_energy,
    ising_to_qubo,
    energy_from_qubo_spins,
    qubo_to_ising,
    sample_ising_energy,
    _validate_qubo,
    _validate_spins,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_problem() -> PortfolioInput:
    """3-asset portfolio with known values."""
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
def default_config() -> QUBOConfig:
    return QUBOConfig(n_bits=4, cardinality=2)


@pytest.fixture
def Q_matrix(small_problem, default_config) -> np.ndarray:
    """Pre-built 12x12 QUBO matrix."""
    return build_qubo_matrix(small_problem, default_config)


@pytest.fixture
def ising_model(Q_matrix) -> IsingModel:
    """IsingModel derived from the 3-asset QUBO."""
    return qubo_to_ising(Q_matrix)


@pytest.fixture
def tiny_Q() -> np.ndarray:
    """Minimal 2x2 symmetric QUBO for hand-verifiable tests."""
    return np.array([[2.0, 1.0], [1.0, 3.0]])


@pytest.fixture
def tiny_model(tiny_Q) -> IsingModel:
    return qubo_to_ising(tiny_Q)


# ---------------------------------------------------------------------------
# 1. qubo_to_ising -- output structure
# ---------------------------------------------------------------------------

class TestQuboToIsingStructure:

    def test_returns_ising_model(self, Q_matrix):
        model = qubo_to_ising(Q_matrix)
        assert isinstance(model, IsingModel)

    def test_h_shape(self, ising_model, Q_matrix):
        assert ising_model.h.shape == (Q_matrix.shape[0],)

    def test_J_shape(self, ising_model, Q_matrix):
        N = Q_matrix.shape[0]
        assert ising_model.J.shape == (N, N)

    def test_n_spins_correct(self, ising_model, Q_matrix):
        assert ising_model.n_spins == Q_matrix.shape[0]

    def test_offset_is_float(self, ising_model):
        assert isinstance(ising_model.offset, float)

    def test_metadata_contains_source_shape(self, ising_model, Q_matrix):
        assert "source_qubo_shape" in ising_model.metadata
        assert ising_model.metadata["source_qubo_shape"] == list(Q_matrix.shape)


# ---------------------------------------------------------------------------
# 2. qubo_to_ising -- mathematical correctness
# ---------------------------------------------------------------------------

class TestQuboToIsingMath:

    def test_J_symmetric(self, ising_model):
        np.testing.assert_allclose(
            ising_model.J, ising_model.J.T, atol=1e-10,
            err_msg="J must be symmetric"
        )

    def test_J_diagonal_zero(self, ising_model):
        np.testing.assert_allclose(
            np.diag(ising_model.J), 0.0, atol=1e-10,
            err_msg="J diagonal must be zero"
        )

    def test_h_finite(self, ising_model):
        assert np.isfinite(ising_model.h).all()

    def test_J_finite(self, ising_model):
        assert np.isfinite(ising_model.J).all()

    def test_offset_finite(self, ising_model):
        assert np.isfinite(ising_model.offset)

    def test_tiny_Q_J_values(self, tiny_Q, tiny_model):
        # J_{ij} = Q_{ij} / 2  =>  J_{01} = 1.0 / 2 = 0.5
        assert tiny_model.J[0, 1] == pytest.approx(0.5)
        assert tiny_model.J[1, 0] == pytest.approx(0.5)

    def test_tiny_Q_h_values(self, tiny_Q, tiny_model):
        # h_i = -row_sum_i / 2
        # h_0 = -(2+1)/2 = -1.5
        # h_1 = -(1+3)/2 = -2.0
        assert tiny_model.h[0] == pytest.approx(-1.5)
        assert tiny_model.h[1] == pytest.approx(-2.0)

    def test_tiny_Q_offset(self, tiny_Q, tiny_model):
        # offset = diag.sum()/2 + upper_sum/2
        #        = (2+3)/2 + 1/2 = 2.5 + 0.5 = 3.0
        assert tiny_model.offset == pytest.approx(3.0)

    def test_identity_Q_J_is_zero(self):
        """Diagonal-only QUBO -> no couplings."""
        Q = np.diag([1.0, 2.0, 3.0])
        model = qubo_to_ising(Q)
        np.testing.assert_allclose(model.J, 0.0, atol=1e-12)

    def test_2x2_all_ones_Q(self):
        Q = np.ones((2, 2))
        model = qubo_to_ising(Q)
        # J_{01} = Q_{01}/2 = 0.5
        assert model.J[0, 1] == pytest.approx(0.5)
        # h_i = -row_sum_i / 2 = -(1+1)/2 = -1.0
        assert model.h[0] == pytest.approx(-1.0)
        assert model.h[1] == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# 3. Energy consistency: Ising energy == QUBO energy
# ---------------------------------------------------------------------------

class TestEnergyConsistency:

    def _qubo_energy(self, Q, x):
        return float(x @ Q @ x)

    def test_all_zeros_x_consistency(self, Q_matrix, ising_model):
        """x = 0 -> s = +1 everywhere.  E_ising == E_qubo."""
        x = np.zeros(Q_matrix.shape[0])
        s = np.ones(Q_matrix.shape[0])   # s = 1 - 2*0 = +1
        e_qubo  = self._qubo_energy(Q_matrix, x)
        e_ising = ising_energy(ising_model, s)
        assert e_ising == pytest.approx(e_qubo, abs=1e-6)

    def test_all_ones_x_consistency(self, Q_matrix, ising_model):
        """x = 1 -> s = -1 everywhere.  E_ising == E_qubo."""
        N = Q_matrix.shape[0]
        x = np.ones(N)
        s = -np.ones(N)
        e_qubo  = self._qubo_energy(Q_matrix, x)
        e_ising = ising_energy(ising_model, s)
        assert e_ising == pytest.approx(e_qubo, abs=1e-6)

    def test_random_x_consistency(self, Q_matrix, ising_model):
        """For any binary x, E_ising(s) == E_qubo(x) where s = 1 - 2x."""
        rng = np.random.default_rng(0)
        N   = Q_matrix.shape[0]
        for _ in range(20):
            x = rng.integers(0, 2, size=N).astype(float)
            s = 1.0 - 2.0 * x
            e_qubo  = self._qubo_energy(Q_matrix, x)
            e_ising = ising_energy(ising_model, s)
            assert e_ising == pytest.approx(e_qubo, abs=1e-6), (
                f"Energy mismatch: ising={e_ising:.6f}, qubo={e_qubo:.6f}"
            )

    def test_tiny_Q_energy_all_up(self, tiny_Q, tiny_model):
        """x=[0,0] -> s=[+1,+1].  E_qubo=0, E_ising=0."""
        x = np.zeros(2)
        s = np.ones(2)
        e_qubo  = self._qubo_energy(tiny_Q, x)
        e_ising = ising_energy(tiny_model, s)
        assert e_qubo  == pytest.approx(0.0)
        assert e_ising == pytest.approx(0.0, abs=1e-10)

    def test_tiny_Q_energy_all_down(self, tiny_Q, tiny_model):
        """x=[1,1] -> s=[-1,-1].  E_qubo = 2+1+1+3 = 7."""
        x = np.ones(2)
        s = -np.ones(2)
        e_qubo  = self._qubo_energy(tiny_Q, x)
        e_ising = ising_energy(tiny_model, s)
        assert e_qubo  == pytest.approx(7.0)
        assert e_ising == pytest.approx(7.0, abs=1e-10)

    def test_energy_from_qubo_spins_matches(self, Q_matrix, ising_model):
        """energy_from_qubo_spins convenience wrapper must match ising_energy."""
        rng = np.random.default_rng(7)
        N   = Q_matrix.shape[0]
        for _ in range(10):
            s = rng.choice([-1, 1], size=N).astype(float)
            e1 = ising_energy(ising_model, s)
            e2 = energy_from_qubo_spins(Q_matrix, s)
            assert e1 == pytest.approx(e2, abs=1e-8)


# ---------------------------------------------------------------------------
# 4. Round-trip: QUBO -> Ising -> QUBO
# ---------------------------------------------------------------------------

class TestRoundTrip:

    def test_round_trip_small_problem(self, Q_matrix):
        model = qubo_to_ising(Q_matrix)
        Q_back = ising_to_qubo(model)
        np.testing.assert_allclose(Q_matrix, Q_back, atol=1e-8,
                                   err_msg="Round-trip QUBO reconstruction failed")

    def test_round_trip_tiny_Q(self, tiny_Q):
        model  = qubo_to_ising(tiny_Q)
        Q_back = ising_to_qubo(model)
        np.testing.assert_allclose(tiny_Q, Q_back, atol=1e-10)

    def test_round_trip_identity(self):
        Q = np.diag([1.0, 2.0, 3.0, 4.0])
        model  = qubo_to_ising(Q)
        Q_back = ising_to_qubo(model)
        np.testing.assert_allclose(Q, Q_back, atol=1e-10)

    def test_round_trip_random_symmetric(self):
        rng = np.random.default_rng(99)
        A   = rng.standard_normal((6, 6))
        Q   = 0.5 * (A + A.T)
        model  = qubo_to_ising(Q)
        Q_back = ising_to_qubo(model)
        np.testing.assert_allclose(Q, Q_back, atol=1e-8)

    def test_ising_to_qubo_wrong_type_raises(self):
        with pytest.raises(TypeError, match="IsingModel"):
            ising_to_qubo("not_a_model")


# ---------------------------------------------------------------------------
# 5. IsingModel.validate()
# ---------------------------------------------------------------------------

class TestIsingModelValidate:

    def test_valid_model_passes(self, ising_model):
        report = ising_model.validate()
        assert report["passed"] is True

    def test_all_checks_true_for_valid_model(self, ising_model):
        report = ising_model.validate()
        for key, val in report.items():
            assert val is True, f"Validation check '{key}' failed unexpectedly"

    def test_nan_h_fails(self, ising_model):
        bad = IsingModel(
            h=np.full(ising_model.n_spins, np.nan),
            J=ising_model.J.copy(),
            offset=ising_model.offset,
            n_spins=ising_model.n_spins,
        )
        report = bad.validate()
        assert report["h_finite"] is False
        assert report["passed"] is False

    def test_asymmetric_J_fails(self, ising_model):
        J_bad = ising_model.J.copy()
        J_bad[0, 1] += 99.0   # break symmetry
        bad = IsingModel(
            h=ising_model.h.copy(),
            J=J_bad,
            offset=ising_model.offset,
            n_spins=ising_model.n_spins,
        )
        report = bad.validate()
        assert report["J_symmetric"] is False
        assert report["passed"] is False

    def test_nonzero_diagonal_J_fails(self, ising_model):
        J_bad = ising_model.J.copy()
        J_bad[0, 0] = 5.0
        bad = IsingModel(
            h=ising_model.h.copy(),
            J=J_bad,
            offset=ising_model.offset,
            n_spins=ising_model.n_spins,
        )
        report = bad.validate()
        assert report["J_diagonal_zero"] is False
        assert report["passed"] is False

    def test_wrong_dimensions_fails(self, ising_model):
        bad = IsingModel(
            h=np.zeros(5),          # wrong size
            J=ising_model.J.copy(),
            offset=ising_model.offset,
            n_spins=ising_model.n_spins,
        )
        report = bad.validate()
        assert report["dimensions_consistent"] is False
        assert report["passed"] is False


# ---------------------------------------------------------------------------
# 6. IsingModel.summary()
# ---------------------------------------------------------------------------

class TestIsingModelSummary:

    def test_summary_returns_string(self, ising_model):
        s = ising_model.summary()
        assert isinstance(s, str)

    def test_summary_contains_key_fields(self, ising_model):
        s = ising_model.summary()
        assert "Spins" in s
        assert "offset" in s or "offset" in s.lower()
        assert "passed" in s.lower() or "Validation" in s


# ---------------------------------------------------------------------------
# 7. IsingModel.save() / IsingModel.load()
# ---------------------------------------------------------------------------

class TestIsingModelSaveLoad:

    def test_save_creates_files(self, ising_model):
        with tempfile.TemporaryDirectory() as tmp:
            ising_model.save(tmp)
            assert (Path(tmp) / "ising_h.npy").exists()
            assert (Path(tmp) / "ising_J.npy").exists()
            assert (Path(tmp) / "ising_meta.json").exists()

    def test_load_recovers_h(self, ising_model):
        with tempfile.TemporaryDirectory() as tmp:
            ising_model.save(tmp)
            loaded = IsingModel.load(tmp)
            np.testing.assert_allclose(loaded.h, ising_model.h, atol=1e-12)

    def test_load_recovers_J(self, ising_model):
        with tempfile.TemporaryDirectory() as tmp:
            ising_model.save(tmp)
            loaded = IsingModel.load(tmp)
            np.testing.assert_allclose(loaded.J, ising_model.J, atol=1e-12)

    def test_load_recovers_offset(self, ising_model):
        with tempfile.TemporaryDirectory() as tmp:
            ising_model.save(tmp)
            loaded = IsingModel.load(tmp)
            assert loaded.offset == pytest.approx(ising_model.offset)

    def test_load_recovers_n_spins(self, ising_model):
        with tempfile.TemporaryDirectory() as tmp:
            ising_model.save(tmp)
            loaded = IsingModel.load(tmp)
            assert loaded.n_spins == ising_model.n_spins

    def test_loaded_model_validates(self, ising_model):
        with tempfile.TemporaryDirectory() as tmp:
            ising_model.save(tmp)
            loaded = IsingModel.load(tmp)
            assert loaded.validate()["passed"] is True

    def test_save_creates_directory_if_missing(self, ising_model):
        with tempfile.TemporaryDirectory() as tmp:
            new_dir = Path(tmp) / "subdir" / "nested"
            ising_model.save(new_dir)
            assert (new_dir / "ising_h.npy").exists()

    def test_meta_json_contains_offset(self, ising_model):
        with tempfile.TemporaryDirectory() as tmp:
            ising_model.save(tmp)
            with open(Path(tmp) / "ising_meta.json") as f:
                meta = json.load(f)
            assert "offset" in meta
            assert abs(meta["offset"] - ising_model.offset) < 1e-10


# ---------------------------------------------------------------------------
# 8. ising_energy -- correctness and edge cases
# ---------------------------------------------------------------------------

class TestIsingEnergy:

    def test_energy_is_float(self, ising_model):
        s = np.ones(ising_model.n_spins)
        assert isinstance(ising_energy(ising_model, s), float)

    def test_energy_reproducible(self, ising_model):
        s = np.ones(ising_model.n_spins)
        assert ising_energy(ising_model, s) == ising_energy(ising_model, s)

    def test_tiny_Q_manual_all_up(self, tiny_model):
        # tiny_Q = [[2,1],[1,3]]
        # J_{01}=0.5, h_0=-1.5, h_1=-2.0, offset=3.0
        # s=[+1,+1]:
        #   coupling = 0.5 * s^T J s = 0.5*(0+0.5+0.5+0) = 0.5
        #   field    = h^T s = -1.5 + (-2.0) = -3.5
        #   H = 0.5 - 3.5 + 3.0 = 0.0  (== E_qubo(x=[0,0]) = 0)
        s = np.ones(2)
        e = ising_energy(tiny_model, s)
        assert e == pytest.approx(0.0, abs=1e-10)

    def test_tiny_Q_manual_all_down(self, tiny_model):
        # s=[-1,-1]:
        #   coupling = 0.5 * s^T J s = 0.5*(0+0.5+0.5+0) = 0.5
        #   field    = h^T s = 1.5 + 2.0 = 3.5
        #   H = 0.5 + 3.5 + 3.0 = 7.0  (== E_qubo(x=[1,1]) = 7)
        s = -np.ones(2)
        e = ising_energy(tiny_model, s)
        assert e == pytest.approx(7.0, abs=1e-10)

    def test_wrong_spin_values_raises(self, ising_model):
        s = np.zeros(ising_model.n_spins)   # 0 is not +-1
        with pytest.raises(ValueError, match=r"\{-1, \+1\}"):
            ising_energy(ising_model, s)

    def test_wrong_spin_shape_raises(self, ising_model):
        s = np.ones(ising_model.n_spins + 1)
        with pytest.raises(ValueError, match="shape"):
            ising_energy(ising_model, s)

    def test_wrong_spin_type_raises(self, ising_model):
        with pytest.raises(TypeError, match="ndarray"):
            ising_energy(ising_model, [1, -1, 1])


# ---------------------------------------------------------------------------
# 9. _validate_qubo -- invalid inputs
# ---------------------------------------------------------------------------

class TestValidateQubo:

    def test_non_array_raises_type_error(self):
        with pytest.raises(TypeError, match="ndarray"):
            _validate_qubo([[1, 0], [0, 1]])

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="square"):
            _validate_qubo(np.ones((3, 4)))

    def test_1d_raises(self):
        with pytest.raises(ValueError, match="square"):
            _validate_qubo(np.ones(4))

    def test_nan_raises(self):
        Q = np.array([[1.0, np.nan], [np.nan, 1.0]])
        with pytest.raises(ValueError, match="NaN or Inf"):
            _validate_qubo(Q)

    def test_inf_raises(self):
        Q = np.array([[np.inf, 0.0], [0.0, 1.0]])
        with pytest.raises(ValueError, match="NaN or Inf"):
            _validate_qubo(Q)

    def test_asymmetric_raises(self):
        Q = np.array([[1.0, 2.0], [0.0, 1.0]])
        with pytest.raises(ValueError, match="symmetric"):
            _validate_qubo(Q)

    def test_valid_passes_silently(self):
        Q = np.array([[2.0, 1.0], [1.0, 3.0]])
        _validate_qubo(Q)   # must not raise


# ---------------------------------------------------------------------------
# 10. _validate_spins -- invalid inputs
# ---------------------------------------------------------------------------

class TestValidateSpins:

    def test_non_array_raises(self):
        with pytest.raises(TypeError, match="ndarray"):
            _validate_spins([1, -1], 2)

    def test_wrong_shape_raises(self):
        with pytest.raises(ValueError, match="shape"):
            _validate_spins(np.ones(3), 4)

    def test_invalid_values_raises(self):
        with pytest.raises(ValueError, match=r"\{-1, \+1\}"):
            _validate_spins(np.array([0.0, 1.0]), 2)

    def test_float_spins_valid(self):
        _validate_spins(np.array([1.0, -1.0]), 2)   # must not raise

    def test_int_spins_valid(self):
        _validate_spins(np.array([1, -1, 1, -1], dtype=float), 4)


# ---------------------------------------------------------------------------
# 11. sample_ising_energy
# ---------------------------------------------------------------------------

class TestSampleIsingEnergy:

    def test_returns_expected_keys(self, ising_model):
        result = sample_ising_energy(ising_model, n_samples=100, seed=42)
        for key in ("min_energy", "max_energy", "mean_energy", "best_spins", "best_energy"):
            assert key in result

    def test_min_le_mean_le_max(self, ising_model):
        result = sample_ising_energy(ising_model, n_samples=200, seed=0)
        assert result["min_energy"] <= result["mean_energy"] <= result["max_energy"]

    def test_best_spins_are_valid(self, ising_model):
        result = sample_ising_energy(ising_model, n_samples=100, seed=7)
        s = result["best_spins"]
        assert set(s).issubset({-1.0, 1.0})
        assert s.shape == (ising_model.n_spins,)

    def test_best_energy_matches_best_spins(self, ising_model):
        result = sample_ising_energy(ising_model, n_samples=100, seed=3)
        e_recomputed = ising_energy(ising_model, result["best_spins"])
        assert e_recomputed == pytest.approx(result["best_energy"], abs=1e-8)

    def test_reproducible_with_same_seed(self, ising_model):
        r1 = sample_ising_energy(ising_model, n_samples=100, seed=42)
        r2 = sample_ising_energy(ising_model, n_samples=100, seed=42)
        assert r1["min_energy"] == r2["min_energy"]
        np.testing.assert_array_equal(r1["best_spins"], r2["best_spins"])

    def test_min_energy_is_float(self, ising_model):
        result = sample_ising_energy(ising_model, n_samples=50, seed=0)
        assert isinstance(result["min_energy"], float)


# ---------------------------------------------------------------------------
# 12. Full-scale 10-asset Ising model
# ---------------------------------------------------------------------------

class TestFullScaleIsingModel:
    """Integration tests using the actual 10-asset Phase 2B data."""

    @pytest.fixture(scope="class")
    def full_model(self) -> IsingModel:
        """Build the 40-spin Ising model from Phase 2B data."""
        processed = Path("datasets/processed")
        import pandas as pd
        er  = pd.read_csv(processed / "expected_returns.csv",  index_col=0)
        cov = pd.read_csv(processed / "covariance_matrix.csv", index_col=0)
        tickers = er.index.tolist()
        mu      = er["Expected_Return"].values.astype(float)
        sigma   = cov.loc[tickers, tickers].values.astype(float)
        sigma   = 0.5 * (sigma + sigma.T)
        problem = PortfolioInput(
            assets=tickers,
            expected_returns=mu,
            covariance_matrix=sigma,
            risk_aversion=2.0,
        )
        config = QUBOConfig(n_bits=4, cardinality=5)
        Q = build_qubo_matrix(problem, config)
        return qubo_to_ising(Q)

    def test_n_spins_is_40(self, full_model):
        assert full_model.n_spins == 40

    def test_J_shape_40x40(self, full_model):
        assert full_model.J.shape == (40, 40)

    def test_h_shape_40(self, full_model):
        assert full_model.h.shape == (40,)

    def test_validation_passes(self, full_model):
        assert full_model.validate()["passed"] is True

    def test_round_trip_full_scale(self, full_model):
        Q_back = ising_to_qubo(full_model)
        processed = Path("datasets/processed")
        import pandas as pd
        er  = pd.read_csv(processed / "expected_returns.csv",  index_col=0)
        cov = pd.read_csv(processed / "covariance_matrix.csv", index_col=0)
        tickers = er.index.tolist()
        mu      = er["Expected_Return"].values.astype(float)
        sigma   = cov.loc[tickers, tickers].values.astype(float)
        sigma   = 0.5 * (sigma + sigma.T)
        problem = PortfolioInput(
            assets=tickers, expected_returns=mu,
            covariance_matrix=sigma, risk_aversion=2.0,
        )
        config = QUBOConfig(n_bits=4, cardinality=5)
        Q_orig = build_qubo_matrix(problem, config)
        np.testing.assert_allclose(Q_orig, Q_back, atol=1e-8)
