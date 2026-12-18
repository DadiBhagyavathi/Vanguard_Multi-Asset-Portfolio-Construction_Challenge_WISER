"""
Selection QUBO Formulation (1 Qubit per Asset)
==============================================
Replaces the 20-qubit weight-bit encoding with a clean 1-qubit-per-asset
subset-selection QUBO.

Why 1 qubit per asset instead of weight-bit discretization?
---------------------------------------------------------
With B=2 bits per asset across 10 assets, the old QUBO needed 20 qubits and
only gave weights in {0.0, 0.25, 0.50, 0.75}. That forced continuous rules like
``sum(w) = 1`` and ``w_i <= 0.4`` into brittle quadratic penalties.

Here, each binary variable ``z_i in {0, 1}`` simply answers:
    z_i = 1  -> include asset i in the K-asset portfolio
    z_i = 0  -> leave asset i out

Once the quantum solver picks the K-asset subset, ``allocate_subset()`` solves
the exact continuous weights with CVXPY in milliseconds.

Objective minimized:
    f(z) = lam * (z^T Sigma z) / K^2  -  (mu^T z) / K  +  P * (sum(z) - K)^2
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from src.optimization.portfolio_model import PortfolioInput
from src.quantum.ising import IsingModel, ising_energy, qubo_to_ising
from src.quantum.qubo import qubo_energy


def _validate_selection_inputs(
    problem: PortfolioInput,
    K: int,
    risk_aversion: float | None,
    penalty_mult: float,
) -> float:
    """Validate inputs and return the effective positive risk aversion."""
    if not isinstance(problem, PortfolioInput):
        raise TypeError(f"problem must be PortfolioInput, got {type(problem)}")

    n = problem.n_assets
    if not isinstance(K, (int, np.integer)) or K < 1 or K > n:
        raise ValueError(f"K must be an integer in [1, {n}], got {K}")

    lam = float(problem.risk_aversion if risk_aversion is None else risk_aversion)
    if lam <= 0:
        raise ValueError(f"risk_aversion must be positive, got {lam}")
    if penalty_mult <= 0:
        raise ValueError(f"penalty_mult must be positive, got {penalty_mult}")

    mu = problem.expected_returns
    sigma = problem.covariance_matrix
    if not np.isfinite(mu).all() or not np.isfinite(sigma).all():
        raise ValueError("problem contains NaN or Inf values")
    if not np.allclose(sigma, sigma.T, atol=1e-8):
        raise ValueError("covariance_matrix must be symmetric")

    return lam


def compute_selection_penalty(
    problem: PortfolioInput,
    K: int,
    risk_aversion: float | None = None,
    penalty_mult: float = 2.0,
) -> float:
    """
    Compute the cardinality penalty P from an explicit objective bound.

    Why this formula?
    -----------------
    Flipping one asset bit changes the return term by at most max|mu| / K
    and the risk term by at most lam * max_i sum_j |Sigma_ij| / K^2 (up to
    factor 2 for off-diagonal terms). Multiplying this bound by
    ``penalty_mult`` (default 2.0) guarantees that violating ``sum(z) = K``
    always costs more than any single-asset improvement in risk/return,
    without needing an arbitrary hard-coded floor like 1.0.
    """
    lam = _validate_selection_inputs(problem, K, risk_aversion, penalty_mult)
    max_abs_mu = float(np.max(np.abs(problem.expected_returns)))
    max_cov_row_sum = float(np.max(np.sum(np.abs(problem.covariance_matrix), axis=1)))

    # Bound on how much one asset flip can improve the equal-weight objective
    single_asset_bound = (max_abs_mu / K) + lam * (max_cov_row_sum / (K ** 2))
    penalty = float(penalty_mult * single_asset_bound)

    # Guard only against degenerate all-zero test inputs so sum(z)=K still holds
    return max(penalty, 1e-9)


def build_selection_qubo(
    problem: PortfolioInput,
    K: int,
    risk_aversion: float | None = None,
    penalty_mult: float = 2.0,
) -> np.ndarray:
    """
    Build the n x n QUBO matrix Q for selecting exactly K out of n assets.

    Minimizing z^T Q z over z in {0, 1}^n is equivalent (up to the constant
    P * K^2) to minimizing:
        f(z) = lam * (z^T Sigma z) / K^2 - (mu^T z) / K + P * (sum(z) - K)^2
    """
    lam = _validate_selection_inputs(problem, K, risk_aversion, penalty_mult)
    n = problem.n_assets
    mu = problem.expected_returns
    sigma = 0.5 * (problem.covariance_matrix + problem.covariance_matrix.T)
    penalty = compute_selection_penalty(problem, K, risk_aversion=lam, penalty_mult=penalty_mult)

    # 1. Equal-weight risk term: (lam / K^2) * z^T Sigma z
    Q_risk = (lam / (K ** 2)) * sigma

    # 2. Equal-weight return term: -(1 / K) * mu^T z (placed on diagonal since z_i^2 = z_i)
    Q_ret = np.diag(-mu / float(K))

    # 3. Cardinality penalty: P * (sum(z) - K)^2 = P * (z^T (11^T) z - 2K * sum(z) + K^2)
    Q_card = np.ones((n, n), dtype=float)
    np.fill_diagonal(Q_card, 1.0 - 2.0 * K)
    Q_card *= penalty

    Q = Q_risk + Q_ret + Q_card
    # Enforce exact symmetry for downstream Ising conversion
    return 0.5 * (Q + Q.T)


def selection_objective(
    problem: PortfolioInput,
    z: np.ndarray,
    K: int,
    risk_aversion: float | None = None,
    penalty_mult: float = 2.0,
) -> float:
    """
    Evaluate f(z) directly, including the constant P * K^2 dropped from z^T Q z.
    """
    lam = _validate_selection_inputs(problem, K, risk_aversion, penalty_mult)
    z_arr = np.asarray(z, dtype=float)
    if z_arr.shape != (problem.n_assets,):
        raise ValueError(f"z must have shape ({problem.n_assets},), got {z_arr.shape}")

    penalty = compute_selection_penalty(problem, K, risk_aversion=lam, penalty_mult=penalty_mult)
    risk = (lam / (K ** 2)) * float(z_arr @ problem.covariance_matrix @ z_arr)
    ret = float(problem.expected_returns @ z_arr) / float(K)
    card_pen = penalty * float((z_arr.sum() - K) ** 2)
    return risk - ret + card_pen


def verify_selection_energy_table(
    problem: PortfolioInput,
    K: int,
    risk_aversion: float | None = None,
    penalty_mult: float = 2.0,
    atol: float = 1e-8,
) -> dict[str, Any]:
    """
    Exhaustively check all 2^n bitstrings (for n <= 12):
      1. Ising energy == QUBO energy + constant for EVERY bitstring.
      2. Direct objective f(z) == QUBO energy + P * K^2 for EVERY bitstring.
      3. The global minimum state has Hamming weight == K (feasible).
    """
    n = problem.n_assets
    if n > 12:
        raise ValueError(f"Exact energy-table check requires n <= 12, got n={n}")

    lam = _validate_selection_inputs(problem, K, risk_aversion, penalty_mult)
    Q = build_selection_qubo(problem, K, risk_aversion=lam, penalty_mult=penalty_mult)
    model: IsingModel = qubo_to_ising(Q)
    penalty = compute_selection_penalty(problem, K, risk_aversion=lam, penalty_mult=penalty_mult)
    qubo_const = penalty * (K ** 2)

    max_ising_diff = 0.0
    max_no_offset_diff = 0.0
    max_f_diff = 0.0

    best_energy = float("inf")
    best_z = None

    for bits in itertools.product((0, 1), repeat=n):
        z = np.array(bits, dtype=float)
        # Standard QUBO -> Ising mapping: z_i = (1 - s_i) / 2  <=>  s_i = 1 - 2*z_i
        spins = 1.0 - 2.0 * z

        e_qubo = qubo_energy(Q, z)
        e_ising = ising_energy(model, spins)
        e_ising_no_offset = 0.5 * float(spins @ model.J @ spins) + float(model.h @ spins)
        e_obj = selection_objective(problem, z, K, risk_aversion=lam, penalty_mult=penalty_mult)

        # ising_energy() includes model.offset, so e_ising == e_qubo exactly
        max_ising_diff = max(max_ising_diff, abs(e_ising - e_qubo))
        # Without offset, Ising differs from QUBO by the constant (-model.offset)
        max_no_offset_diff = max(max_no_offset_diff, abs((e_ising_no_offset + model.offset) - e_qubo))
        # Direct objective f(z) differs from z^T Q z by constant P * K^2
        max_f_diff = max(max_f_diff, abs((e_obj - qubo_const) - e_qubo))

        if e_qubo < best_energy:
            best_energy = e_qubo
            best_z = z.copy()

    best_card = int(best_z.sum()) if best_z is not None else -1
    min_feasible = best_card == K
    passed = (
        max_ising_diff < atol
        and max_no_offset_diff < atol
        and max_f_diff < atol
        and min_feasible
    )

    return {
        "n_assets": n,
        "cardinality": K,
        "n_states": 2 ** n,
        "penalty": penalty,
        "ising_offset": model.offset,
        "qubo_to_f_constant": qubo_const,
        "max_ising_qubo_diff": max_ising_diff,
        "max_no_offset_diff": max_no_offset_diff,
        "max_f_qubo_diff": max_f_diff,
        "min_qubo_energy": best_energy,
        "best_z": best_z.astype(int).tolist() if best_z is not None else [],
        "best_cardinality": best_card,
        "min_state_is_feasible": min_feasible,
        "passed": passed,
    }
