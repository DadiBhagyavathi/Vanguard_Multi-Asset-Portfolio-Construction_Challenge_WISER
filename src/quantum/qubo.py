"""
QUBO Formulation — Phase 5
==========================
Converts the continuous Markowitz portfolio optimization problem into a
Quadratic Unconstrained Binary Optimization (QUBO) problem of the form:

    minimize  x^T Q x

where x ∈ {0,1}^(n*B) is the binary encoding of portfolio weights and Q
encodes the objective (risk − return) plus constraint penalty terms.

Binary Encoding
---------------
Each continuous weight wᵢ ∈ [0, 1] is approximated using B bits:

    wᵢ ≈ Σₖ₌₀^(B-1)  2^(-(k+1)) · xᵢₖ

For B=4 bits:  wᵢ ≈ 0.5·x₀ + 0.25·x₁ + 0.125·x₂ + 0.0625·x₃

This maps n assets × B bits → a binary vector x of length N = n*B.

QUBO Matrix Structure
---------------------
Q = Q_return + Q_risk + A·Q_budget + B_pen·Q_cardinality + C·Q_max_weight

where:
    Q_return       — diagonal, encodes −λ_ret · μᵢ per binary variable
    Q_risk         — encodes λ · wᵢwⱼΣᵢⱼ via bit-weight products
    Q_budget       — penalty for (Σwᵢ − 1)² ≠ 0
    Q_cardinality  — penalty for (Σzᵢ − K)² ≠ 0  (asset selection)
    Q_max_weight   — penalty for wᵢ > w_max

Phase 6 input
-------------
The Q matrix produced here is the direct input to the Ising Hamiltonian
conversion in Phase 6 via the substitution xᵢ = (1 − sᵢ) / 2.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from src.optimization.portfolio_model import PortfolioInput


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class QUBOConfig:
    """
    All tunable parameters for the QUBO formulation.

    Attributes
    ----------
    n_bits : int
        Number of bits B used to encode each portfolio weight.
        Higher B → finer weight resolution but more qubits required.
        Total qubits = n_assets * n_bits.
    cardinality : int
        Number of assets K to select (cardinality constraint Σzᵢ = K).
    penalty_budget : float
        Penalty coefficient A for the budget constraint (Σwᵢ = 1).
        Must be large enough to dominate the objective terms.
    penalty_cardinality : float
        Penalty coefficient for the cardinality constraint (Σzᵢ = K).
    penalty_max_weight : float
        Penalty coefficient for the per-asset maximum weight constraint.
    max_weight : float
        Maximum allowed weight per asset (default 0.20 = 20%).
    risk_aversion : float | None
        Overrides PortfolioInput.risk_aversion when set.
    """
    n_bits: int = 4
    cardinality: int = 5
    penalty_budget: float = 10.0
    penalty_cardinality: float = 10.0
    penalty_max_weight: float = 5.0
    max_weight: float = 0.20
    risk_aversion: float | None = None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_inputs(problem: PortfolioInput, config: QUBOConfig) -> None:
    """
    Validate all inputs before QUBO construction.

    Raises
    ------
    TypeError  — wrong argument types
    ValueError — invalid shapes, NaNs, or non-positive penalties
    """
    if not isinstance(problem, PortfolioInput):
        raise TypeError(f"problem must be PortfolioInput, got {type(problem)}")
    if not isinstance(config, QUBOConfig):
        raise TypeError(f"config must be QUBOConfig, got {type(config)}")

    n = problem.n_assets
    mu = problem.expected_returns
    sigma = problem.covariance_matrix

    # Shape checks
    if mu.shape != (n,):
        raise ValueError(f"expected_returns shape {mu.shape} != ({n},)")
    if sigma.shape != (n, n):
        raise ValueError(f"covariance_matrix shape {sigma.shape} != ({n},{n})")

    # NaN / Inf checks
    if not np.isfinite(mu).all():
        raise ValueError("expected_returns contains NaN or Inf values")
    if not np.isfinite(sigma).all():
        raise ValueError("covariance_matrix contains NaN or Inf values")

    # Symmetry check on covariance matrix
    if not np.allclose(sigma, sigma.T, atol=1e-8):
        raise ValueError("covariance_matrix is not symmetric")

    # Penalty positivity
    if config.penalty_budget <= 0:
        raise ValueError(f"penalty_budget must be > 0, got {config.penalty_budget}")
    if config.penalty_cardinality <= 0:
        raise ValueError(f"penalty_cardinality must be > 0, got {config.penalty_cardinality}")
    if config.penalty_max_weight <= 0:
        raise ValueError(f"penalty_max_weight must be > 0, got {config.penalty_max_weight}")

    # Bit precision
    if config.n_bits < 1 or config.n_bits > 10:
        raise ValueError(f"n_bits must be in [1, 10], got {config.n_bits}")

    # Cardinality
    if config.cardinality < 1 or config.cardinality > n:
        raise ValueError(f"cardinality must be in [1, {n}], got {config.cardinality}")

    # Max weight
    if not (0.0 < config.max_weight <= 1.0):
        raise ValueError(f"max_weight must be in (0, 1], got {config.max_weight}")


# ---------------------------------------------------------------------------
# Binary encoding
# ---------------------------------------------------------------------------

def bit_weights(n_bits: int) -> np.ndarray:
    """
    Return the fixed-point binary coefficient vector for B bits.

    The k-th bit (0-indexed) has weight 2^(-(k+1)).

    Example (B=4): [0.5, 0.25, 0.125, 0.0625]
    Maximum representable value: 1 − 2^(−B)

    Parameters
    ----------
    n_bits : int
        Number of bits per asset weight.

    Returns
    -------
    ndarray of shape (n_bits,)
    """
    return np.array([2.0 ** (-(k + 1)) for k in range(n_bits)])


def encode_weight(w: float, n_bits: int) -> np.ndarray:
    """
    Encode a single continuous weight w ∈ [0, 1] into a binary vector.

    Uses greedy bit-by-bit encoding (binary fixed-point approximation).

    Parameters
    ----------
    w : float
        Continuous weight to encode. Clipped to [0, 1].
    n_bits : int
        Number of bits to use.

    Returns
    -------
    ndarray of shape (n_bits,) with values in {0, 1}
    """
    w = float(np.clip(w, 0.0, 1.0))
    bits = np.zeros(n_bits, dtype=float)
    bw = bit_weights(n_bits)
    remainder = w
    for k in range(n_bits):
        if remainder >= bw[k]:
            bits[k] = 1.0
            remainder -= bw[k]
    return bits


def decode_binary_weights(x: np.ndarray, n_assets: int, n_bits: int) -> np.ndarray:
    """
    Decode a binary vector x back into continuous portfolio weights.

    Parameters
    ----------
    x : ndarray of shape (n_assets * n_bits,)
        Binary variable vector.
    n_assets : int
        Number of assets n.
    n_bits : int
        Number of bits per asset B.

    Returns
    -------
    ndarray of shape (n_assets,) — decoded continuous weights
    """
    if x.shape != (n_assets * n_bits,):
        raise ValueError(
            f"x shape {x.shape} != ({n_assets * n_bits},) for n={n_assets}, B={n_bits}"
        )
    bw = bit_weights(n_bits)
    weights = np.zeros(n_assets)
    for i in range(n_assets):
        bits_i = x[i * n_bits: (i + 1) * n_bits]
        weights[i] = float(bw @ bits_i)
    return weights


def binary_weight_matrix(n_assets: int, n_bits: int) -> np.ndarray:
    """
    Build the (n_assets, n_assets * n_bits) mapping matrix W such that:

        w = W @ x

    where w ∈ ℝⁿ are continuous weights and x ∈ {0,1}^(n*B) is the
    binary variable vector.

    Row i of W contains the bit-weight coefficients for asset i at
    columns [i*B, (i+1)*B) and zeros elsewhere.

    Parameters
    ----------
    n_assets : int
    n_bits : int

    Returns
    -------
    ndarray of shape (n_assets, n_assets * n_bits)
    """
    N = n_assets * n_bits
    W = np.zeros((n_assets, N))
    bw = bit_weights(n_bits)
    for i in range(n_assets):
        W[i, i * n_bits: (i + 1) * n_bits] = bw
    return W


# ---------------------------------------------------------------------------
# Objective matrix components
# ---------------------------------------------------------------------------

def _return_matrix(
    mu: np.ndarray,
    W: np.ndarray,
    risk_aversion: float,
) -> np.ndarray:
    """
    Build the return component of the QUBO objective.

    The portfolio return term in the Markowitz objective is:
        maximize  μᵀw  =  μᵀ W x

    In QUBO (minimization) form this becomes:
        minimize  −μᵀ W x

    Since QUBO is x^T Q x, the linear term −μᵀWx is placed on the
    diagonal of Q:
        Q_return[k,k] = −(μᵀW)_k  for each binary variable k

    The risk_aversion parameter scales the return term so it is
    commensurate with the risk term in the combined objective.

    Parameters
    ----------
    mu : ndarray (n,)
    W  : ndarray (n, N)  — binary weight mapping matrix
    risk_aversion : float — λ, used to scale return vs risk

    Returns
    -------
    ndarray of shape (N, N) — diagonal matrix
    """
    N = W.shape[1]
    linear = mu @ W          # shape (N,)
    Q_ret = np.zeros((N, N))
    np.fill_diagonal(Q_ret, -linear)
    return Q_ret


def _risk_matrix(
    sigma: np.ndarray,
    W: np.ndarray,
    risk_aversion: float,
) -> np.ndarray:
    """
    Build the risk component of the QUBO objective.

    The portfolio variance term is:
        minimize  λ · wᵀΣw  =  λ · (Wx)ᵀ Σ (Wx)  =  λ · xᵀ (WᵀΣW) x

    So:
        Q_risk = λ · Wᵀ Σ W

    This is a full (N, N) symmetric positive semidefinite matrix.

    Parameters
    ----------
    sigma : ndarray (n, n) — covariance matrix
    W     : ndarray (n, N) — binary weight mapping matrix
    risk_aversion : float  — λ

    Returns
    -------
    ndarray of shape (N, N)
    """
    Q_risk = risk_aversion * (W.T @ sigma @ W)
    # Enforce exact symmetry (numerical safety)
    return 0.5 * (Q_risk + Q_risk.T)


# ---------------------------------------------------------------------------
# Constraint penalty matrices
# ---------------------------------------------------------------------------

def _budget_penalty_matrix(W: np.ndarray, penalty: float) -> np.ndarray:
    """
    Build the budget constraint penalty matrix.

    Budget constraint:  Σᵢ wᵢ = 1  →  (1ᵀ W x − 1)² = 0

    Expanding:
        (1ᵀ W x − 1)² = xᵀ (WᵀW) x  −  2·(1ᵀW) x  +  1

    In QUBO form (ignoring the constant):
        Q_budget = Wᵀ·(1·1ᵀ)·W  −  diag(2·1ᵀW)  [absorbed into diagonal]

    Equivalently, let v = 1ᵀW (row sum of W, shape (N,)):
        Q_budget[j,k] = v[j] · v[k]   for j ≠ k
        Q_budget[k,k] = v[k]² − 2·v[k]   (diagonal absorbs the −2v term)

    Full derivation:
        (vᵀx − 1)² = xᵀ(vvᵀ)x − 2vᵀx + 1
        QUBO diagonal gets:  v[k]² − 2v[k]
        QUBO off-diagonal:   2·v[j]·v[k]  (factor 2 from symmetry, then
                             stored as v[j]*v[k] in upper triangle and
                             symmetrized)

    Parameters
    ----------
    W       : ndarray (n, N)
    penalty : float — coefficient A

    Returns
    -------
    ndarray of shape (N, N)
    """
    n_assets = W.shape[0]
    ones = np.ones(n_assets)
    v = ones @ W          # shape (N,) — sum of bit-weights across all assets
    # Outer product gives the quadratic term
    Q = np.outer(v, v)    # v[j]*v[k] for all j,k
    # Diagonal correction for the linear term −2vᵀx
    np.fill_diagonal(Q, np.diag(Q) - 2.0 * v)
    return penalty * Q


def _cardinality_penalty_matrix(
    n_assets: int,
    n_bits: int,
    cardinality: int,
    penalty: float,
) -> np.ndarray:
    """
    DEPRECATED: Build the legacy cardinality constraint penalty matrix.

    Why this is flawed and deprecated:
    -----------------------------------
    This formulation approximates asset selection z_i by ONLY the most
    significant bit (MSB, weight 0.5) of each asset. Any asset whose weight
    uses lower bits (e.g. bits=[0, 1] -> w_i = 0.25) has MSB=0 and is treated
    as unselected by the penalty. Use ``src/quantum/selection_qubo.py``
    (1 qubit per asset) instead.
    """
    warnings.warn(
        "_cardinality_penalty_matrix only checks the MSB of each asset and is "
        "deprecated; use src.quantum.selection_qubo.build_selection_qubo instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    N = n_assets * n_bits
    # Legacy selection indicator: 1 at the most-significant bit of each asset
    s = np.zeros(N)
    for i in range(n_assets):
        s[i * n_bits] = 1.0   # MSB of asset i

    Q = np.outer(s, s)
    np.fill_diagonal(Q, np.diag(Q) - 2.0 * cardinality * s)
    return penalty * Q


def _max_weight_penalty_matrix(
    W: np.ndarray,
    max_weight: float,
    penalty: float,
) -> np.ndarray:
    """
    DEPRECATED: Build the legacy per-asset maximum weight penalty matrix.

    Why this is flawed and deprecated:
    -----------------------------------
    Penalizing sum_i (w_i - w_max)^2 is symmetric around w_max: it penalizes
    w_i = 0 just as strongly as w_i = 2 * w_max, which pulls EVERY asset
    (including unselected ones) toward holding weight w_max and fights the
    sum(w) = 1 budget constraint. True inequality caps w_i <= w_max cannot be
    expressed cleanly without slack bits. Use ``selection_qubo.py`` +
    ``allocate_subset()`` instead.
    """
    warnings.warn(
        "_max_weight_penalty_matrix penalizes (w_i - w_max)^2 and pulls all "
        "weights toward w_max; it is deprecated in favor of selection_qubo + allocate_subset.",
        DeprecationWarning,
        stacklevel=2,
    )
    n_assets, N = W.shape
    Q = np.zeros((N, N))
    for i in range(n_assets):
        wi = W[i, :]                          # bit-weight row for asset i
        Q += np.outer(wi, wi)                 # quadratic term
        np.fill_diagonal(Q, np.diag(Q) - 2.0 * max_weight * wi)   # linear term
    return penalty * Q


# ---------------------------------------------------------------------------
# Main QUBO builder
# ---------------------------------------------------------------------------

def build_qubo_matrix(
    problem: PortfolioInput,
    config: QUBOConfig | None = None,
) -> np.ndarray:
    """
    DEPRECATED legacy multi-bit weight-encoding QUBO builder.

    Construct the full QUBO matrix Q for the portfolio optimization problem.
    For new code, use ``src.quantum.selection_qubo.build_selection_qubo`` (1 qubit
    per asset) paired with ``allocate_subset`` for exact continuous weights.

    The complete QUBO objective is:

        minimize  xᵀQx

    where:

        Q = Q_return + Q_risk + A·Q_budget + B·Q_cardinality + C·Q_max_weight

    and x ∈ {0,1}^(n*B) is the binary encoding of portfolio weights.

    Parameters
    ----------
    problem : PortfolioInput
        Portfolio data: assets, expected_returns (μ), covariance_matrix (Σ),
        risk_aversion (λ).
    config : QUBOConfig, optional
        QUBO hyperparameters. Uses defaults if not provided.

    Returns
    -------
    Q : ndarray of shape (n*B, n*B)
        Symmetric QUBO matrix. Direct input to Phase 6 (Ising conversion).

    Raises
    ------
    TypeError  — invalid argument types
    ValueError — invalid shapes, NaNs, non-positive penalties
    """
    if config is None:
        config = QUBOConfig()

    _validate_inputs(problem, config)

    lam = config.risk_aversion if config.risk_aversion is not None else problem.risk_aversion
    n = problem.n_assets
    mu = problem.expected_returns
    sigma = problem.covariance_matrix
    B = config.n_bits

    # Binary weight mapping matrix W: shape (n, n*B)
    W = binary_weight_matrix(n, B)

    # Build each component
    Q_ret  = _return_matrix(mu, W, lam)
    Q_risk = _risk_matrix(sigma, W, lam)
    Q_bud  = _budget_penalty_matrix(W, config.penalty_budget)
    Q_card = _cardinality_penalty_matrix(n, B, config.cardinality, config.penalty_cardinality)
    Q_mw   = _max_weight_penalty_matrix(W, config.max_weight, config.penalty_max_weight)

    Q = Q_ret + Q_risk + Q_bud + Q_card + Q_mw

    # Enforce exact symmetry
    Q = 0.5 * (Q + Q.T)

    return Q


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_qubo_matrix(Q: np.ndarray) -> dict[str, object]:
    """
    Run a suite of sanity checks on a constructed QUBO matrix.

    Parameters
    ----------
    Q : ndarray of shape (N, N)

    Returns
    -------
    dict with keys:
        is_symmetric   : bool
        is_finite      : bool
        shape          : tuple
        min_value      : float
        max_value      : float
        diagonal_min   : float
        diagonal_max   : float
        frobenius_norm : float
        passed         : bool  — True if all checks pass
    """
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError(f"Q must be a square 2D matrix, got shape {Q.shape}")

    is_symmetric = bool(np.allclose(Q, Q.T, atol=1e-8))
    is_finite    = bool(np.isfinite(Q).all())
    diag         = np.diag(Q)

    return {
        "is_symmetric":   is_symmetric,
        "is_finite":      is_finite,
        "shape":          Q.shape,
        "min_value":      float(Q.min()),
        "max_value":      float(Q.max()),
        "diagonal_min":   float(diag.min()),
        "diagonal_max":   float(diag.max()),
        "frobenius_norm": float(np.linalg.norm(Q, "fro")),
        "passed":         is_symmetric and is_finite,
    }


# ---------------------------------------------------------------------------
# Energy evaluation
# ---------------------------------------------------------------------------

def qubo_energy(Q: np.ndarray, x: np.ndarray) -> float:
    """
    Evaluate the QUBO objective energy for a given binary assignment.

        E = xᵀ Q x

    Parameters
    ----------
    Q : ndarray of shape (N, N) — QUBO matrix
    x : ndarray of shape (N,)   — binary variable vector ∈ {0, 1}^N

    Returns
    -------
    float — scalar energy value
    """
    if Q.shape[0] != x.shape[0]:
        raise ValueError(
            f"Q shape {Q.shape} incompatible with x shape {x.shape}"
        )
    if not np.all(np.isin(x, [0, 1])):
        raise ValueError("x must be a binary vector with values in {0, 1}")
    return float(x @ Q @ x)


def sample_energy(
    Q: np.ndarray,
    n_assets: int,
    n_bits: int,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """
    Sample random binary assignments and evaluate their QUBO energies.

    Useful for sanity-checking the energy landscape before running QAOA.

    Parameters
    ----------
    Q         : ndarray (N, N) — QUBO matrix
    n_assets  : int
    n_bits    : int
    n_samples : int — number of random samples
    seed      : int — random seed for reproducibility

    Returns
    -------
    dict with keys:
        min_energy       : float
        max_energy       : float
        mean_energy      : float
        best_x           : ndarray — binary vector with lowest energy
        best_weights     : ndarray — decoded continuous weights for best_x
    """
    rng = np.random.default_rng(seed)
    N = n_assets * n_bits
    energies = np.zeros(n_samples)
    samples  = rng.integers(0, 2, size=(n_samples, N)).astype(float)

    for i in range(n_samples):
        energies[i] = qubo_energy(Q, samples[i])

    best_idx = int(np.argmin(energies))
    best_x   = samples[best_idx]

    return {
        "min_energy":   float(energies.min()),
        "max_energy":   float(energies.max()),
        "mean_energy":  float(energies.mean()),
        "best_x":       best_x,
        "best_weights": decode_binary_weights(best_x, n_assets, n_bits),
    }
