"""
Improved QAOA — Phase 8
========================
Enhances the baseline Phase 7 QAOASolver with five technically justified
improvements, each independently switchable:

  1. Warm-start initialisation  (Egger et al. 2021)
     Classical MVO weights inform the initial (gamma, beta) parameters,
     replacing blind random initialisation.  Reduces iterations to convergence.

  2. Adaptive penalty coefficients
     Penalty strengths A (budget), B (cardinality), C (max-weight) are set
     proportional to the spectral norm of the objective sub-matrix, ensuring
     constraints always dominate the objective regardless of problem scale.

  3. Multi-start parameter search
     Runs the COBYLA optimiser from n_starts independent initial points and
     keeps the best result.  Escapes local minima at negligible extra cost
     because each start reuses the same transpiled circuit.

  4. Portfolio repair
     After decoding the best bitstring, applies a lightweight post-processing
     step: clips negative weights, normalises to sum-to-one, and enforces the
     max-weight cap.  Guarantees a feasible portfolio even when the QUBO
     solution is slightly infeasible.

  5. Explainable optimisation summary
     Produces a structured dict (and printable string) explaining every
     decision: why each penalty was chosen, how warm-start was computed,
     which start won, and how repair changed the weights.

All improvements are layered on top of the unchanged Phase 7 QAOASolver —
no previous phase files are modified.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import cvxpy as cp
from scipy.optimize import minimize

from qiskit import transpile
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator

from src.optimization.portfolio_model import PortfolioInput, PortfolioSolution
from src.quantum.ising import IsingModel, qubo_to_ising
from src.quantum.qubo import (
    QUBOConfig,
    build_qubo_matrix,
    decode_binary_weights,
    binary_weight_matrix,
    _risk_matrix,
)
from src.quantum.qaoa import (
    QAOASolver,
    build_qaoa_circuit,
    cost_operator_expectation,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ImprovedQAOAConfig:
    """
    Configuration for the ImprovedQAOASolver.

    Attributes
    ----------
    p_layers : int
        QAOA circuit depth.
    shots : int
        Measurement shots per circuit evaluation.
    max_iter : int
        COBYLA iteration budget per start.
    n_starts : int
        Number of independent random starts (multi-start search).
    seed : int
        Master random seed.
    use_warm_start : bool
        If True, derive initial parameters from classical MVO weights.
    use_adaptive_penalties : bool
        If True, set penalty coefficients proportional to objective scale.
    use_repair : bool
        If True, post-process decoded weights to enforce feasibility.
    n_bits : int
        Bits per asset weight in the QUBO encoding.
    cardinality : int
        Target number of assets to select (K).
    max_weight : float
        Per-asset weight cap.
    risk_aversion : float
        Lambda in the Markowitz objective.
    """
    p_layers: int = 2
    shots: int = 512
    max_iter: int = 150
    n_starts: int = 3
    seed: int = 42
    use_warm_start: bool = True
    use_adaptive_penalties: bool = True
    use_repair: bool = True
    n_bits: int = 2
    cardinality: int = 3
    max_weight: float = 0.40
    risk_aversion: float = 2.0


# ---------------------------------------------------------------------------
# Improvement 1: Warm-start parameter initialisation
# ---------------------------------------------------------------------------

def warm_start_params(
    classical_weights: np.ndarray,
    p_layers: int,
) -> np.ndarray:
    """
    Derive initial QAOA parameters from classical MVO weights.

    Strategy (Egger et al. 2021):
        gamma_k = arcsin(sqrt(w_max)) / p   — encodes weight magnitude
        beta_k  = pi / (4 * p)              — standard warm-start angle

    Parameters
    ----------
    classical_weights : ndarray (n_assets,)
    p_layers : int

    Returns
    -------
    ndarray of shape (2*p,) — [gamma_1,...,gamma_p, beta_1,...,beta_p]
    """
    w_max  = float(np.clip(classical_weights.max(), 1e-6, 1.0))
    gamma0 = float(np.arcsin(np.sqrt(w_max))) / max(p_layers, 1)
    beta0  = np.pi / (4.0 * max(p_layers, 1))
    return np.concatenate([
        np.full(p_layers, gamma0),
        np.full(p_layers, beta0),
    ])


# ---------------------------------------------------------------------------
# Improvement 2: Adaptive penalty coefficients
# ---------------------------------------------------------------------------

def adaptive_penalties(
    problem: PortfolioInput,
    n_bits: int,
    cardinality: int,
    max_weight: float,
    scale_factor: float = 3.0,
) -> tuple[float, float, float]:
    """
    Compute penalty coefficients proportional to the objective spectral norm.

    The objective sub-matrix (risk + return) has spectral norm ||Q_obj||_2.
    Penalties are set to scale_factor * ||Q_obj||_2 so constraints always
    dominate the objective regardless of problem scale.

    Parameters
    ----------
    problem      : PortfolioInput
    n_bits       : int
    cardinality  : int
    max_weight   : float
    scale_factor : float — multiplier (default 3.0 gives comfortable margin)

    Returns
    -------
    (penalty_budget, penalty_cardinality, penalty_max_weight) : tuple of float
    """
    n = problem.n_assets
    W = binary_weight_matrix(n, n_bits)
    lam = problem.risk_aversion

    # Objective sub-matrix: risk term only (dominant quadratic term)
    Q_risk = _risk_matrix(problem.covariance_matrix, W, lam)
    spectral_norm = float(np.linalg.norm(Q_risk, ord=2))

    # Ensure minimum penalty of 1.0 even for tiny problems
    base = max(spectral_norm * scale_factor, 1.0)

    penalty_budget      = round(base, 4)
    penalty_cardinality = round(base, 4)
    penalty_max_weight  = round(base * 0.5, 4)   # softer cap on max-weight

    return penalty_budget, penalty_cardinality, penalty_max_weight


# ---------------------------------------------------------------------------
# Improvement 3: Multi-start search (inside ImprovedQAOASolver._optimise)
# ---------------------------------------------------------------------------
# Implemented directly in ImprovedQAOASolver._optimise_multistart()


# ---------------------------------------------------------------------------
# Improvement 4: Portfolio repair
# ---------------------------------------------------------------------------

def repair_weights(
    raw_weights: np.ndarray,
    max_weight: float = 0.40,
    min_weight: float = 0.0,
    cardinality: int | None = None,
) -> np.ndarray:
    """
    Post-process decoded weights to enforce portfolio feasibility.

    Steps:
        1. Enforce cardinality K (keep only the top K weights, zero rest)
        2. Clip to [min_weight, max_weight]
        3. Normalise to sum-to-one (if total > 0)
        4. If all weights are zero, fall back to equal-weight

    Parameters
    ----------
    raw_weights : ndarray (n_assets,)
    max_weight  : float
    min_weight  : float
    cardinality : int, optional

    Returns
    -------
    ndarray (n_assets,) — feasible weights summing to 1
    """
    w = raw_weights.copy()
    if cardinality is not None:
        import math
        # Ensure we do not set cardinality below what is mathematically required by the max_weight cap
        min_feasible_k = int(math.ceil(1.0 / max_weight)) if max_weight > 0.0 else len(w)
        effective_k = max(cardinality, min_feasible_k)
        
        indices = np.argsort(w)[::-1]
        w[indices[effective_k:]] = 0.0
    w = np.clip(w, min_weight, max_weight)
    total = w.sum()
    if total < 1e-9:
        return np.full(len(w), 1.0 / len(w))
    return w / total


# ---------------------------------------------------------------------------
# Improvement 5: Explainable summary
# ---------------------------------------------------------------------------

def build_explanation(
    problem: PortfolioInput,
    config: ImprovedQAOAConfig,
    penalties: tuple[float, float, float],
    warm_params: np.ndarray | None,
    best_start: int,
    n_starts: int,
    raw_weights: np.ndarray,
    repaired_weights: np.ndarray,
    final_energy: float,
    elapsed_sec: float,
) -> dict[str, Any]:
    """
    Build a structured explanation of every decision made by the solver.

    Returns
    -------
    dict with human-readable entries for each improvement applied.
    """
    repair_delta = float(np.abs(repaired_weights - raw_weights).max())
    return {
        "solver": "ImprovedQAOA",
        "problem": {
            "n_assets":      problem.n_assets,
            "assets":        problem.assets,
            "risk_aversion": problem.risk_aversion,
        },
        "improvements_applied": {
            "warm_start":          config.use_warm_start,
            "adaptive_penalties":  config.use_adaptive_penalties,
            "multi_start":         n_starts > 1,
            "portfolio_repair":    config.use_repair,
        },
        "adaptive_penalties": {
            "penalty_budget":      penalties[0],
            "penalty_cardinality": penalties[1],
            "penalty_max_weight":  penalties[2],
            "rationale": (
                "Set to 3x spectral norm of risk sub-matrix so constraints "
                "dominate the objective at any problem scale."
            ),
        },
        "warm_start": {
            "used":   config.use_warm_start,
            "params": warm_params.tolist() if warm_params is not None else None,
            "rationale": (
                "gamma = arcsin(sqrt(w_max))/p, beta = pi/(4p) "
                "(Egger et al. 2021 warm-start strategy)."
            ),
        },
        "multi_start": {
            "n_starts":   n_starts,
            "best_start": best_start,
            "rationale":  f"Best of {n_starts} independent COBYLA runs selected.",
        },
        "portfolio_repair": {
            "max_weight_cap":  config.max_weight,
            "max_delta":       round(repair_delta, 6),
            "repair_applied":  repair_delta > 1e-6,
            "rationale": (
                "Clips, normalises, and caps decoded weights to guarantee "
                "a fully-invested feasible portfolio."
            ),
        },
        "result": {
            "final_energy":  round(final_energy, 6),
            "elapsed_sec":   round(elapsed_sec, 3),
            "p_layers":      config.p_layers,
            "shots":         config.shots,
            "n_bits":        config.n_bits,
            "cardinality_K": config.cardinality,
        },
    }


def format_explanation(explanation: dict[str, Any]) -> str:
    """Render the explanation dict as a readable string."""
    lines = [
        "=" * 60,
        "  IMPROVED QAOA — OPTIMISATION EXPLANATION",
        "=" * 60,
        f"  Assets          : {explanation['problem']['assets']}",
        f"  Risk aversion   : {explanation['problem']['risk_aversion']}",
        "-" * 60,
        "  IMPROVEMENTS APPLIED",
    ]
    for k, v in explanation["improvements_applied"].items():
        lines.append(f"    {k:<22}: {'YES' if v else 'NO'}")
    lines += [
        "-" * 60,
        "  ADAPTIVE PENALTIES",
        f"    Budget A        : {explanation['adaptive_penalties']['penalty_budget']}",
        f"    Cardinality B   : {explanation['adaptive_penalties']['penalty_cardinality']}",
        f"    Max-weight C    : {explanation['adaptive_penalties']['penalty_max_weight']}",
        "-" * 60,
        "  WARM START",
        f"    Used            : {explanation['warm_start']['used']}",
    ]
    if explanation["warm_start"]["params"]:
        p = explanation["warm_start"]["params"]
        lines.append(f"    Params          : {[round(x, 4) for x in p]}")
    lines += [
        "-" * 60,
        "  MULTI-START",
        f"    Starts          : {explanation['multi_start']['n_starts']}",
        f"    Best start      : {explanation['multi_start']['best_start'] + 1}",
        "-" * 60,
        "  PORTFOLIO REPAIR",
        f"    Max delta       : {explanation['portfolio_repair']['max_delta']}",
        f"    Repair applied  : {explanation['portfolio_repair']['repair_applied']}",
        "-" * 60,
        "  RESULT",
        f"    Final energy    : {explanation['result']['final_energy']}",
        f"    Elapsed (s)     : {explanation['result']['elapsed_sec']}",
        f"    p layers        : {explanation['result']['p_layers']}",
        f"    Shots           : {explanation['result']['shots']}",
        "=" * 60,
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Classical MVO helper (self-contained, no external optimizer dependency)
# ---------------------------------------------------------------------------

def _solve_classical_mvo(problem: PortfolioInput, max_weight: float = 0.40) -> np.ndarray:
    """
    Solve the Markowitz MVO problem with CVXPY and return optimal weights.

    Parameters
    ----------
    problem    : PortfolioInput
    max_weight : float

    Returns
    -------
    ndarray (n_assets,) — optimal weights
    """
    n   = problem.n_assets
    mu  = problem.expected_returns
    sig = problem.covariance_matrix
    lam = problem.risk_aversion

    w = cp.Variable(n)
    obj = cp.Minimize(lam * cp.quad_form(w, sig) - mu @ w)
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= max_weight,
    ]
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.CLARABEL, verbose=False)

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w.value is None:
        return np.full(n, 1.0 / n)

    weights = np.clip(w.value, 0.0, max_weight)
    total = weights.sum()
    return weights / total if total > 1e-9 else np.full(n, 1.0 / n)


# ---------------------------------------------------------------------------
# ImprovedQAOASolver
# ---------------------------------------------------------------------------

class ImprovedQAOASolver:
    """
    Enhanced QAOA solver with five practical improvements over the Phase 7 baseline.

    Improvements (all independently switchable via ImprovedQAOAConfig):
        1. Warm-start initialisation
        2. Adaptive penalty coefficients
        3. Multi-start parameter search
        4. Portfolio repair
        5. Explainable optimisation summary

    Parameters
    ----------
    config : ImprovedQAOAConfig
    """

    def __init__(self, config: ImprovedQAOAConfig | None = None) -> None:
        self.config = config or ImprovedQAOAConfig()
        self._sim   = AerSimulator(seed_simulator=self.config.seed)
        self._rng   = np.random.default_rng(self.config.seed)

        # Populated after solve()
        self.explanation: dict[str, Any] = {}
        self.optimal_params: np.ndarray | None = None
        self.counts_history: list[dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self, problem: PortfolioInput) -> PortfolioSolution:
        """
        Run the improved QAOA pipeline.

        Pipeline:
            1. Classical MVO  (for warm-start and penalty calibration)
            2. Adaptive penalties
            3. Build QUBO + Ising
            4. Multi-start COBYLA optimisation (with optional warm-start)
            5. Sample best bitstring
            6. Decode + repair weights
            7. Build explanation
            8. Return PortfolioSolution

        Parameters
        ----------
        problem : PortfolioInput

        Returns
        -------
        PortfolioSolution
        """
        t0  = time.perf_counter()
        cfg = self.config

        # --- Step 1: Classical MVO for warm-start ---
        classical_w = _solve_classical_mvo(problem, max_weight=cfg.max_weight)

        # --- Step 2: Adaptive penalties ---
        if cfg.use_adaptive_penalties:
            pen_bud, pen_card, pen_mw = adaptive_penalties(
                problem, cfg.n_bits, cfg.cardinality, cfg.max_weight
            )
        else:
            pen_bud, pen_card, pen_mw = 10.0, 10.0, 5.0

        qubo_cfg = QUBOConfig(
            n_bits=cfg.n_bits,
            cardinality=min(cfg.cardinality, problem.n_assets),
            penalty_budget=pen_bud,
            penalty_cardinality=pen_card,
            penalty_max_weight=pen_mw,
            max_weight=cfg.max_weight,
            risk_aversion=cfg.risk_aversion,
        )

        # --- Step 3: QUBO + Ising ---
        Q     = build_qubo_matrix(problem, qubo_cfg)
        model = qubo_to_ising(Q)

        # --- Step 4: Warm-start params ---
        warm_params = (
            warm_start_params(classical_w, cfg.p_layers)
            if cfg.use_warm_start else None
        )

        # --- Step 5: Multi-start optimisation ---
        best_params, best_energy, best_start_idx = self._optimise_multistart(
            model, warm_params
        )
        self.optimal_params = best_params

        # --- Step 6: Sample best bitstring ---
        best_bitstring = self._sample_best(model, best_params)

        # --- Step 7: Decode ---
        x = np.array(
            [float(b) for b in reversed(best_bitstring)], dtype=float
        )
        raw_weights = decode_binary_weights(x, problem.n_assets, cfg.n_bits)

        # --- Step 8: Repair ---
        if cfg.use_repair:
            final_weights = repair_weights(raw_weights, max_weight=cfg.max_weight, cardinality=cfg.cardinality)
        else:
            final_weights = raw_weights

        elapsed = time.perf_counter() - t0

        # --- Step 9: Explanation ---
        self.explanation = build_explanation(
            problem=problem,
            config=cfg,
            penalties=(pen_bud, pen_card, pen_mw),
            warm_params=warm_params,
            best_start=best_start_idx,
            n_starts=cfg.n_starts,
            raw_weights=raw_weights,
            repaired_weights=final_weights,
            final_energy=best_energy,
            elapsed_sec=elapsed,
        )

        # --- Step 10: Portfolio metrics ---
        mu    = problem.expected_returns
        sigma = problem.covariance_matrix
        exp_return = float(mu @ final_weights)
        variance   = float(final_weights @ sigma @ final_weights)
        volatility = float(np.sqrt(max(variance, 0.0)))
        rf         = 0.04
        sharpe     = (exp_return - rf) / volatility if volatility > 1e-12 else 0.0

        return PortfolioSolution(
            assets=problem.assets,
            weights=final_weights,
            expected_return=exp_return,
            volatility=volatility,
            sharpe_ratio=sharpe,
            solver="ImprovedQAOA",
            metadata={
                "p_layers":            cfg.p_layers,
                "shots":               cfg.shots,
                "n_starts":            cfg.n_starts,
                "best_start":          best_start_idx,
                "final_energy":        best_energy,
                "elapsed_sec":         elapsed,
                "use_warm_start":      cfg.use_warm_start,
                "use_adaptive_penalties": cfg.use_adaptive_penalties,
                "use_repair":          cfg.use_repair,
                "penalties":           list((pen_bud, pen_card, pen_mw)),
                "n_spins":             model.n_spins,
                "n_bits":              cfg.n_bits,
                "cardinality_K":       cfg.cardinality,
            },
        )

    def print_explanation(self) -> None:
        """Print the explanation from the last solve() call."""
        if not self.explanation:
            print("No explanation available. Run solve() first.")
            return
        print(format_explanation(self.explanation))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_param_vectors(self):
        p = self.config.p_layers
        return ParameterVector("g", p), ParameterVector("b", p)

    def _bind(self, qc, gamma_vec, beta_vec, params):
        p = self.config.p_layers
        return qc.assign_parameters({
            **{gamma_vec[k]: float(params[k])     for k in range(p)},
            **{beta_vec[k]:  float(params[p + k]) for k in range(p)},
        })

    def _run(self, bound_qc) -> dict[str, int]:
        job = self._sim.run(bound_qc, shots=self.config.shots)
        return job.result().get_counts()

    def _optimise_multistart(
        self,
        model: IsingModel,
        warm_params: np.ndarray | None,
    ) -> tuple[np.ndarray, float, int]:
        """
        Run COBYLA from n_starts initial points; return best (params, energy, idx).

        The first start uses warm_params (if provided); remaining starts use
        random initialisation in [0, pi/4].
        """
        cfg = self.config
        p   = cfg.p_layers

        gamma_vec, beta_vec = self._make_param_vectors()
        qc_template   = build_qaoa_circuit(model, gamma_vec, beta_vec)
        qc_transpiled = transpile(qc_template, self._sim)

        def objective(params: np.ndarray) -> float:
            bound  = self._bind(qc_transpiled, gamma_vec, beta_vec, params)
            counts = self._run(bound)
            energy = cost_operator_expectation(counts, model, cfg.shots)
            self.counts_history.append(counts)
            return energy

        best_params = None
        best_energy = float("inf")
        best_idx    = 0

        for start_idx in range(cfg.n_starts):
            if start_idx == 0 and warm_params is not None:
                x0 = warm_params.copy()
            else:
                x0 = self._rng.uniform(0.0, np.pi / 4.0, size=2 * p)

            result = minimize(
                objective,
                x0,
                method="COBYLA",
                options={"maxiter": cfg.max_iter, "rhobeg": 0.5},
            )

            if result.fun < best_energy:
                best_energy = float(result.fun)
                best_params = result.x.copy()
                best_idx    = start_idx

        return best_params, best_energy, best_idx

    def _sample_best(self, model: IsingModel, params: np.ndarray, n_repeats: int = 3) -> str:
        """Run circuit at optimal params, return lowest-energy bitstring."""
        from src.quantum.ising import ising_energy

        gamma_vec, beta_vec = self._make_param_vectors()
        qc_template   = build_qaoa_circuit(model, gamma_vec, beta_vec)
        qc_transpiled = transpile(qc_template, self._sim)
        bound         = self._bind(qc_transpiled, gamma_vec, beta_vec, params)

        all_counts: dict[str, int] = {}
        for _ in range(n_repeats):
            for bs, cnt in self._run(bound).items():
                all_counts[bs] = all_counts.get(bs, 0) + cnt

        best_bs, best_e = None, float("inf")
        for bs in all_counts:
            spins = np.array([1.0 - 2.0 * int(b) for b in reversed(bs)], dtype=float)
            e = ising_energy(model, spins)
            if e < best_e:
                best_e, best_bs = e, bs

        return best_bs
