"""
Selection QAOA Solver (1 Qubit per Asset)
=========================================
Solves the K-out-of-n asset selection problem with two QAOA variants:

  1. ``variant="penalty_x"``:
     Starts in |+>^n (Hadamard on every qubit) and uses the standard RX mixer.
     Cardinality (sum(z) == K) is encouraged only by the QUBO penalty P.

  2. ``variant="xy"``:
     Starts in the Dicke state |D_K^n> (equal superposition of all C(n, K)
     states with exactly K ones) and uses an XY ring mixer (RXX + RYY).
     Because RXX + RYY preserves total Hamming weight, an ideal noiseless
     run is guaranteed to sample ONLY states with exactly K assets.

After optimizing (gamma, beta) with multi-start COBYLA under either mean
energy or CVaR_alpha energy, we keep the top-N most frequent feasible subsets,
compute exact continuous weights for each via ``allocate_subset()``, and
return the shortlist winner by Markowitz utility.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import StatePreparation
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

from src.optimization.classical_optimizer import allocate_subset, compute_portfolio_stats
from src.optimization.portfolio_model import PortfolioInput, PortfolioSolution
from src.quantum.ising import IsingModel, qubo_to_ising
from src.quantum.selection_qubo import build_selection_qubo, compute_selection_penalty


@dataclass
class SelectKQAOAConfig:
    """Configuration for SelectKQAOASolver."""

    cardinality: int = 3
    max_weight: float = 0.40
    risk_aversion: float | None = None
    penalty_mult: float = 2.0
    variant: str = "xy"           # "penalty_x" or "xy"
    objective: str = "cvar"       # "mean" or "cvar"
    alpha: float = 0.25           # tail fraction used when objective == "cvar"
    p_layers: int = 2
    shots: int = 512
    max_iter: int = 80
    n_starts: int = 3
    top_n: int = 5
    seed: int = 42
    risk_free_rate: float = 0.04


def bitstring_to_bits(bitstring: str) -> np.ndarray:
    """
    Convert a Qiskit bitstring (qubit 0 on the right) to a 0/1 array ordered 0..n-1.
    """
    return np.array([int(b) for b in reversed(bitstring)], dtype=int)


def dicke_statevector(n: int, K: int) -> np.ndarray:
    """
    Build the exact equal-superposition statevector |D_K^n> of all weight-K bitstrings.

    Why we need this:
    -----------------
    The XY mixer only swaps '1's between qubits, so starting in |D_K^n> keeps
    the quantum state strictly inside the feasible K-asset subspace.
    """
    if K < 0 or K > n:
        raise ValueError(f"K must be in [0, {n}], got {K}")

    n_states = 2 ** n
    sv = np.zeros(n_states, dtype=complex)
    amp = 1.0 / np.sqrt(math.comb(n, K))
    for idx in range(n_states):
        if idx.bit_count() == K:
            sv[idx] = amp
    return sv


def _apply_xy_pair(qc: QuantumCircuit, beta_k: Any, i: int, j: int) -> None:
    """Apply exp(-i * beta_k * (X_i X_j + Y_i Y_j)) via RXX + RYY."""
    # RXX(theta) = exp(-i * theta/2 * X_i X_j), and [X_i X_j, Y_i Y_j] = 0
    angle = 2.0 * beta_k
    qc.rxx(angle, i, j)
    qc.ryy(angle, i, j)


def apply_xy_ring_mixer(qc: QuantumCircuit, beta_k: Any, n_qubits: int) -> None:
    """
    Apply one layer of the XY ring mixer on pairs (0,1),(2,3).. then (1,2),(3,4).. and (n-1,0).

    Why even-then-odd pairing?
    --------------------------
    Grouping non-overlapping pairs keeps gate depth low and lets adjacent swaps
    move excitations around the full ring while strictly conserving Hamming weight.
    """
    for i in range(0, n_qubits - 1, 2):
        _apply_xy_pair(qc, beta_k, i, i + 1)
    for i in range(1, n_qubits - 1, 2):
        _apply_xy_pair(qc, beta_k, i, i + 1)
    if n_qubits > 2:
        _apply_xy_pair(qc, beta_k, n_qubits - 1, 0)


def apply_cost_layer(qc: QuantumCircuit, model: IsingModel, gamma_k: Any) -> None:
    """Apply exp(-i * gamma_k * H_C) using RZZ couplings and RZ local fields."""
    n = model.n_spins
    for i in range(n):
        for j in range(i + 1, n):
            j_val = float(model.J[i, j])
            if abs(j_val) > 1e-10:
                qc.rzz(2.0 * gamma_k * j_val, i, j)
    for i in range(n):
        h_val = float(model.h[i])
        if abs(h_val) > 1e-10:
            qc.rz(2.0 * gamma_k * h_val, i)


def build_selection_qaoa_circuit(
    model: IsingModel,
    K: int,
    gamma: ParameterVector,
    beta: ParameterVector,
    variant: str = "xy",
    use_set_statevector: bool = False,
    measure: bool = True,
) -> QuantumCircuit:
    """
    Build a parameterized 1-qubit-per-asset QAOA circuit for ``penalty_x`` or ``xy``.
    """
    if variant not in ("penalty_x", "xy"):
        raise ValueError(f"variant must be 'penalty_x' or 'xy', got {variant!r}")

    n = model.n_spins
    p = len(gamma)
    qc = QuantumCircuit(n, n) if measure else QuantumCircuit(n)

    # Step 1: Initial state
    if variant == "penalty_x":
        qc.h(range(n))
    else:
        sv = dicke_statevector(n, K)
        # For n <= 8 (or noisy hardware models), decompose StatePreparation into gates.
        # For larger n on ideal Aer runs, set_statevector avoids ~1000-CNOT decomposition.
        if use_set_statevector and n > 8:
            qc.set_statevector(sv)
        else:
            qc.append(StatePreparation(sv), range(n))

    # Step 2: p alternating cost and mixer layers
    for layer in range(p):
        apply_cost_layer(qc, model, gamma[layer])
        if variant == "penalty_x":
            for i in range(n):
                qc.rx(2.0 * beta[layer], i)
        else:
            apply_xy_ring_mixer(qc, beta[layer], n)

    if measure:
        qc.measure(range(n), range(n))

    return qc


def _batch_ising_energies(bitstrings: list[str], model: IsingModel) -> np.ndarray:
    """
    Compute Ising energies for a batch of Qiskit bitstrings in one vectorized call.
    """
    if not bitstrings:
        return np.array([], dtype=float)
    # Qiskit orders bitstrings with qubit 0 on the right, so reverse each string
    bits = np.array(
        [[int(ch) for ch in reversed(bs)] for bs in bitstrings],
        dtype=float,
    )
    spins = 1.0 - 2.0 * bits
    coupling = 0.5 * np.sum((spins @ model.J) * spins, axis=1)
    field = spins @ model.h
    return coupling + field + model.offset


def cvar_energy(
    counts: dict[str, int],
    model: IsingModel,
    alpha: float = 0.25,
) -> float:
    """
    Compute Conditional Value-at-Risk (CVaR) of sampled Ising energies.

    Why CVaR instead of plain mean?
    -------------------------------
    Plain expectation averages bad infeasible shots together with good ones.
    CVaR averages only the lowest ``alpha`` fraction of sampled energies,
    focusing COBYLA on boosting the probability of the best few states.
    """
    if alpha <= 0.0 or alpha > 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")

    items = [(bs, int(cnt)) for bs, cnt in counts.items() if cnt > 0]
    total_shots = sum(cnt for _, cnt in items)
    if total_shots <= 0:
        raise ValueError("counts must contain at least one shot")

    bitstrings = [bs for bs, _ in items]
    cnt_arr = np.array([cnt for _, cnt in items], dtype=float)
    energies = _batch_ising_energies(bitstrings, model)

    order = np.argsort(energies)
    target = alpha * total_shots
    remaining = target
    weighted_sum = 0.0
    for idx in order:
        take = min(float(cnt_arr[idx]), remaining)
        weighted_sum += take * float(energies[idx])
        remaining -= take
        if remaining <= 1e-12:
            break

    return weighted_sum / target


class SelectKQAOASolver:
    """
    Hybrid 1-qubit-per-asset QAOA selector + exact CVXPY subset allocator.
    """

    def __init__(
        self,
        config: SelectKQAOAConfig | None = None,
        *,
        simulator: AerSimulator | None = None,
        transpile_opt_level: int = 1,
        is_ideal_simulator: bool = True,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = SelectKQAOAConfig(**kwargs)
        elif kwargs:
            for k, v in kwargs.items():
                if hasattr(config, k):
                    setattr(config, k, v)
                else:
                    raise TypeError(f"Unknown config parameter: {k}")

        if config.variant not in ("penalty_x", "xy"):
            raise ValueError(f"variant must be 'penalty_x' or 'xy', got {config.variant!r}")
        if config.objective not in ("mean", "cvar"):
            raise ValueError(f"objective must be 'mean' or 'cvar', got {config.objective!r}")
        if not (0.0 < config.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {config.alpha}")

        self.config = config
        self._sim = simulator or AerSimulator(seed_simulator=config.seed)
        self._rng = np.random.default_rng(config.seed)
        self._transpile_opt_level = transpile_opt_level
        self._is_ideal_simulator = is_ideal_simulator

        self.optimal_params: np.ndarray | None = None
        self.final_counts: dict[str, int] = {}

    def _evaluate_counts(self, counts: dict[str, int], model: IsingModel) -> float:
        """Compute either mean energy or CVaR energy from shot counts."""
        if self.config.objective == "mean":
            items = [(bs, int(cnt)) for bs, cnt in counts.items() if cnt > 0]
            total = sum(cnt for _, cnt in items)
            energies = _batch_ising_energies([bs for bs, _ in items], model)
            cnt_arr = np.array([cnt for _, cnt in items], dtype=float)
            return float(np.dot(cnt_arr, energies) / total)
        return cvar_energy(counts, model, alpha=self.config.alpha)

    def _bind_params(
        self,
        qc: QuantumCircuit,
        gamma_vec: ParameterVector,
        beta_vec: ParameterVector,
        params: np.ndarray,
    ) -> QuantumCircuit:
        p = self.config.p_layers
        return qc.assign_parameters({
            **{gamma_vec[k]: float(params[k]) for k in range(p)},
            **{beta_vec[k]: float(params[p + k]) for k in range(p)},
        })

    def _optimise_multistart(
        self,
        model: IsingModel,
        K: int,
    ) -> tuple[np.ndarray, float, int, QuantumCircuit, ParameterVector, ParameterVector]:
        """Run multi-start COBYLA and return best parameters plus transpiled circuit."""
        cfg = self.config
        gamma_vec = ParameterVector("g", cfg.p_layers)
        beta_vec = ParameterVector("b", cfg.p_layers)

        use_set_sv = self._is_ideal_simulator and model.n_spins > 8
        qc_template = build_selection_qaoa_circuit(
            model,
            K=K,
            gamma=gamma_vec,
            beta=beta_vec,
            variant=cfg.variant,
            use_set_statevector=use_set_sv,
            measure=True,
        )
        qc_transpiled = transpile(
            qc_template,
            self._sim,
            optimization_level=self._transpile_opt_level,
            seed_transpiler=cfg.seed,
        )

        def objective(params: np.ndarray) -> float:
            bound = self._bind_params(qc_transpiled, gamma_vec, beta_vec, params)
            counts = self._sim.run(bound, shots=cfg.shots).result().get_counts()
            return self._evaluate_counts(counts, model)

        best_params = None
        best_energy = float("inf")
        best_start = 0

        for start_idx in range(cfg.n_starts):
            x0 = self._rng.uniform(0.0, np.pi / 2.0, size=2 * cfg.p_layers)
            res = minimize(
                objective,
                x0,
                method="COBYLA",
                options={"maxiter": cfg.max_iter, "rhobeg": 0.4},
            )
            if res.fun < best_energy:
                best_energy = float(res.fun)
                best_params = np.asarray(res.x, dtype=float).copy()
                best_start = start_idx

        return best_params, best_energy, best_start, qc_transpiled, gamma_vec, beta_vec

    def _build_shortlist(
        self,
        problem: PortfolioInput,
        model: IsingModel,
        counts: dict[str, int],
        K: int,
    ) -> tuple[list[dict[str, Any]], float, float]:
        """
        Keep the top-N most frequent FEASIBLE subsets (sum(z) == K) and allocate
        exact weights for each via ``allocate_subset()``.
        """
        cfg = self.config
        items = [(bs, int(cnt)) for bs, cnt in counts.items() if cnt > 0]
        total_shots = sum(cnt for _, cnt in items)
        energies = _batch_ising_energies([bs for bs, _ in items], model)
        feasible_items: list[tuple[int, float, tuple[int, ...], str]] = []
        feasible_shots = 0
        mean_energy = 0.0

        for (bs, cnt), e in zip(items, energies):
            bits = bitstring_to_bits(bs)
            mean_energy += (cnt / total_shots) * float(e)

            if int(bits.sum()) == K:
                feasible_shots += cnt
                indices = tuple(int(i) for i in np.where(bits == 1)[0])
                feasible_items.append((cnt, float(e), indices, bs))

        feasible_fraction = feasible_shots / total_shots if total_shots > 0 else 0.0

        # Most frequent feasible subsets first; break ties by lower Ising energy
        feasible_items.sort(key=lambda item: (-item[0], item[1], item[2]))

        shortlist: list[dict[str, Any]] = []
        for cnt, e, indices, bs in feasible_items[: cfg.top_n]:
            weights = allocate_subset(problem, indices, max_weight=cfg.max_weight)
            stats = compute_portfolio_stats(
                problem, weights, risk_free_rate=cfg.risk_free_rate
            )
            shortlist.append({
                "indices": indices,
                "assets": [problem.assets[i] for i in indices],
                "bitstring": bs,
                "count": cnt,
                "probability": cnt / total_shots,
                "ising_energy": e,
                "weights": weights,
                "utility": stats["utility"],
                "expected_return": stats["expected_return"],
                "volatility": stats["volatility"],
                "sharpe_ratio": stats["sharpe_ratio"],
            })

        return shortlist, feasible_fraction, mean_energy

    def solve(self, problem: PortfolioInput) -> PortfolioSolution:
        """
        Run SelectKQAOA on ``problem`` and return the shortlist winner + metadata.
        """
        t0 = time.perf_counter()
        problem.validate()
        cfg = self.config
        K = min(cfg.cardinality, problem.n_assets)
        lam = float(problem.risk_aversion if cfg.risk_aversion is None else cfg.risk_aversion)

        # Solve using effective risk aversion without mutating caller's PortfolioInput
        effective_problem = PortfolioInput(
            assets=problem.assets,
            expected_returns=problem.expected_returns,
            covariance_matrix=problem.covariance_matrix,
            risk_aversion=lam,
        )

        Q = build_selection_qubo(
            effective_problem,
            K=K,
            risk_aversion=lam,
            penalty_mult=cfg.penalty_mult,
        )
        penalty = compute_selection_penalty(
            effective_problem,
            K=K,
            risk_aversion=lam,
            penalty_mult=cfg.penalty_mult,
        )
        model = qubo_to_ising(Q)

        best_params, best_obj_energy, best_start, qc_t, g_vec, b_vec = (
            self._optimise_multistart(model, K)
        )
        self.optimal_params = best_params

        bound = self._bind_params(qc_t, g_vec, b_vec, best_params)
        final_counts = self._sim.run(bound, shots=cfg.shots).result().get_counts()
        self.final_counts = final_counts

        shortlist, feasible_fraction, mean_sampled_energy = self._build_shortlist(
            effective_problem, model, final_counts, K
        )

        if shortlist:
            winner = max(shortlist, key=lambda item: item["utility"])
            best_weights = winner["weights"]
            raw_feasible = True
        else:
            # No feasible K-subset was sampled; fall back cleanly and flag raw_feasible=False
            raw_feasible = False
            best_bs = max(final_counts, key=final_counts.get)
            bits = bitstring_to_bits(best_bs)
            top_k = tuple(sorted(int(i) for i in np.argsort(bits)[::-1][:K]))
            best_weights = allocate_subset(
                effective_problem, top_k, max_weight=cfg.max_weight
            )
            winner = None

        stats = compute_portfolio_stats(
            effective_problem, best_weights, risk_free_rate=cfg.risk_free_rate
        )
        elapsed = time.perf_counter() - t0

        return PortfolioSolution(
            assets=problem.assets,
            weights=best_weights,
            expected_return=stats["expected_return"],
            volatility=stats["volatility"],
            sharpe_ratio=stats["sharpe_ratio"],
            solver=f"SelectKQAOA_{cfg.variant}",
            metadata={
                "variant": cfg.variant,
                "objective": cfg.objective,
                "alpha": cfg.alpha,
                "p_layers": cfg.p_layers,
                "shots": cfg.shots,
                "n_starts": cfg.n_starts,
                "best_start": best_start,
                "seed": cfg.seed,
                "cardinality_K": K,
                "max_weight": cfg.max_weight,
                "penalty": penalty,
                "best_objective_energy": best_obj_energy,
                "mean_sampled_energy": mean_sampled_energy,
                "feasible_fraction": feasible_fraction,
                "raw_feasible": raw_feasible,
                "winner_utility": stats["utility"],
                "winner_assets": winner["assets"] if winner else [],
                "shortlist": shortlist,
                "final_counts": dict(final_counts),
                "optimal_params": best_params.tolist(),
                "n_qubits": problem.n_assets,
                "elapsed_sec": elapsed,
            },
        )
