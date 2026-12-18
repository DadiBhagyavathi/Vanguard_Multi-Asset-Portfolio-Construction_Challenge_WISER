"""
QAOA Solver — Phase 7
=====================
Implements the Quantum Approximate Optimization Algorithm (QAOA) for solving
the portfolio optimization problem encoded as an Ising Hamiltonian.

The QAOA ansatz for p layers:

    |psi(gamma, beta)> = U_B(beta_p) U_C(gamma_p) ... U_B(beta_1) U_C(gamma_1) |+>^N

where:
    U_C(gamma_k) = exp(-i * gamma_k * H_C)   — cost unitary
    U_B(beta_k)  = exp(-i * beta_k * sum_i X_i) — mixer unitary
    H_C          = sum_{i<j} J_ij Z_i Z_j + sum_i h_i Z_i

The variational parameters (gamma, beta) in R^{2p} are optimised classically
(COBYLA by default) to minimise <psi|H_C|psi>.

Pipeline
--------
PortfolioInput
    -> QUBO matrix          (Phase 5: build_qubo_matrix)
    -> IsingModel           (Phase 6: qubo_to_ising)
    -> QAOA circuit         (Phase 7: build_circuit)
    -> classical optimiser  (Phase 7: _optimise)
    -> best bitstring       (Phase 7: _sample_best)
    -> decoded weights      (Phase 7: _decode)
    -> PortfolioSolution

Qiskit version compatibility
-----------------------------
Requires Qiskit >= 2.0.  Uses:
    qiskit.QuantumCircuit
    qiskit.circuit.ParameterVector
    qiskit.transpile
    qiskit_aer.AerSimulator
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator

from src.optimization.portfolio_model import PortfolioInput, PortfolioSolution
from src.quantum.ising import IsingModel, qubo_to_ising
from src.quantum.qubo import QUBOConfig, build_qubo_matrix, decode_binary_weights


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class QAOAConfig:
    """
    All tunable parameters for the QAOA solver.

    Attributes
    ----------
    p_layers : int
        Number of QAOA layers (circuit depth).  Higher p -> better
        approximation ratio but more parameters to optimise.
    shots : int
        Number of measurement shots per circuit evaluation.
    max_iter : int
        Maximum iterations for the classical optimiser.
    optimizer : str
        SciPy minimiser method.  'COBYLA' works well for noisy landscapes.
    seed : int
        Random seed for reproducibility (simulator and parameter init).
    backend : str
        Qiskit backend name.  'aer_simulator' runs locally without hardware.
    qubo_config : QUBOConfig
        QUBO encoding parameters forwarded to build_qubo_matrix.
    """
    p_layers: int = 2
    shots: int = 1024
    max_iter: int = 200
    optimizer: str = "COBYLA"
    seed: int = 42
    backend: str = "aer_simulator"
    qubo_config: QUBOConfig = field(default_factory=QUBOConfig)


# ---------------------------------------------------------------------------
# Circuit construction
# ---------------------------------------------------------------------------

def build_qaoa_circuit(
    model: IsingModel,
    gamma: ParameterVector,
    beta: ParameterVector,
) -> QuantumCircuit:
    """
    Construct the parameterised QAOA circuit for a given Ising model.

    Circuit structure for p layers:

        1. Hadamard layer:  H^N  (initialise |+>^N)
        2. For k = 1 ... p:
            a. Cost unitary U_C(gamma_k):
               - For each coupling J_ij != 0:  RZZ(2 * gamma_k * J_ij, i, j)
               - For each local field h_i != 0: RZ(2 * gamma_k * h_i, i)
            b. Mixer unitary U_B(beta_k):
               - For each qubit i:  RX(2 * beta_k, i)
        3. Measurement on all qubits.

    The RZZ gate implements exp(-i * theta/2 * Z_i Z_j):
        RZZ(theta) = CNOT * RZ(theta) * CNOT

    The factor of 2 in the rotation angles comes from the Qiskit convention
    RZ(theta) = exp(-i * theta/2 * Z), so to implement exp(-i * gamma * J * Z_i Z_j)
    we pass theta = 2 * gamma * J.

    Parameters
    ----------
    model : IsingModel
        Ising Hamiltonian with J (coupling matrix) and h (local fields).
    gamma : ParameterVector of length p
        Cost unitary angles, one per layer.
    beta : ParameterVector of length p
        Mixer unitary angles, one per layer.

    Returns
    -------
    QuantumCircuit — parameterised, with measurements on all qubits.
    """
    N = model.n_spins
    p = len(gamma)

    qc = QuantumCircuit(N, N)

    # --- Initial state: uniform superposition |+>^N ---
    qc.h(range(N))

    # --- QAOA layers ---
    for k in range(p):
        # Cost unitary U_C(gamma_k)
        # ZZ couplings: RZZ(2 * gamma_k * J_ij) for each i < j with J_ij != 0
        for i in range(N):
            for j in range(i + 1, N):
                j_val = float(model.J[i, j])
                if abs(j_val) > 1e-10:
                    qc.rzz(2.0 * gamma[k] * j_val, i, j)

        # Local fields: RZ(2 * gamma_k * h_i) for each i with h_i != 0
        for i in range(N):
            h_val = float(model.h[i])
            if abs(h_val) > 1e-10:
                qc.rz(2.0 * gamma[k] * h_val, i)

        # Mixer unitary U_B(beta_k): RX(2 * beta_k) on all qubits
        for i in range(N):
            qc.rx(2.0 * beta[k], i)

    # --- Measurement ---
    qc.measure(range(N), range(N))

    return qc


def cost_operator_expectation(
    counts: dict[str, int],
    model: IsingModel,
    shots: int,
) -> float:
    """
    Estimate <H_C> from measurement counts.

    For each measured bitstring b, compute the Ising energy E(s) where
    s_i = 1 - 2*b_i (Qiskit bit ordering: rightmost bit = qubit 0).

    <H_C> = sum_b  P(b) * E(s(b))

    Parameters
    ----------
    counts : dict mapping bitstring -> count
    model  : IsingModel
    shots  : int — total number of shots

    Returns
    -------
    float — estimated expectation value
    """
    expectation = 0.0
    for bitstring, count in counts.items():
        # Qiskit returns bitstrings with qubit 0 as the rightmost character
        spins = np.array(
            [1.0 - 2.0 * int(b) for b in reversed(bitstring)],
            dtype=float,
        )
        from src.quantum.ising import ising_energy
        energy = ising_energy(model, spins)
        expectation += (count / shots) * energy
    return expectation


# ---------------------------------------------------------------------------
# QAOASolver
# ---------------------------------------------------------------------------

class QAOASolver:
    """
    QAOA-based portfolio optimiser.

    Converts PortfolioInput -> QUBO -> Ising -> QAOA circuit -> PortfolioSolution.

    Parameters
    ----------
    p_layers : int
        Number of QAOA layers.
    shots : int
        Measurement shots per circuit evaluation.
    max_iter : int
        Classical optimiser iteration budget.
    optimizer : str
        SciPy minimiser method ('COBYLA', 'SLSQP', 'Nelder-Mead').
    seed : int
        Random seed for reproducibility.
    backend : str
        Qiskit backend name.
    """

    def __init__(
        self,
        p_layers: int = 2,
        shots: int = 1024,
        max_iter: int = 200,
        optimizer: str = "COBYLA",
        seed: int = 42,
        backend: str = "aer_simulator",
    ) -> None:
        self.p_layers = p_layers
        self.shots    = shots
        self.max_iter = max_iter
        self.optimizer = optimizer
        self.seed     = seed
        self.backend  = backend

        self._sim = AerSimulator(seed_simulator=seed)
        self._rng = np.random.default_rng(seed)

        # Populated after solve()
        self.optimal_params: np.ndarray | None = None
        self.optimization_result: Any = None
        self.counts_history: list[dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(
        self,
        problem: PortfolioInput,
        qubo_config: QUBOConfig | None = None,
    ) -> PortfolioSolution:
        """
        Run the full QAOA pipeline on a portfolio problem.

        Pipeline:
            1. Build QUBO matrix from PortfolioInput
            2. Convert QUBO -> IsingModel
            3. Build parameterised QAOA circuit
            4. Optimise variational parameters (COBYLA)
            5. Sample the most probable bitstring at optimal params
            6. Decode bitstring -> portfolio weights
            7. Return PortfolioSolution

        Parameters
        ----------
        problem     : PortfolioInput
        qubo_config : QUBOConfig, optional.  Uses defaults if None.

        Returns
        -------
        PortfolioSolution
        """
        if qubo_config is None:
            qubo_config = QUBOConfig(
                cardinality=min(QUBOConfig().cardinality, problem.n_assets)
            )

        # Step 1: QUBO
        Q = build_qubo_matrix(problem, qubo_config)

        # Step 2: Ising
        model = qubo_to_ising(Q)

        # Step 3 & 4: Build circuit and optimise
        optimal_params, opt_result = self._optimise(model)
        self.optimal_params      = optimal_params
        self.optimization_result = opt_result

        # Step 5: Sample best bitstring at optimal parameters
        best_bitstring = self._sample_best(model, optimal_params)

        # Step 6: Decode to weights
        x = np.array([float(b) for b in reversed(best_bitstring)], dtype=float)
        weights = decode_binary_weights(x, problem.n_assets, qubo_config.n_bits)

        # Step 7: Compute portfolio metrics
        mu    = problem.expected_returns
        sigma = problem.covariance_matrix
        exp_return = float(mu @ weights)
        variance   = float(weights @ sigma @ weights)
        volatility = float(np.sqrt(max(variance, 0.0)))
        rf         = 0.04
        sharpe     = (exp_return - rf) / volatility if volatility > 1e-12 else 0.0

        return PortfolioSolution(
            assets=problem.assets,
            weights=weights,
            expected_return=exp_return,
            volatility=volatility,
            sharpe_ratio=sharpe,
            solver="QAOA",
            metadata={
                "p_layers":        self.p_layers,
                "shots":           self.shots,
                "optimizer":       self.optimizer,
                "n_func_evals":    opt_result.nfev,
                "final_energy":    float(opt_result.fun),
                "converged":       bool(opt_result.success),
                "optimal_params":  optimal_params.tolist(),
                "n_spins":         model.n_spins,
                "qubo_n_bits":     qubo_config.n_bits,
            },
        )

    def build_circuit(
        self,
        model: IsingModel,
        params: np.ndarray,
    ) -> QuantumCircuit:
        """
        Construct and bind a QAOA circuit for the given Ising model and parameters.

        Parameters
        ----------
        model  : IsingModel
        params : ndarray of shape (2*p,) — [gamma_1,...,gamma_p, beta_1,...,beta_p]

        Returns
        -------
        QuantumCircuit — fully bound (no free parameters), with measurements.
        """
        _validate_params(params, self.p_layers)
        gamma_vec, beta_vec = self._make_param_vectors()
        qc = build_qaoa_circuit(model, gamma_vec, beta_vec)
        return self._bind(qc, gamma_vec, beta_vec, params)

    def warm_start(self, classical_weights: np.ndarray) -> np.ndarray:
        """
        Generate heuristic initial QAOA starting angles from a classical solution.

        Note: This only sets starting COBYLA angles (gamma_k, beta_k) and is
        NOT the Egger et al. (2021) warm-start algorithm (which modifies the
        initial state preparation and mixer Hamiltonian).
            - gamma_k = arcsin(sqrt(w_max)) / p
            - beta_k  = pi / (4 * p)

        Parameters
        ----------
        classical_weights : ndarray of shape (n_assets,)
            Continuous weights from the classical MVO solver.

        Returns
        -------
        ndarray of shape (2*p,) — initial [gamma_1,...,gamma_p, beta_1,...,beta_p]
        """
        w_max  = float(np.clip(classical_weights.max(), 0.0, 1.0))
        gamma0 = np.arcsin(np.sqrt(w_max)) / max(self.p_layers, 1)
        beta0  = np.pi / (4.0 * max(self.p_layers, 1))
        gammas = np.full(self.p_layers, gamma0)
        betas  = np.full(self.p_layers, beta0)
        return np.concatenate([gammas, betas])

    def get_expectation_fn(self, model: IsingModel):
        """
        Return a callable f(params) -> float that evaluates <H_C> via simulation.

        Useful for plotting the energy landscape or custom optimisation loops.

        Parameters
        ----------
        model : IsingModel

        Returns
        -------
        Callable[[np.ndarray], float]
        """
        gamma_vec, beta_vec = self._make_param_vectors()
        qc_template = build_qaoa_circuit(model, gamma_vec, beta_vec)
        qc_transpiled = transpile(qc_template, self._sim)

        def expectation(params: np.ndarray) -> float:
            bound = self._bind_transpiled(qc_transpiled, gamma_vec, beta_vec, params)
            counts = self._run(bound)
            return cost_operator_expectation(counts, model, self.shots)

        return expectation

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_param_vectors(self):
        """Create fresh ParameterVector pair (gamma, beta) of length p."""
        return ParameterVector("g", self.p_layers), ParameterVector("b", self.p_layers)

    def _bind(
        self,
        qc: QuantumCircuit,
        gamma_vec: ParameterVector,
        beta_vec: ParameterVector,
        params: np.ndarray,
    ) -> QuantumCircuit:
        """Bind flat params array [gamma..., beta...] to the circuit."""
        p = self.p_layers
        param_dict = {
            **{gamma_vec[k]: float(params[k])     for k in range(p)},
            **{beta_vec[k]:  float(params[p + k]) for k in range(p)},
        }
        return qc.assign_parameters(param_dict)

    def _bind_transpiled(
        self,
        qc: QuantumCircuit,
        gamma_vec: ParameterVector,
        beta_vec: ParameterVector,
        params: np.ndarray,
    ) -> QuantumCircuit:
        """Bind params to an already-transpiled circuit."""
        p = self.p_layers
        param_dict = {
            **{gamma_vec[k]: float(params[k])     for k in range(p)},
            **{beta_vec[k]:  float(params[p + k]) for k in range(p)},
        }
        return qc.assign_parameters(param_dict)

    def _run(self, bound_qc: QuantumCircuit) -> dict[str, int]:
        """Execute a bound circuit and return measurement counts."""
        job = self._sim.run(bound_qc, shots=self.shots)
        return job.result().get_counts()

    def _optimise(
        self,
        model: IsingModel,
    ) -> tuple[np.ndarray, Any]:
        """
        Optimise QAOA variational parameters using a classical optimiser.

        Returns
        -------
        (optimal_params, scipy_result)
        """
        gamma_vec, beta_vec = self._make_param_vectors()
        qc_template   = build_qaoa_circuit(model, gamma_vec, beta_vec)
        qc_transpiled = transpile(qc_template, self._sim)

        def objective(params: np.ndarray) -> float:
            bound  = self._bind_transpiled(qc_transpiled, gamma_vec, beta_vec, params)
            counts = self._run(bound)
            energy = cost_operator_expectation(counts, model, self.shots)
            self.counts_history.append(counts)
            return energy

        # Initial parameters: small random values in [0, pi/4]
        x0 = self._rng.uniform(0.0, np.pi / 4.0, size=2 * self.p_layers)

        result = minimize(
            objective,
            x0,
            method=self.optimizer,
            options={"maxiter": self.max_iter, "rhobeg": 0.5},
        )
        return result.x, result

    def _sample_best(
        self,
        model: IsingModel,
        params: np.ndarray,
        n_repeats: int = 5,
    ) -> str:
        """
        Run the circuit at optimal params multiple times and return the
        bitstring with the lowest Ising energy across all shots.

        Parameters
        ----------
        model     : IsingModel
        params    : ndarray (2*p,) — optimal variational parameters
        n_repeats : int — number of independent shot batches

        Returns
        -------
        str — best bitstring (qubit 0 = rightmost character, Qiskit convention)
        """
        gamma_vec, beta_vec = self._make_param_vectors()
        qc_template   = build_qaoa_circuit(model, gamma_vec, beta_vec)
        qc_transpiled = transpile(qc_template, self._sim)
        bound         = self._bind_transpiled(qc_transpiled, gamma_vec, beta_vec, params)

        all_counts: dict[str, int] = {}
        for _ in range(n_repeats):
            counts = self._run(bound)
            for bs, cnt in counts.items():
                all_counts[bs] = all_counts.get(bs, 0) + cnt

        # Pick the bitstring with the lowest Ising energy
        best_bs     = None
        best_energy = float("inf")
        for bitstring in all_counts:
            spins = np.array(
                [1.0 - 2.0 * int(b) for b in reversed(bitstring)],
                dtype=float,
            )
            from src.quantum.ising import ising_energy
            e = ising_energy(model, spins)
            if e < best_energy:
                best_energy = e
                best_bs     = bitstring

        return best_bs


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_params(params: np.ndarray, p_layers: int) -> None:
    """Raise informative exceptions for invalid parameter vectors."""
    if not isinstance(params, np.ndarray):
        raise TypeError(f"params must be ndarray, got {type(params)}")
    if params.shape != (2 * p_layers,):
        raise ValueError(
            f"params shape {params.shape} != ({2 * p_layers},) for p={p_layers}"
        )
    if not np.isfinite(params).all():
        raise ValueError("params contains NaN or Inf values")
