"""
classical_optimizer.py
======================
Mean-Variance Portfolio Optimizer — Classical Benchmark (Phase 3).

Solves the Markowitz mean-variance problem using CVXPY:

    maximise   μᵀ w  −  λ · wᵀ Σ w  −  cᵀ |w − w_ref|
    subject to Σ w_i = 1          (fully invested)
               w_i  ≥ 0           (long-only)
               w_i  ≤ w_max       (concentration limit)
               μᵀ w ≥ r_target    (optional target return)

The objective and constraints are kept as clearly separated Python
objects so that Phase 4 can map each term directly to a QUBO penalty.

QUBO mapping notes (for Phase 4)
---------------------------------
  Objective term   μᵀ w          → linear QUBO diagonal
  Objective term   wᵀ Σ w        → quadratic QUBO off-diagonal
  Constraint Σw=1                → penalty A·(Σx_i − 1)²
  Constraint w_i ≤ w_max         → slack-variable penalty
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

from optimization.portfolio_metrics import (
    compare_portfolios,
    diversification_ratio,
    equal_weight_portfolio,
    portfolio_return,
    portfolio_turnover,
    portfolio_variance,
    portfolio_volatility,
    sharpe_ratio,
    transaction_cost_penalty,
    validate_constraints,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "classical"
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "datasets" / "processed"

RISK_FREE_RATE: float = 0.04
DEFAULT_RISK_AVERSION: float = 2.0
DEFAULT_MAX_WEIGHT: float = 0.20
DEFAULT_MIN_WEIGHT: float = 0.0


# ---------------------------------------------------------------------------
# Problem definition (QUBO-ready data contract)
# ---------------------------------------------------------------------------

@dataclass
class OptimizationConfig:
    """
    All parameters that define a mean-variance optimization problem.

    Keeping these separate from the solver makes it straightforward to
    pass the same config to a QUBO encoder in Phase 4.
    """
    risk_aversion: float = DEFAULT_RISK_AVERSION
    max_weight: float = DEFAULT_MAX_WEIGHT
    min_weight: float = DEFAULT_MIN_WEIGHT
    risk_free_rate: float = RISK_FREE_RATE
    target_return: float | None = None          # optional lower bound on R_p
    include_transaction_costs: bool = True
    reference_weights: np.ndarray | None = None  # prior portfolio for turnover calc


@dataclass
class OptimizationResult:
    """
    Complete output of a single optimization run.

    Attributes mirror PortfolioSolution in src/optimization/portfolio_model.py
    so results can be forwarded to the benchmarking framework without conversion.
    """
    tickers: list[str]
    weights: np.ndarray
    expected_return: float
    variance: float
    volatility: float
    sharpe_ratio: float
    diversification_ratio: float
    turnover: float
    transaction_cost: float
    objective_value: float
    solver_status: str
    config: OptimizationConfig
    constraint_report: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

def load_problem_data(
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """
    Load tickers, expected returns, covariance matrix, and transaction costs
    from the processed datasets produced in Phase 2B.

    Returns
    -------
    tickers           : list[str]      — ordered asset symbols
    expected_returns  : ndarray (N,)   — annualised mean log returns
    covariance_matrix : ndarray (N, N) — annualised covariance matrix
    transaction_costs : ndarray (N,)   — round-trip cost per asset
    """
    er = pd.read_csv(processed_dir / "expected_returns.csv", index_col="Ticker")
    cov = pd.read_csv(processed_dir / "covariance_matrix.csv", index_col="Ticker")
    tc = pd.read_csv(processed_dir / "transaction_costs.csv", index_col="Ticker")

    tickers = er.index.tolist()
    # Align covariance and transaction costs to the same ticker order
    cov = cov.loc[tickers, tickers]
    tc = tc.loc[tickers]

    return (
        tickers,
        er["Expected_Return"].values.astype(float),
        cov.values.astype(float),
        tc["Transaction_Cost"].values.astype(float),
    )


# ---------------------------------------------------------------------------
# CVXPY problem builder  (objective + constraints are explicit and separated)
# ---------------------------------------------------------------------------

def _build_cvxpy_problem(
    mu: np.ndarray,
    sigma: np.ndarray,
    tc: np.ndarray,
    config: OptimizationConfig,
    n: int,
) -> tuple[cp.Problem, cp.Variable]:
    """
    Construct the CVXPY problem.

    The objective and each constraint are built as named Python objects
    so they can be inspected, logged, and later mapped to QUBO penalties.

    Objective (maximise → minimise negative):
        min  λ · wᵀΣw  −  μᵀw  +  cᵀw   (transaction cost from scratch)

    Constraints:
        C1: Σ w_i = 1          (budget / fully-invested)
        C2: w_i ≥ min_weight   (long-only)
        C3: w_i ≤ max_weight   (concentration limit)
        C4: μᵀw ≥ r_target     (optional target return)
    """
    w = cp.Variable(n, name="weights")

    # ── Objective terms (kept separate for QUBO mapping) ──────────────────
    risk_term = config.risk_aversion * cp.quad_form(w, sigma)          # λ wᵀΣw
    return_term = mu @ w                                                # μᵀw
    if config.include_transaction_costs:
        ref = config.reference_weights if config.reference_weights is not None else np.zeros(n)
        cost_term = tc @ cp.abs(w - ref)                               # cᵀ|w − w_ref|
    else:
        cost_term = 0.0

    objective = cp.Minimize(risk_term - return_term + cost_term)

    # ── Constraints (named for inspection) ────────────────────────────────
    c_budget = [cp.sum(w) == 1]                                        # C1
    c_long_only = [w >= config.min_weight]                             # C2
    c_max_weight = [w <= config.max_weight]                            # C3
    constraints = c_budget + c_long_only + c_max_weight

    if config.target_return is not None:                               # C4 (optional)
        constraints.append(mu @ w >= config.target_return)

    return cp.Problem(objective, constraints), w


# ---------------------------------------------------------------------------
# Main optimizer
# ---------------------------------------------------------------------------

class MeanVarianceOptimizer:
    """
    Classical Mean-Variance Portfolio Optimizer.

    Solves the Markowitz problem via CVXPY and exports results to
    results/classical/.

    Usage
    -----
    >>> optimizer = MeanVarianceOptimizer()
    >>> result = optimizer.solve()
    >>> optimizer.save(result)
    """

    def __init__(
        self,
        config: OptimizationConfig | None = None,
        processed_dir: Path = PROCESSED_DIR,
        results_dir: Path = RESULTS_DIR,
    ) -> None:
        self.config = config or OptimizationConfig()
        self.processed_dir = processed_dir
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.tickers, self.mu, self.sigma, self.tc = load_problem_data(processed_dir)
        self.n = len(self.tickers)
        logger.info("Loaded %d assets from %s", self.n, processed_dir)

    def solve(self) -> OptimizationResult:
        """
        Solve the mean-variance problem and return a fully populated result.

        Raises
        ------
        RuntimeError
            If CVXPY cannot find an optimal or near-optimal solution.
        """
        logger.info(
            "Solving MV problem | λ=%.2f | max_w=%.0f%% | tc=%s",
            self.config.risk_aversion,
            self.config.max_weight * 100,
            self.config.include_transaction_costs,
        )

        problem, w_var = _build_cvxpy_problem(
            self.mu, self.sigma, self.tc, self.config, self.n
        )
        problem.solve(solver=cp.CLARABEL, verbose=False)

        status = problem.status
        if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"CVXPY solver failed with status: {status!r}")
        if status == cp.OPTIMAL_INACCURATE:
            logger.warning("Solver returned OPTIMAL_INACCURATE — results may be imprecise")

        weights = np.clip(w_var.value, 0.0, None)          # numerical clean-up
        weights /= weights.sum()                            # re-normalise to exactly 1

        ref = self.config.reference_weights if self.config.reference_weights is not None \
            else equal_weight_portfolio(self.n)

        result = OptimizationResult(
            tickers=self.tickers,
            weights=weights,
            expected_return=portfolio_return(weights, self.mu),
            variance=portfolio_variance(weights, self.sigma),
            volatility=portfolio_volatility(weights, self.sigma),
            sharpe_ratio=sharpe_ratio(weights, self.mu, self.sigma, self.config.risk_free_rate),
            diversification_ratio=diversification_ratio(weights, self.sigma),
            turnover=portfolio_turnover(weights, ref),
            transaction_cost=transaction_cost_penalty(weights, self.tc, ref),
            objective_value=float(problem.value),
            solver_status=status,
            config=self.config,
            constraint_report=validate_constraints(
                weights, self.tickers, self.config.max_weight, self.config.min_weight
            ),
        )

        logger.info(
            "Solved | R_p=%.4f | σ_p=%.4f | Sharpe=%.4f | status=%s",
            result.expected_return, result.volatility, result.sharpe_ratio, status,
        )
        return result

    # -----------------------------------------------------------------------
    # Export helpers
    # -----------------------------------------------------------------------

    def save(self, result: OptimizationResult) -> None:
        """Write all output CSVs to results/classical/."""
        self._save_optimal_weights(result)
        self._save_portfolio_summary(result)
        self._save_constraint_validation(result)
        logger.info("Results saved to %s", self.results_dir)

    def _save_optimal_weights(self, result: OptimizationResult) -> None:
        df = pd.DataFrame({
            "Ticker": result.tickers,
            "Weight": result.weights,
            "Weight_Pct": result.weights * 100,
        }).sort_values("Weight", ascending=False)
        df.to_csv(self.results_dir / "optimal_weights.csv", index=False, float_format="%.8f")

    def _save_portfolio_summary(self, result: OptimizationResult) -> None:
        ew = equal_weight_portfolio(self.n)
        comparison = compare_portfolios(
            ew, result.weights,
            ("Equal_Weight", "Optimized"),
            self.mu, self.sigma, self.config.risk_free_rate,
        )
        rows = []
        for portfolio_name, metrics in comparison.items():
            row = {"Portfolio": portfolio_name}
            row.update(metrics)
            rows.append(row)
        pd.DataFrame(rows).to_csv(
            self.results_dir / "portfolio_summary.csv", index=False, float_format="%.8f"
        )

    def _save_constraint_validation(self, result: OptimizationResult) -> None:
        report = result.constraint_report
        rows = [
            {"Constraint": "Budget (Σw = 1)", "Satisfied": report["budget_satisfied"],
             "Value": f"{report['weight_sum']:.8f}"},
            {"Constraint": "Long-only (w ≥ 0)", "Satisfied": report["long_only_satisfied"],
             "Value": f"min={result.weights.min():.8f}"},
            {"Constraint": f"Max weight (w ≤ {self.config.max_weight:.0%})",
             "Satisfied": report["max_weight_satisfied"],
             "Value": f"max={result.weights.max():.8f}"},
        ]
        if result.constraint_report["violations"]:
            for v in result.constraint_report["violations"]:
                rows.append({"Constraint": "VIOLATION", "Satisfied": False, "Value": v})
        pd.DataFrame(rows).to_csv(
            self.results_dir / "constraint_validation.csv", index=False
        )

    # -----------------------------------------------------------------------
    # Console report
    # -----------------------------------------------------------------------

    def print_report(self, result: OptimizationResult) -> None:
        """Print a formatted summary to stdout."""
        sep = "-" * 52
        print(f"\n{'=' * 52}")
        print("  MEAN-VARIANCE OPTIMIZER — RESULTS")
        print(f"{'=' * 52}")
        print(f"  Risk aversion λ : {result.config.risk_aversion}")
        print(f"  Solver status   : {result.solver_status}")
        print(sep)
        print(f"  Expected return : {result.expected_return:+.4f}  ({result.expected_return*100:+.2f}%)")
        print(f"  Volatility      : {result.volatility:.4f}  ({result.volatility*100:.2f}%)")
        print(f"  Variance        : {result.variance:.6f}")
        print(f"  Sharpe ratio    : {result.sharpe_ratio:.4f}")
        print(f"  Diversif. ratio : {result.diversification_ratio:.4f}")
        print(f"  Turnover        : {result.turnover:.4f}")
        print(f"  Transaction cost: {result.transaction_cost:.6f}")
        print(sep)
        print("  OPTIMAL WEIGHTS")
        print(sep)
        for ticker, w in sorted(zip(result.tickers, result.weights), key=lambda x: -x[1]):
            bar = "█" * int(w * 40)
            print(f"  {ticker:<6}  {w:6.2%}  {bar}")
        print(sep)
        cr = result.constraint_report
        status = "PASS" if cr["all_satisfied"] else "FAIL"
        print(f"  Constraints     : {status}")
        if cr["violations"]:
            for v in cr["violations"]:
                print(f"    ✗ {v}")
        print(f"{'=' * 52}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    optimizer = MeanVarianceOptimizer()
    result = optimizer.solve()
    optimizer.print_report(result)
    optimizer.save(result)
