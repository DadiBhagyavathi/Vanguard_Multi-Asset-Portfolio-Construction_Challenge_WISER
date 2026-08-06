"""
efficient_frontier.py
=====================
Efficient Frontier Generator — Phase 3.

Traces the mean-variance efficient frontier by solving the Markowitz
problem across a grid of risk-aversion values λ ∈ [λ_min, λ_max].

Each point on the frontier is a fully constrained optimal portfolio
(long-only, fully-invested, max 20% per asset).

Outputs
-------
results/classical/efficient_frontier.csv
    Columns: lambda, expected_return, volatility, sharpe_ratio, <ticker>...

Visualization code (not auto-executed) is provided at the bottom of
this module and can be called from a notebook or analysis script.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

from optimization.portfolio_metrics import (
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
)
from optimization.classical_optimizer import (
    PROCESSED_DIR,
    RESULTS_DIR,
    OptimizationConfig,
    load_problem_data,
    _build_cvxpy_problem,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_FRONTIER_POINTS: int = 100
LAMBDA_MIN: float = 0.1
LAMBDA_MAX: float = 50.0
RISK_FREE_RATE: float = 0.04
MAX_WEIGHT: float = 0.20


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FrontierPoint:
    """A single portfolio on the efficient frontier."""
    lam: float
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe: float


# ---------------------------------------------------------------------------
# Frontier solver
# ---------------------------------------------------------------------------

class EfficientFrontierGenerator:
    """
    Traces the efficient frontier by sweeping over risk-aversion λ.

    For each λ the same CVXPY problem structure used in MeanVarianceOptimizer
    is solved, ensuring the frontier is consistent with the optimal portfolio.

    Usage
    -----
    >>> gen = EfficientFrontierGenerator()
    >>> points = gen.compute()
    >>> gen.save(points)
    """

    def __init__(
        self,
        n_points: int = N_FRONTIER_POINTS,
        lambda_min: float = LAMBDA_MIN,
        lambda_max: float = LAMBDA_MAX,
        max_weight: float = MAX_WEIGHT,
        risk_free_rate: float = RISK_FREE_RATE,
        processed_dir: Path = PROCESSED_DIR,
        results_dir: Path = RESULTS_DIR,
    ) -> None:
        self.n_points = n_points
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.max_weight = max_weight
        self.risk_free_rate = risk_free_rate
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.tickers, self.mu, self.sigma, self.tc = load_problem_data(processed_dir)
        self.n = len(self.tickers)

    def compute(self) -> list[FrontierPoint]:
        """
        Solve the MV problem for each λ on a log-spaced grid.

        Log-spacing concentrates points near the low-risk end of the
        frontier where the curve is most curved and most informative.

        Returns
        -------
        List of FrontierPoint, sorted by ascending volatility.
        Infeasible or failed solves are silently skipped with a warning.
        """
        lambdas = np.logspace(
            np.log10(self.lambda_min),
            np.log10(self.lambda_max),
            self.n_points,
        )
        points: list[FrontierPoint] = []

        logger.info(
            "Computing efficient frontier | %d points | λ ∈ [%.2f, %.2f]",
            self.n_points, self.lambda_min, self.lambda_max,
        )

        for lam in lambdas:
            config = OptimizationConfig(
                risk_aversion=lam,
                max_weight=self.max_weight,
                include_transaction_costs=False,   # frontier is cost-free by convention
            )
            problem, w_var = _build_cvxpy_problem(
                self.mu, self.sigma, self.tc, config, self.n
            )
            problem.solve(solver=cp.CLARABEL, verbose=False)

            if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                logger.warning("λ=%.4f skipped — solver status: %s", lam, problem.status)
                continue

            w = np.clip(w_var.value, 0.0, None)
            w /= w.sum()

            points.append(FrontierPoint(
                lam=lam,
                weights=w,
                expected_return=portfolio_return(w, self.mu),
                volatility=portfolio_volatility(w, self.sigma),
                sharpe=sharpe_ratio(w, self.mu, self.sigma, self.risk_free_rate),
            ))

        points.sort(key=lambda p: p.volatility)
        logger.info("Frontier computed | %d valid points", len(points))
        return points

    # -----------------------------------------------------------------------
    # Export
    # -----------------------------------------------------------------------

    def save(self, points: list[FrontierPoint]) -> Path:
        """
        Write efficient_frontier.csv to results/classical/.

        Columns: lambda, expected_return, volatility, sharpe_ratio, <ticker>...
        """
        rows = []
        for p in points:
            row: dict = {
                "lambda": p.lam,
                "expected_return": p.expected_return,
                "volatility": p.volatility,
                "sharpe_ratio": p.sharpe,
            }
            for ticker, w in zip(self.tickers, p.weights):
                row[ticker] = w
            rows.append(row)

        df = pd.DataFrame(rows)
        out_path = self.results_dir / "efficient_frontier.csv"
        df.to_csv(out_path, index=False, float_format="%.8f")
        logger.info("Efficient frontier saved → %s  (%d rows)", out_path, len(df))
        return out_path

    # -----------------------------------------------------------------------
    # Summary statistics
    # -----------------------------------------------------------------------

    def summary(self, points: list[FrontierPoint]) -> None:
        """Print key frontier statistics to stdout."""
        returns = [p.expected_return for p in points]
        vols = [p.volatility for p in points]
        sharpes = [p.sharpe for p in points]
        best = max(points, key=lambda p: p.sharpe)

        print(f"\n{'=' * 52}")
        print("  EFFICIENT FRONTIER SUMMARY")
        print(f"{'=' * 52}")
        print(f"  Points computed   : {len(points)}")
        print(f"  Return range      : {min(returns):+.4f}  →  {max(returns):+.4f}")
        print(f"  Volatility range  : {min(vols):.4f}  →  {max(vols):.4f}")
        print(f"  Sharpe range      : {min(sharpes):.4f}  →  {max(sharpes):.4f}")
        print(f"  Max-Sharpe point  : R={best.expected_return:+.4f}  σ={best.volatility:.4f}"
              f"  S={best.sharpe:.4f}  λ={best.lam:.4f}")
        print(f"{'=' * 52}\n")


# ---------------------------------------------------------------------------
# Visualization code  (not auto-executed — call from notebook or script)
# ---------------------------------------------------------------------------

def plot_efficient_frontier(
    frontier_csv: str | Path,
    optimal_weights_csv: str | Path,
    save_path: str | Path | None = None,
) -> None:
    """
    1. Efficient Frontier curve with colour-coded Sharpe ratio.

    Parameters
    ----------
    frontier_csv        : path to results/classical/efficient_frontier.csv
    optimal_weights_csv : path to results/classical/optimal_weights.csv
    save_path           : if provided, saves figure instead of showing it
    """
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    df = pd.read_csv(frontier_csv)
    opt = pd.read_csv(optimal_weights_csv)

    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(
        df["volatility"] * 100, df["expected_return"] * 100,
        c=df["sharpe_ratio"], cmap="viridis", s=20, zorder=3,
    )
    plt.colorbar(sc, ax=ax, label="Sharpe Ratio")

    # Mark the max-Sharpe point
    best = df.loc[df["sharpe_ratio"].idxmax()]
    ax.scatter(
        best["volatility"] * 100, best["expected_return"] * 100,
        marker="*", s=300, color="gold", zorder=5, label="Max Sharpe",
    )

    ax.set_xlabel("Annualised Volatility (%)")
    ax.set_ylabel("Annualised Expected Return (%)")
    ax.set_title("Efficient Frontier — Mean-Variance Optimization")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()


def plot_asset_allocation(
    optimal_weights_csv: str | Path,
    save_path: str | Path | None = None,
) -> None:
    """
    2. Asset Allocation Pie Chart for the optimal portfolio.

    Assets with weight < 0.5% are grouped into 'Other'.
    """
    import matplotlib.pyplot as plt

    df = pd.read_csv(optimal_weights_csv)
    df = df[df["Weight"] > 0.005].copy()
    df = df.sort_values("Weight", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(
        df["Weight"],
        labels=df["Ticker"],
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.82,
    )
    for t in autotexts:
        t.set_fontsize(9)
    ax.set_title("Optimal Portfolio — Asset Allocation")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()


def plot_risk_return_scatter(
    frontier_csv: str | Path,
    processed_dir: str | Path = PROCESSED_DIR,
    save_path: str | Path | None = None,
) -> None:
    """
    3. Risk vs Return Scatter — individual assets overlaid on the frontier.
    """
    import matplotlib.pyplot as plt

    df_frontier = pd.read_csv(frontier_csv)
    mu = pd.read_csv(Path(processed_dir) / "expected_returns.csv", index_col="Ticker")
    vol = pd.read_csv(Path(processed_dir) / "volatility.csv", index_col="Ticker")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        df_frontier["volatility"] * 100,
        df_frontier["expected_return"] * 100,
        "b-", linewidth=2, label="Efficient Frontier", zorder=2,
    )
    for ticker in mu.index:
        ax.scatter(
            vol.loc[ticker, "Annualized_Volatility"] * 100,
            mu.loc[ticker, "Expected_Return"] * 100,
            s=80, zorder=3,
        )
        ax.annotate(
            ticker,
            (vol.loc[ticker, "Annualized_Volatility"] * 100,
             mu.loc[ticker, "Expected_Return"] * 100),
            textcoords="offset points", xytext=(6, 4), fontsize=8,
        )

    ax.set_xlabel("Annualised Volatility (%)")
    ax.set_ylabel("Annualised Expected Return (%)")
    ax.set_title("Risk vs Return — Individual Assets & Efficient Frontier")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()


def plot_weight_distribution(
    optimal_weights_csv: str | Path,
    save_path: str | Path | None = None,
) -> None:
    """
    4. Portfolio Weight Distribution — horizontal bar chart.
    """
    import matplotlib.pyplot as plt

    df = pd.read_csv(optimal_weights_csv).sort_values("Weight")
    colors = ["#2196F3" if w > 0.001 else "#BDBDBD" for w in df["Weight"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(df["Ticker"], df["Weight"] * 100, color=colors)
    ax.axvline(x=20, color="red", linestyle="--", linewidth=1, label="Max weight (20%)")
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xlabel("Portfolio Weight (%)")
    ax.set_title("Optimal Portfolio — Weight Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    gen = EfficientFrontierGenerator()
    points = gen.compute()
    gen.summary(points)
    gen.save(points)
