"""
Main Entry Point — Quantum Portfolio Optimization Pipeline
==========================================================
CLI entry point supporting three modes:
    classical : Mean-variance optimization (CVXPY)
    qaoa      : Full quantum pipeline (QUBO → Ising → QAOA)
    hybrid    : Classical warm-start + Improved QAOA

Usage:
    python src/main.py --mode classical --assets AAPL MSFT GOOGL
    python src/main.py --mode qaoa --assets AAPL MSFT GOOGL --p-layers 2
    python src/main.py --mode hybrid --assets AAPL MSFT GOOGL JPM SPY --cardinality 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.config.constants import VALID_MODES
from src.config.settings import settings
from src.optimization.portfolio_model import PortfolioInput, PortfolioSolution
from src.optimization.classical_optimizer import MeanVarianceOptimizer
from src.optimization.evaluation import evaluate_solution
from src.utils.logger import logger


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

DATA_DIR = ROOT / "datasets" / "processed"


def load_portfolio_input(assets: list[str], risk_aversion: float) -> PortfolioInput:
    returns_df = pd.read_csv(DATA_DIR / "expected_returns.csv", index_col=0)
    cov_df = pd.read_csv(DATA_DIR / "covariance_matrix.csv", index_col=0)
    tickers = returns_df.index.tolist()

    invalid = [a for a in assets if a not in tickers]
    if invalid:
        raise ValueError(f"Unknown tickers: {invalid}. Valid: {tickers}")

    indices = [tickers.index(a) for a in assets]
    mu = returns_df["Expected_Return"].values[indices]
    sigma = cov_df.values[np.ix_(indices, indices)]

    return PortfolioInput(
        assets=assets,
        expected_returns=mu,
        covariance_matrix=sigma,
        risk_aversion=risk_aversion,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantum Portfolio Optimization — WISER × Vanguard"
    )
    parser.add_argument("--mode", choices=VALID_MODES, default="classical",
                        help="Optimization mode: classical | qaoa | hybrid")
    parser.add_argument("--assets", nargs="+",
                        default=["AAPL", "MSFT", "NVDA", "GOOGL", "JPM"],
                        help="Asset tickers")
    parser.add_argument("--cardinality", type=int, default=settings.DEFAULT_CARDINALITY,
                        help="Number of assets to select (K)")
    parser.add_argument("--p-layers", type=int, default=settings.QAOA_P_LAYERS,
                        help="QAOA circuit depth")
    parser.add_argument("--risk-aversion", type=float, default=settings.RISK_AVERSION,
                        help="Risk-aversion lambda")
    parser.add_argument("--shots", type=int, default=256,
                        help="QAOA measurement shots")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results JSON to this path")
    return parser.parse_args()


def _print_solution(solution: PortfolioSolution, metrics: dict) -> None:
    print("\n" + "=" * 56)
    print(f"  SOLVER : {solution.solver}")
    print("=" * 56)
    print(f"  Expected Return : {metrics['expected_return']*100:.2f}%")
    print(f"  Volatility      : {metrics['volatility']*100:.2f}%")
    print(f"  Sharpe Ratio    : {metrics['sharpe_ratio']:.4f}")
    print(f"  Diversification : {metrics['diversification_ratio']:.4f}")
    print(f"  Assets Selected : {metrics['n_assets_selected']}")
    print("-" * 56)
    print("  ALLOCATIONS:")
    for asset, w in zip(solution.assets, solution.weights):
        bar = "█" * int(w * 40)
        print(f"    {asset:6s}  {w*100:5.1f}%  {bar}")
    print("=" * 56)


def main() -> None:
    args = parse_args()
    logger.info("Mode={} | Assets={} | p={} | K={}", args.mode, args.assets, args.p_layers, args.cardinality)

    # Load data
    try:
        problem = load_portfolio_input(args.assets, args.risk_aversion)
    except FileNotFoundError:
        logger.error("Processed data not found. Run: python copilot/backend/generate_sample_data.py")
        sys.exit(1)
    except ValueError as e:
        logger.error("{}", e)
        sys.exit(1)

    solution: PortfolioSolution

    if args.mode == "classical":
        optimizer = MeanVarianceOptimizer(max_weight=0.40)
        solution = optimizer.solve(problem)

    elif args.mode == "qaoa":
        from src.quantum.qubo import QUBOConfig
        from src.quantum.qaoa import QAOASolver
        qubo_cfg = QUBOConfig(
            n_bits=2,
            cardinality=min(args.cardinality, problem.n_assets),
            penalty_budget=10.0,
            penalty_cardinality=10.0,
            penalty_max_weight=5.0,
            max_weight=0.40,
        )
        solver = QAOASolver(
            p_layers=args.p_layers,
            shots=args.shots,
            max_iter=100,
            seed=42,
        )
        solution = solver.solve(problem, qubo_config=qubo_cfg)

    elif args.mode == "hybrid":
        from src.quantum.improved_qaoa import ImprovedQAOASolver, ImprovedQAOAConfig
        cfg = ImprovedQAOAConfig(
            p_layers=args.p_layers,
            shots=args.shots,
            max_iter=100,
            n_starts=3,
            n_bits=2,
            cardinality=min(args.cardinality, problem.n_assets),
            max_weight=0.40,
            risk_aversion=args.risk_aversion,
        )
        solver = ImprovedQAOASolver(config=cfg)
        solution = solver.solve(problem)
        solver.print_explanation()

    else:
        logger.error("Unknown mode: {}", args.mode)
        sys.exit(1)

    metrics = evaluate_solution(solution, problem)
    _print_solution(solution, metrics)

    if args.output:
        out = {
            "solver": solution.solver,
            "assets": solution.assets,
            "weights": solution.weights.tolist(),
            "metrics": metrics,
            "metadata": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                         for k, v in solution.metadata.items()},
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        logger.info("Results saved to {}", args.output)

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
