"""
Benchmarking Framework
======================
Reproducible comparison between classical and quantum portfolio solvers.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.optimization.portfolio_model import PortfolioInput, PortfolioSolution
from src.optimization.evaluation import evaluate_solution


@dataclass
class BenchmarkResult:
    solver_name: str
    solution: PortfolioSolution
    runtime_seconds: float
    metrics: dict[str, float] = field(default_factory=dict)


class BenchmarkRunner:
    """
    Runs multiple solvers on the same PortfolioInput and collects results.

    Parameters
    ----------
    solvers : list of BaseOptimizer instances
    """

    def __init__(self, solvers: list) -> None:
        self.solvers = solvers

    def run(self, problem: PortfolioInput) -> list[BenchmarkResult]:
        results = []
        for solver in self.solvers:
            t0 = time.perf_counter()
            solution = solver.solve(problem)
            elapsed = time.perf_counter() - t0
            metrics = evaluate_solution(solution, problem)
            results.append(BenchmarkResult(
                solver_name=solution.solver,
                solution=solution,
                runtime_seconds=round(elapsed, 4),
                metrics=metrics,
            ))
        return results

    def save_results(self, results: list[BenchmarkResult], output_path: Path) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = []
        for r in results:
            data.append({
                "solver": r.solver_name,
                "runtime_seconds": r.runtime_seconds,
                "metrics": r.metrics,
                "weights": r.solution.weights.tolist(),
                "assets": r.solution.assets,
            })
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

    def print_summary(self, results: list[BenchmarkResult]) -> None:
        print("\n" + "=" * 70)
        print(f"  {'Solver':<22} {'Return':>8} {'Vol':>8} {'Sharpe':>8} {'Time(s)':>9}")
        print("-" * 70)
        for r in results:
            m = r.metrics
            print(
                f"  {r.solver_name:<22} "
                f"{m['expected_return']*100:>7.2f}% "
                f"{m['volatility']*100:>7.2f}% "
                f"{m['sharpe_ratio']:>8.4f} "
                f"{r.runtime_seconds:>9.3f}s"
            )
        print("=" * 70)
