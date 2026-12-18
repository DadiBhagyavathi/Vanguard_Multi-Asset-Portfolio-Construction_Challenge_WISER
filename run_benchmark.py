"""
run_benchmark.py — Honest Portfolio Optimization Benchmark
=========================================================
Compares fair baselines against the 1-qubit-per-asset Select-K QAOA solvers
(penalty_x and Dicke+XY ring mixer) across p in {1, 2, 3, 4} and >= 20 seeds,
and logs raw (pre-repair) behavior of the legacy 20-qubit QAOA pipeline.

Baselines:
  1. Continuous Markowitz ("continuous relaxation, no cardinality limit")
  2. Brute-Force Best K-Subset (exact C(10, 3) = 120 enumeration + CVXPY)
  3. Random Feasible K-Subset (uniformly random K assets + CVXPY over seeds)

Run from project root:
    python run_benchmark.py
    python run_benchmark.py --noisy
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qiskit_aer import AerSimulator

from src.optimization.classical_optimizer import (
    MeanVarianceOptimizer,
    allocate_subset,
    brute_force_best_subset,
    compute_portfolio_stats,
)
from src.optimization.portfolio_model import PortfolioInput
from src.quantum.improved_qaoa import ImprovedQAOAConfig, ImprovedQAOASolver
from src.quantum.ising import ising_energy, qubo_to_ising
from src.quantum.qaoa import QAOASolver
from src.quantum.qubo import QUBOConfig
from src.quantum.selection_qaoa import SelectKQAOAConfig, SelectKQAOASolver
from src.quantum.selection_qubo import build_selection_qubo

PROCESSED = Path("datasets/processed")
RESULTS = Path("results/experiments")
EXP_RESULTS = Path("experiments/results")
RESULTS.mkdir(parents=True, exist_ok=True)
EXP_RESULTS.mkdir(parents=True, exist_ok=True)

RISK_AVERSION = 2.0
RF_RATE = 0.04
CARDINALITY = 3
MAX_WEIGHT = 0.40
BASE_SEED = 42


def load_dataset() -> PortfolioInput:
    """Load the preprocessed 10-asset Yahoo Finance dataset (read-only)."""
    er = pd.read_csv(PROCESSED / "expected_returns.csv", index_col=0)
    cov = pd.read_csv(PROCESSED / "covariance_matrix.csv", index_col=0)
    tickers = er.index.tolist()
    mu = er["Expected_Return"].values.astype(float)
    sigma = cov.loc[tickers, tickers].values.astype(float)
    sigma = 0.5 * (sigma + sigma.T)
    return PortfolioInput(
        assets=tickers,
        expected_returns=mu,
        covariance_matrix=sigma,
        risk_aversion=RISK_AVERSION,
    )


def indices_to_qiskit_bitstring(indices: tuple[int, ...] | list[int], n: int) -> str:
    """Convert selected asset indices (0..n-1) to a Qiskit bitstring (qubit 0 on right)."""
    bits = ["0"] * n
    for i in indices:
        bits[n - 1 - i] = "1"
    return "".join(bits)


def compute_exact_energy_stats(
    problem: PortfolioInput,
    K: int,
) -> dict[str, Any]:
    """
    Compute exact E_min and E_mean_feasible across all C(n, K) feasible states
    for the approximation ratio (E_mean_feasible - E_sampled) / (E_mean_feasible - E_min).
    """
    n = problem.n_assets
    Q = build_selection_qubo(problem, K=K, risk_aversion=problem.risk_aversion)
    model = qubo_to_ising(Q)

    feasible_energies = []
    for subset in itertools.combinations(range(n), K):
        z = np.zeros(n, dtype=float)
        z[list(subset)] = 1.0
        spins = 1.0 - 2.0 * z
        feasible_energies.append(ising_energy(model, spins))

    return {
        "E_min": float(min(feasible_energies)),
        "E_mean_feasible": float(np.mean(feasible_energies)),
    }


def run_baselines(
    problem: PortfolioInput,
    K: int,
    max_weight: float,
    seeds: list[int],
) -> dict[str, Any]:
    """Run (a) continuous relaxation, (b) brute-force K-subset, (c) random feasible."""
    # (a) Continuous Markowitz — no cardinality limit
    t0 = time.perf_counter()
    cont_sol = MeanVarianceOptimizer(max_weight=max_weight, risk_free_rate=RF_RATE).solve(problem)
    cont_time = time.perf_counter() - t0
    cont_stats = compute_portfolio_stats(problem, cont_sol.weights, RF_RATE)

    # (b) Exact Brute Force over all C(n, K) subsets
    t0 = time.perf_counter()
    ranked = brute_force_best_subset(problem, K=K, max_weight=max_weight, risk_free_rate=RF_RATE)
    bf_time = time.perf_counter() - t0
    bf_best = ranked[0]

    # (c) Random feasible K-subset baseline across the same seeds
    rand_utilities, rand_sharpes = [], []
    n = problem.n_assets
    for seed in seeds:
        rng = np.random.default_rng(seed)
        subset = tuple(sorted(int(i) for i in rng.choice(n, size=K, replace=False)))
        w = allocate_subset(problem, subset, max_weight=max_weight)
        st = compute_portfolio_stats(problem, w, RF_RATE)
        rand_utilities.append(st["utility"])
        rand_sharpes.append(st["sharpe_ratio"])

    return {
        "continuous": {
            "label": "continuous relaxation, no cardinality limit",
            "expected_return": cont_stats["expected_return"],
            "volatility": cont_stats["volatility"],
            "sharpe_ratio": cont_stats["sharpe_ratio"],
            "utility": cont_stats["utility"],
            "n_assets": int(np.sum(cont_sol.weights > 1e-4)),
            "weights": cont_sol.weights,
            "elapsed_sec": cont_time,
        },
        "brute_force": {
            "label": f"Brute-Force Best K={K} Subset",
            "assets": bf_best["assets"],
            "indices": bf_best["indices"],
            "bitstring": indices_to_qiskit_bitstring(bf_best["indices"], n),
            "expected_return": bf_best["expected_return"],
            "volatility": bf_best["volatility"],
            "sharpe_ratio": bf_best["sharpe_ratio"],
            "utility": bf_best["utility"],
            "weights": bf_best["weights"],
            "elapsed_sec": bf_time,
            "all_utilities": [r["utility"] for r in ranked],
            "all_sharpes": [r["sharpe_ratio"] for r in ranked],
        },
        "random_feasible": {
            "label": f"Random Feasible K={K} Subset",
            "utility_mean": float(np.mean(rand_utilities)),
            "utility_std": float(np.std(rand_utilities)),
            "sharpe_mean": float(np.mean(rand_sharpes)),
            "sharpe_std": float(np.std(rand_sharpes)),
        },
    }


def run_legacy_qaoa_audit(problem: PortfolioInput, K: int, max_weight: float) -> dict[str, Any]:
    """
    Run the legacy 20-qubit weight-bit QAOA solvers and report raw pre-repair
    feasibility honestly (never ranking infeasible outputs as valid).
    """
    qubo_cfg = QUBOConfig(
        n_bits=2,
        cardinality=K,
        penalty_budget=10.0,
        penalty_cardinality=10.0,
        penalty_max_weight=5.0,
        max_weight=max_weight,
        risk_aversion=RISK_AVERSION,
    )
    std_solver = QAOASolver(p_layers=1, shots=256, max_iter=80, seed=BASE_SEED)
    std_sol = std_solver.solve(problem, qubo_cfg)
    std_sum = float(std_sol.weights.sum())
    std_n = int(np.sum(std_sol.weights > 1e-6))
    std_feasible = abs(std_sum - 1.0) <= 1e-4 and std_n == K and std_sol.weights.max() <= max_weight + 1e-6
    std_status = "feasible" if std_feasible else f"infeasible: weights sum to {std_sum:.4f}"

    imp_cfg = ImprovedQAOAConfig(
        p_layers=1,
        shots=256,
        max_iter=80,
        n_starts=3,
        seed=BASE_SEED,
        n_bits=2,
        cardinality=K,
        max_weight=max_weight,
        risk_aversion=RISK_AVERSION,
    )
    imp_solver = ImprovedQAOASolver(imp_cfg)
    imp_sol = imp_solver.solve(problem)
    imp_meta = imp_sol.metadata
    imp_raw_sum = float(imp_meta.get("raw_weight_sum", imp_sol.weights.sum()))
    imp_raw_feasible = bool(imp_meta.get("raw_feasible", False))
    imp_status = (
        "raw feasible"
        if imp_raw_feasible
        else f"raw infeasible (sum={imp_raw_sum:.4f}, n={imp_meta.get('raw_n_assets')}); repaired_delta={imp_meta.get('repair_max_delta')}"
    )

    return {
        "standard_qaoa": {
            "status": std_status,
            "raw_feasible": std_feasible,
            "weight_sum": std_sum,
            "n_assets": std_n,
            "raw_sharpe_unranked": std_sol.sharpe_ratio,
            "weights": std_sol.weights,
        },
        "improved_qaoa_legacy": {
            "status": imp_status,
            "raw_feasible": imp_raw_feasible,
            "repaired": bool(imp_meta.get("repaired", False)),
            "repair_max_delta": float(imp_meta.get("repair_max_delta", 0.0)),
            "raw_weight_sum": imp_raw_sum,
            "repaired_sharpe": imp_sol.sharpe_ratio,
            "repaired_utility": compute_portfolio_stats(problem, imp_sol.weights, RF_RATE)["utility"],
            "weights": imp_sol.weights,
        },
    }


def make_simulator(noisy: bool, seed: int) -> tuple[AerSimulator, int, bool]:
    """Build either ideal AerSimulator or noisy FakeSherbrooke simulator."""
    if not noisy:
        return AerSimulator(seed_simulator=seed), 1, True
    from qiskit_ibm_runtime.fake_provider import FakeSherbrooke

    sim = AerSimulator.from_backend(FakeSherbrooke(), seed_simulator=seed)
    return sim, 3, False


def run_select_k_sweep(
    problem: PortfolioInput,
    K: int,
    max_weight: float,
    p_values: list[int],
    seeds: list[int],
    energy_stats: dict[str, Any],
    best_bitstring: str,
    best_utility: float,
    shots: int,
    max_iter: int,
    n_starts: int,
    noisy: bool,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Sweep SelectKQAOASolver over variants {penalty_x, xy}, depths p, and seeds.
    """
    e_min = energy_stats["E_min"]
    e_mean_feas = energy_stats["E_mean_feasible"]
    denom = e_mean_feas - e_min

    summary_rows: list[dict[str, Any]] = []
    raw_runs: list[dict[str, Any]] = []

    for variant in ["penalty_x", "xy"]:
        for p in p_values:
            feas_list, p_best_list, approx_list, gap_list, sharpe_list, time_list = (
                [], [], [], [], [], []
            )
            for seed in seeds:
                sim, opt_level, is_ideal = make_simulator(noisy=noisy, seed=seed)
                cfg = SelectKQAOAConfig(
                    cardinality=K,
                    max_weight=max_weight,
                    risk_aversion=RISK_AVERSION,
                    variant=variant,
                    objective="cvar",
                    alpha=0.25,
                    p_layers=p,
                    shots=shots,
                    max_iter=max_iter,
                    n_starts=n_starts,
                    top_n=5,
                    seed=seed,
                    risk_free_rate=RF_RATE,
                )
                solver = SelectKQAOASolver(
                    cfg,
                    simulator=sim,
                    transpile_opt_level=opt_level,
                    is_ideal_simulator=is_ideal,
                )
                sol = solver.solve(problem)
                m = sol.metadata

                counts = m["final_counts"]
                tot = sum(counts.values())
                p_best = counts.get(best_bitstring, 0) / tot if tot > 0 else 0.0
                e_sampled = float(m["mean_sampled_energy"])
                approx = (e_mean_feas - e_sampled) / denom if abs(denom) > 1e-12 else 0.0
                util_gap = best_utility - float(m["winner_utility"])

                feas_list.append(float(m["feasible_fraction"]))
                p_best_list.append(p_best)
                approx_list.append(approx)
                gap_list.append(util_gap)
                sharpe_list.append(float(sol.sharpe_ratio))
                time_list.append(float(m["elapsed_sec"]))

                raw_runs.append({
                    "variant": variant,
                    "p_layers": p,
                    "seed": seed,
                    "noisy": noisy,
                    "feasible_fraction": float(m["feasible_fraction"]),
                    "p_best_subset": p_best,
                    "approx_ratio": approx,
                    "utility_gap": util_gap,
                    "winner_utility": float(m["winner_utility"]),
                    "winner_sharpe": float(sol.sharpe_ratio),
                    "winner_assets": m["winner_assets"],
                    "elapsed_sec": float(m["elapsed_sec"]),
                })

            summary_rows.append({
                "variant": variant,
                "p_layers": p,
                "n_seeds": len(seeds),
                "noisy": noisy,
                "feasible_mean": float(np.mean(feas_list)),
                "feasible_std": float(np.std(feas_list)),
                "p_best_mean": float(np.mean(p_best_list)),
                "p_best_std": float(np.std(p_best_list)),
                "approx_ratio_mean": float(np.mean(approx_list)),
                "approx_ratio_std": float(np.std(approx_list)),
                "utility_gap_mean": float(np.mean(gap_list)),
                "utility_gap_std": float(np.std(gap_list)),
                "sharpe_mean": float(np.mean(sharpe_list)),
                "sharpe_std": float(np.std(sharpe_list)),
                "elapsed_mean_sec": float(np.mean(time_list)),
            })
            print(
                f"  [{variant:9s} p={p}] feas={np.mean(feas_list):.3f}+/-{np.std(feas_list):.3f} | "
                f"P(best)={np.mean(p_best_list):.4f}+/-{np.std(p_best_list):.4f} | "
                f"AR={np.mean(approx_list):+.3f}+/-{np.std(approx_list):.3f} | "
                f"Sharpe={np.mean(sharpe_list):.4f}+/-{np.std(sharpe_list):.4f}"
            )

    return pd.DataFrame(summary_rows), raw_runs


def save_benchmark_plot(
    summary_df: pd.DataFrame,
    baselines: dict[str, Any],
    out_path: Path,
) -> None:
    """Save a 4-panel honest benchmark comparison plot with mean +/- std error bars."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = {"penalty_x": "#d95f02", "xy": "#1b9e77"}
    labels = {"penalty_x": "SelectK QAOA (penalty_x)", "xy": "SelectK QAOA (Dicke + XY ring)"}

    panels = [
        (axes[0, 0], "feasible_mean", "feasible_std", "Fraction of Shots with K=3 Assets", None, None),
        (axes[0, 1], "p_best_mean", "p_best_std", "P(Sampling Brute-Force Best Subset)", 1.0 / 120.0, "Random feasible (1/120)"),
        (axes[1, 0], "approx_ratio_mean", "approx_ratio_std", "Approximation Ratio (E_rand_feas - E_samp)/(E_rand_feas - E_min)", 0.0, "Random feasible (AR = 0)"),
        (axes[1, 1], "sharpe_mean", "sharpe_std", "Shortlist Winner Sharpe Ratio", baselines["brute_force"]["sharpe_ratio"], "Brute-Force Best K=3"),
    ]

    for ax, mean_col, std_col, title, ref_val, ref_label in panels:
        for variant in ["penalty_x", "xy"]:
            sub = summary_df[summary_df["variant"] == variant].sort_values("p_layers")
            if sub.empty:
                continue
            ax.errorbar(
                sub["p_layers"],
                sub[mean_col],
                yerr=sub[std_col],
                marker="o",
                capsize=4,
                linewidth=2,
                color=colors[variant],
                label=labels[variant],
            )
        if ref_val is not None:
            ax.axhline(ref_val, color="#377eb8", linestyle="--", linewidth=1.3, label=ref_label)
        if mean_col == "sharpe_mean":
            ax.axhline(
                baselines["random_feasible"]["sharpe_mean"],
                color="#7570b3",
                linestyle=":",
                linewidth=1.3,
                label="Random Feasible Mean",
            )
        ax.set_xlabel("QAOA Depth (p)")
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks(sorted(summary_df["p_layers"].unique()))
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Honest Select-K QAOA Benchmark (10 Assets, K=3, max_weight=40%, lambda=2.0)",
        fontsize=12.5,
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_summary_markdown(
    summary_df: pd.DataFrame,
    baselines: dict[str, Any],
    legacy: dict[str, Any],
    out_path: Path,
) -> None:
    """Write an honest markdown summary table matching all benchmark numbers."""
    cont = baselines["continuous"]
    bf = baselines["brute_force"]
    rf = baselines["random_feasible"]
    std_leg = legacy["standard_qaoa"]
    imp_leg = legacy["improved_qaoa_legacy"]

    rows_md = []
    for _, r in summary_df.iterrows():
        rows_md.append(
            f"| SelectKQAOA ({r['variant']}) | p={int(r['p_layers'])} | "
            f"{r['feasible_mean']:.3f} ± {r['feasible_std']:.3f} | "
            f"{r['p_best_mean']:.4f} ± {r['p_best_std']:.4f} | "
            f"{r['approx_ratio_mean']:+.3f} ± {r['approx_ratio_std']:.3f} | "
            f"{r['utility_gap_mean']:.5f} ± {r['utility_gap_std']:.5f} | "
            f"{r['sharpe_mean']:.4f} ± {r['sharpe_std']:.4f} |"
        )

    md = f"""# Honest Portfolio Optimization Benchmark Summary

## Baselines (10 Assets, K={CARDINALITY}, max_weight={MAX_WEIGHT:.0%}, lambda={RISK_AVERSION})

| Method | Status / Scope | Expected Return | Volatility | Sharpe Ratio | Utility |
|---|---|---|---|---|---|
| Classical Markowitz | {cont['label']} ({cont['n_assets']} assets) | {cont['expected_return']:.4f} | {cont['volatility']:.4f} | {cont['sharpe_ratio']:.4f} | {cont['utility']:.6f} |
| Brute-Force Best K={CARDINALITY} | Exact optimum over C(10,3)=120 ({', '.join(bf['assets'])}) | {bf['expected_return']:.4f} | {bf['volatility']:.4f} | {bf['sharpe_ratio']:.4f} | {bf['utility']:.6f} |
| Random Feasible K={CARDINALITY} | Mean over {int(summary_df['n_seeds'].iloc[0])} seeds (exact CVXPY weights) | — | — | {rf['sharpe_mean']:.4f} ± {rf['sharpe_std']:.4f} | {rf['utility_mean']:.6f} ± {rf['utility_std']:.6f} |

## Legacy 20-Qubit Weight-Bits Audit (Raw Pre-Repair)

| Legacy Solver | Raw Status (Before Repair) | Notes |
|---|---|---|
| Standard QAOA (20 qubits) | **{std_leg['status']}** | Excluded from ranking because raw output violates constraints |
| Improved QAOA (20 qubits) | {imp_leg['status']} | Post-repair Sharpe={imp_leg['repaired_sharpe']:.4f} comes from classical repair |

## Select-K QAOA Results (1 Qubit per Asset, CVaR alpha=0.25, mean ± std)

| Variant | Depth | Feasible Fraction | P(Best Subset) | Approx. Ratio | Utility Gap | Winner Sharpe |
|---|---|---|---|---|---|---|
{chr(10).join(rows_md)}
"""
    out_path.write_text(md, encoding="utf-8")


def print_console_table(
    summary_df: pd.DataFrame,
    baselines: dict[str, Any],
    legacy: dict[str, Any],
) -> None:
    """Print the benchmark table cleanly to stdout."""
    cont = baselines["continuous"]
    bf = baselines["brute_force"]
    rf = baselines["random_feasible"]
    std_leg = legacy["standard_qaoa"]
    imp_leg = legacy["improved_qaoa_legacy"]

    print("\n" + "=" * 96)
    print("  HONEST BENCHMARK RESULTS (10 Assets, K=3, max_weight=40%, lambda=2.0)")
    print("=" * 96)
    print(f"  Baseline (a) Classical MVO [{cont['label']}]:")
    print(f"    Sharpe={cont['sharpe_ratio']:.4f} | Utility={cont['utility']:.6f} | Assets={cont['n_assets']} | Time={cont['elapsed_sec']:.4f}s")
    print(f"  Baseline (b) Brute-Force Best K=3 {bf['assets']}:")
    print(f"    Sharpe={bf['sharpe_ratio']:.4f} | Utility={bf['utility']:.6f} | Time={bf['elapsed_sec']:.3f}s")
    print(f"  Baseline (c) Random Feasible K=3:")
    print(f"    Sharpe={rf['sharpe_mean']:.4f} +/- {rf['sharpe_std']:.4f} | Utility={rf['utility_mean']:.6f} +/- {rf['utility_std']:.6f}")
    print("-" * 96)
    print(f"  Legacy Standard QAOA (20q): {std_leg['status']} (NOT RANKED)")
    print(f"  Legacy Improved QAOA (20q): {imp_leg['status']}")
    print("-" * 96)
    print(
        f"  {'Variant':<11} {'p':>2}  {'Feas Frac':>15}  {'P(Best)':>15}  "
        f"{'Approx Ratio':>16}  {'Util Gap':>16}  {'Sharpe':>15}"
    )
    print("-" * 96)
    for _, r in summary_df.iterrows():
        print(
            f"  {r['variant']:<11} {int(r['p_layers']):>2}  "
            f"{r['feasible_mean']:.3f}+/-{r['feasible_std']:.3f}    "
            f"{r['p_best_mean']:.4f}+/-{r['p_best_std']:.4f}  "
            f"{r['approx_ratio_mean']:+.3f}+/-{r['approx_ratio_std']:.3f}   "
            f"{r['utility_gap_mean']:.5f}+/-{r['utility_gap_std']:.5f}  "
            f"{r['sharpe_mean']:.4f}+/-{r['sharpe_std']:.4f}"
        )
    print("=" * 96)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run honest portfolio optimization benchmark")
    parser.add_argument("--noisy", action="store_true", help="Use FakeSherbrooke noisy Aer backend")
    parser.add_argument("--seeds", type=int, default=None, help="Number of random seeds (default: 20 ideal, 3 noisy)")
    parser.add_argument("--p-values", type=int, nargs="+", default=None, help="QAOA depths to test (default: 1 2 3 4 ideal, 1 2 noisy)")
    parser.add_argument("--shots", type=int, default=None, help="Measurement shots per evaluation")
    parser.add_argument("--max-iter", type=int, default=None, help="COBYLA max iterations per start")
    parser.add_argument("--n-starts", type=int, default=None, help="Multi-start count")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    noisy = args.noisy

    n_seeds = args.seeds if args.seeds is not None else (3 if noisy else 20)
    p_values = args.p_values if args.p_values is not None else ([1, 2] if noisy else [1, 2, 3, 4])
    shots = args.shots if args.shots is not None else (256 if noisy else 512)
    max_iter = args.max_iter if args.max_iter is not None else (12 if noisy else 40)
    n_starts = args.n_starts if args.n_starts is not None else (1 if noisy else 2)

    seeds = list(range(BASE_SEED, BASE_SEED + n_seeds))
    problem = load_dataset()
    energy_stats = compute_exact_energy_stats(problem, K=CARDINALITY)

    print("Running classical baselines (MVO, brute-force C(10,3), random feasible)...")
    baselines = run_baselines(problem, K=CARDINALITY, max_weight=MAX_WEIGHT, seeds=seeds)

    print("Auditing legacy 20-qubit QAOA solvers (pre-repair feasibility)...")
    legacy = run_legacy_qaoa_audit(problem, K=CARDINALITY, max_weight=MAX_WEIGHT)

    mode_label = "NOISY (FakeSherbrooke)" if noisy else "IDEAL (AerSimulator)"
    print(f"\nRunning Select-K QAOA sweep [{mode_label}]: p={p_values}, {n_seeds} seeds, max_iter={max_iter}, n_starts={n_starts}...")
    summary_df, raw_runs = run_select_k_sweep(
        problem=problem,
        K=CARDINALITY,
        max_weight=MAX_WEIGHT,
        p_values=p_values,
        seeds=seeds,
        energy_stats=energy_stats,
        best_bitstring=baselines["brute_force"]["bitstring"],
        best_utility=baselines["brute_force"]["utility"],
        shots=shots,
        max_iter=max_iter,
        n_starts=n_starts,
        noisy=noisy,
    )

    suffix = "_noisy" if noisy else ""
    csv_path = RESULTS / f"selection_benchmark{suffix}.csv"
    summary_df.to_csv(csv_path, index=False, float_format="%.6f")

    plot_path = RESULTS / f"comparison_plot{suffix}.png"
    save_benchmark_plot(summary_df, baselines, plot_path)

    md_path = RESULTS / f"benchmark_summary{suffix}.md"
    write_summary_markdown(summary_df, baselines, legacy, md_path)

    json_payload = {
        "config": {
            "n_assets": problem.n_assets,
            "assets": problem.assets,
            "cardinality_K": CARDINALITY,
            "max_weight": MAX_WEIGHT,
            "risk_aversion": RISK_AVERSION,
            "p_values": p_values,
            "seeds": seeds,
            "shots": shots,
            "max_iter": max_iter,
            "n_starts": n_starts,
            "noisy": noisy,
        },
        "energy_stats": energy_stats,
        "baselines": {
            "continuous": {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in baselines["continuous"].items()
            },
            "brute_force": {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in baselines["brute_force"].items()
                if k not in ("all_utilities", "all_sharpes")
            },
            "random_feasible": baselines["random_feasible"],
        },
        "legacy_audit": {
            "standard_qaoa": {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in legacy["standard_qaoa"].items()
            },
            "improved_qaoa_legacy": {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in legacy["improved_qaoa_legacy"].items()
            },
        },
        "select_k_summary": summary_df.to_dict(orient="records"),
        "select_k_runs": raw_runs,
    }
    json_path = EXP_RESULTS / f"selection_benchmark_results{suffix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    print_console_table(summary_df, baselines, legacy)
    print(f"Saved CSV : {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved Plot: {plot_path}")
    print(f"Saved MD  : {md_path}")


if __name__ == "__main__":
    main()
