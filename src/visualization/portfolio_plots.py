"""
Portfolio Visualization
=======================
Plotting utilities for classical and quantum portfolio optimization results.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.optimization.portfolio_model import PortfolioSolution


def plot_efficient_frontier(
    solutions: list[PortfolioSolution],
    highlight: PortfolioSolution | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot the efficient frontier from a sweep of portfolio solutions."""
    vols = [s.volatility for s in solutions]
    rets = [s.expected_return for s in solutions]
    sharpes = [s.sharpe_ratio for s in solutions]

    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(
        [v * 100 for v in vols],
        [r * 100 for r in rets],
        c=sharpes, cmap="viridis", s=20, zorder=3,
    )
    plt.colorbar(sc, ax=ax, label="Sharpe Ratio")

    if highlight:
        ax.scatter(
            highlight.volatility * 100, highlight.expected_return * 100,
            marker="*", s=300, color="gold", zorder=5, label="Selected Portfolio",
        )
        ax.legend()

    ax.set_xlabel("Annualised Volatility (%)")
    ax.set_ylabel("Annualised Expected Return (%)")
    ax.set_title("Efficient Frontier — Mean-Variance Optimization")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_portfolio_weights(
    solution: PortfolioSolution,
    title: str = "Portfolio Weights",
    save_path: str | None = None,
) -> plt.Figure:
    """Plot asset weights as a horizontal bar chart."""
    assets = solution.assets
    weights = solution.weights
    order = np.argsort(weights)

    fig, ax = plt.subplots(figsize=(8, max(4, len(assets) * 0.5)))
    colors = ["#2196F3" if w > 0.001 else "#BDBDBD" for w in weights[order]]
    bars = ax.barh([assets[i] for i in order], weights[order] * 100, color=colors)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xlabel("Portfolio Weight (%)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_correlation_matrix(
    covariance_matrix: np.ndarray,
    asset_names: list[str],
    save_path: str | None = None,
) -> plt.Figure:
    """Plot the asset correlation matrix as a heatmap."""
    vols = np.sqrt(np.diag(covariance_matrix))
    corr = covariance_matrix / np.outer(vols, vols)
    corr = np.clip(corr, -1.0, 1.0)

    fig, ax = plt.subplots(figsize=(max(6, len(asset_names)), max(5, len(asset_names) - 1)))
    sns.heatmap(
        corr, ax=ax, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        xticklabels=asset_names, yticklabels=asset_names,
        annot=True, fmt=".2f", annot_kws={"size": 9},
        linewidths=0.5,
    )
    ax.set_title("Asset Correlation Matrix")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_return_distribution(
    weights: np.ndarray,
    covariance_matrix: np.ndarray,
    expected_returns: np.ndarray,
    n_samples: int = 10000,
    seed: int = 42,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot simulated portfolio return distribution."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(covariance_matrix)
    z = rng.standard_normal((n_samples, len(weights)))
    sim_returns = z @ L.T + expected_returns
    port_returns = sim_returns @ weights

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(port_returns * 100, bins=60, color="#2196F3", edgecolor="white", alpha=0.8)
    ax.axvline(float(expected_returns @ weights) * 100, color="gold", linewidth=2, label="Expected Return")
    ax.set_xlabel("Portfolio Return (%)")
    ax.set_ylabel("Frequency")
    ax.set_title("Simulated Portfolio Return Distribution")
    ax.legend()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_quantum_vs_classical(
    classical: PortfolioSolution,
    qaoa: PortfolioSolution,
    improved: PortfolioSolution | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Side-by-side comparison chart of solver metrics."""
    solvers = [classical, qaoa]
    names = [classical.solver, qaoa.solver]
    if improved:
        solvers.append(improved)
        names.append(improved.solver)

    metrics = ["expected_return", "volatility", "sharpe_ratio"]
    labels = ["Expected Return", "Volatility", "Sharpe Ratio"]
    colors = ["#00d4ff", "#7c4dff", "#00e676"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, metric, label in zip(axes, metrics, labels):
        vals = [getattr(s, metric) for s in solvers]
        if metric in ("expected_return", "volatility"):
            vals = [v * 100 for v in vals]
            label += " (%)"
        bars = ax.bar(names, vals, color=colors[:len(solvers)])
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set_title(label)
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("Quantum vs Classical Portfolio Optimization", fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
