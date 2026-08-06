"""
Quantum Visualization
=====================
Plotting utilities for QAOA convergence, energy landscapes, and bitstring distributions.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_qaoa_convergence(
    energy_history: list[float],
    save_path: str | None = None,
) -> plt.Figure:
    """Plot QAOA energy expectation value vs. optimizer iteration."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(energy_history, color="#7c4dff", linewidth=2)
    ax.axhline(min(energy_history), color="#00e676", linestyle="--", linewidth=1.5,
               label=f"Best energy: {min(energy_history):.4f}")
    ax.set_xlabel("Optimizer Iteration")
    ax.set_ylabel("⟨H_C⟩ (Ising Energy)")
    ax.set_title("QAOA Convergence — Energy vs. Iteration")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_bitstring_distribution(
    counts: dict[str, int],
    top_k: int = 10,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot the top-k most frequent measurement bitstrings from QAOA sampling."""
    total = sum(counts.values())
    sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_k]
    bitstrings = [b for b, _ in sorted_counts]
    probs = [c / total for _, c in sorted_counts]

    fig, ax = plt.subplots(figsize=(max(8, top_k * 0.8), 5))
    bars = ax.bar(range(len(bitstrings)), probs, color="#00d4ff", edgecolor="white")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xticks(range(len(bitstrings)))
    ax.set_xticklabels(bitstrings, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Bitstring")
    ax.set_ylabel("Probability")
    ax.set_title(f"QAOA Measurement Distribution — Top {top_k} Bitstrings")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_energy_landscape(
    gamma_range: np.ndarray,
    beta_range: np.ndarray,
    energies: np.ndarray,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot the QAOA energy landscape as a 2D contour plot (valid for p=1)."""
    fig, ax = plt.subplots(figsize=(9, 7))
    cf = ax.contourf(gamma_range, beta_range, energies, levels=40, cmap="RdBu_r")
    plt.colorbar(cf, ax=ax, label="⟨H_C⟩")

    # Mark the minimum
    min_idx = np.unravel_index(np.argmin(energies), energies.shape)
    ax.scatter(
        gamma_range[min_idx[1]], beta_range[min_idx[0]],
        marker="*", s=300, color="gold", zorder=5, label="Minimum",
    )
    ax.set_xlabel("γ (Cost Unitary Angle)")
    ax.set_ylabel("β (Mixer Unitary Angle)")
    ax.set_title("QAOA Energy Landscape (p=1)")
    ax.legend()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_circuit_diagram(
    circuit,
    save_path: str | None = None,
) -> plt.Figure:
    """Render a Qiskit circuit diagram as a matplotlib figure."""
    fig = circuit.draw(output="mpl", fold=-1)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
