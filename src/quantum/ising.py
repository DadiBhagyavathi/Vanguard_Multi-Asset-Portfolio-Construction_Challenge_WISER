"""
Ising Hamiltonian Formulation — Phase 6
========================================
Converts a QUBO matrix Q into an equivalent Ising Hamiltonian via the
standard variable substitution:

    x_i = (1 − s_i) / 2,   s_i ∈ {−1, +1}

The resulting Ising Hamiltonian is:

    H(s) = Σ_{i<j} J_{ij} s_i s_j  +  Σ_i h_i s_i  +  offset

where:
    J_{ij}  — coupling strength between spins i and j  (off-diagonal)
    h_i     — local magnetic field acting on spin i    (linear bias)
    offset  — constant energy shift (irrelevant to optimisation)

This form is the direct input to QAOA circuit construction (Phase 7)
and is compatible with quantum annealing hardware (D-Wave).

Derivation summary
------------------
Starting from  E_QUBO = x^T Q x  and substituting  x_i = (1 − s_i)/2:

Diagonal terms:  Q_{ii} x_i = Q_{ii}(1 − s_i)/2

Off-diagonal terms (symmetric Q, coefficient per ordered pair = Q_{ij}):
    Q_{ij} x_i x_j = Q_{ij}(1 − s_i)(1 − s_j)/4

Summing over all i≠j (both ordered pairs) and collecting:

    J_{ij}  = Q_{ij} / 2          (i ≠ j, using symmetrised Q)
    h_i     = −Σ_j Q_{ij} / 2    (negative row sum, scaled by 1/2)
    offset  = Σ_i Q_{ii}/2  +  Σ_{i<j} Q_{ij}/2

See docs/Ising_Formulation.md for the full step-by-step derivation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe on all platforms

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import seaborn as sns


# ---------------------------------------------------------------------------
# IsingModel dataclass
# ---------------------------------------------------------------------------

@dataclass
class IsingModel:
    """
    Ising Hamiltonian representation produced by QUBO → Ising conversion.

    Attributes
    ----------
    h : ndarray of shape (N,)
        Local field (linear bias) coefficients.  h_i biases spin i toward
        s_i = −1 (h_i > 0) or s_i = +1 (h_i < 0).
    J : ndarray of shape (N, N)
        Coupling matrix.  Only the upper triangle (i < j) is meaningful;
        the matrix is stored symmetrically for convenience.
        J_{ij} > 0 → anti-ferromagnetic (spins prefer opposite signs).
        J_{ij} < 0 → ferromagnetic (spins prefer same sign).
    offset : float
        Constant energy term from the QUBO → Ising substitution.
        Does not affect which spin configuration minimises H.
    n_spins : int
        Total number of spins N = n_assets × n_bits.
    metadata : dict
        Provenance information (source QUBO shape, conversion timestamp, …).
    """

    h: np.ndarray
    J: np.ndarray
    offset: float
    n_spins: int
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> dict[str, object]:
        """
        Run sanity checks on the Ising model.

        Returns
        -------
        dict with keys:
            h_finite, J_finite, J_symmetric, dimensions_consistent,
            J_diagonal_zero, passed
        """
        h_finite   = bool(np.isfinite(self.h).all())
        J_finite   = bool(np.isfinite(self.J).all())
        J_sym      = bool(np.allclose(self.J, self.J.T, atol=1e-8))
        dims_ok    = (
            self.h.shape == (self.n_spins,)
            and self.J.shape == (self.n_spins, self.n_spins)
        )
        J_diag_zero = bool(np.allclose(np.diag(self.J), 0.0, atol=1e-10))

        passed = h_finite and J_finite and J_sym and dims_ok and J_diag_zero

        return {
            "h_finite":            h_finite,
            "J_finite":            J_finite,
            "J_symmetric":         J_sym,
            "dimensions_consistent": dims_ok,
            "J_diagonal_zero":     J_diag_zero,
            "passed":              passed,
        }

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """
        Return a human-readable summary string of the Ising model.

        Returns
        -------
        str
        """
        report = self.validate()
        n_couplings = int(np.count_nonzero(
            np.triu(self.J, k=1)
        ))
        lines = [
            "=" * 54,
            "  ISING MODEL SUMMARY — Phase 6",
            "=" * 54,
            f"  Spins (N)          : {self.n_spins}",
            f"  Non-zero couplings : {n_couplings}",
            f"  Energy offset      : {self.offset:+.6f}",
            "-" * 54,
            f"  h  min / max       : {self.h.min():+.6f} / {self.h.max():+.6f}",
            f"  J  min / max       : {self.J.min():+.6f} / {self.J.max():+.6f}",
            f"  ||h||_2            : {np.linalg.norm(self.h):.6f}",
            f"  ||J||_F            : {np.linalg.norm(self.J, 'fro'):.6f}",
            "-" * 54,
            f"  h finite           : {report['h_finite']}",
            f"  J finite           : {report['J_finite']}",
            f"  J symmetric        : {report['J_symmetric']}",
            f"  J diagonal zero    : {report['J_diagonal_zero']}",
            f"  Validation passed  : {report['passed']}",
            "=" * 54,
        ]
        if self.metadata:
            lines.insert(-1, f"  Metadata           : {self.metadata}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, directory: str | Path) -> None:
        """
        Save the Ising model to a directory.

        Writes three files:
            ising_h.npy      — local field vector
            ising_J.npy      — coupling matrix
            ising_meta.json  — offset, n_spins, metadata

        Parameters
        ----------
        directory : str or Path
            Target directory (created if it does not exist).
        """
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "ising_h.npy", self.h)
        np.save(out / "ising_J.npy", self.J)
        meta = {
            "offset":   self.offset,
            "n_spins":  self.n_spins,
            "metadata": self.metadata,
        }
        with open(out / "ising_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, directory: str | Path) -> "IsingModel":
        """
        Load an IsingModel previously saved with save().

        Parameters
        ----------
        directory : str or Path

        Returns
        -------
        IsingModel
        """
        src = Path(directory)
        h = np.load(src / "ising_h.npy")
        J = np.load(src / "ising_J.npy")
        with open(src / "ising_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        return cls(
            h=h,
            J=J,
            offset=float(meta["offset"]),
            n_spins=int(meta["n_spins"]),
            metadata=meta.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# QUBO → Ising conversion
# ---------------------------------------------------------------------------

def qubo_to_ising(Q: np.ndarray) -> IsingModel:
    """
    Convert a symmetric QUBO matrix Q into Ising parameters (J, h, offset).

    Mathematical derivation
    -----------------------
    QUBO energy:  E = x^T Q x  =  Σ_i Q_{ii} x_i  +  Σ_{i<j} 2 Q_{ij} x_i x_j

    Substitution:  x_i = (1 − s_i) / 2,  s_i ∈ {−1, +1}

    After substitution and collecting spin terms:

        J_{ij} = Q_{ij} / 2          for i ≠ j  (using upper-triangle of Q)
        h_i    = Σ_j Q_{ij} / 2      (row sum of Q, scaled)
        offset = Σ_i Q_{ii} / 4  +  Σ_{i<j} Q_{ij} / 2

    Note: Q is assumed symmetric so Q_{ij} = Q_{ji}.  The factor of 1/2
    on J (not 1/4) arises because the symmetrised QUBO stores each
    off-diagonal pair once in each triangle.

    Full derivation:
        x_i = (1 - s_i)/2

        Diagonal:  Q_{ii} x_i = Q_{ii}(1-s_i)/2
                              = Q_{ii}/2  −  Q_{ii}/2 · s_i

        Off-diagonal (symmetric Q, sum over all ordered pairs i≠j):
            Σ_{i≠j} Q_{ij} x_i x_j
            = Σ_{i≠j} Q_{ij}(1-s_i)(1-s_j)/4
            = Σ_{i≠j} Q_{ij}/4 · (1 − s_i − s_j + s_i s_j)

        Collecting s_i s_j terms (i≠j, both ordered pairs contribute):
            Σ_{i≠j} Q_{ij}/4 · s_i s_j
            = Σ_{i<j} Q_{ij}/2 · s_i s_j   (symmetry: Q_{ij}=Q_{ji})
            → J_{ij} = Q_{ij}/2

        Collecting s_i terms:
            −Q_{ii}/2 · s_i  −  Σ_{j≠i} Q_{ij}/4 · s_i  (×2 for both ordered pairs)
            = −Q_{ii}/2 · s_i  −  Σ_{j≠i} Q_{ij}/2 · s_i
            = −Σ_j Q_{ij}/2 · s_i
            → h_i = −row_sum_i / 2

        Constant terms:
            Σ_i Q_{ii}/2  +  Σ_{i≠j} Q_{ij}/4
            = Σ_i Q_{ii}/2  +  Σ_{i<j} Q_{ij}/2

    Parameters
    ----------
    Q : ndarray of shape (N, N)
        Symmetric QUBO matrix.

    Returns
    -------
    IsingModel

    Raises
    ------
    ValueError — if Q is not square, not finite, or not symmetric
    """
    _validate_qubo(Q)

    N = Q.shape[0]

    # Enforce exact symmetry (numerical safety after CSV round-trips)
    Q_sym = 0.5 * (Q + Q.T)

    # --- Coupling matrix J (off-diagonal only) ---
    # J_{ij} = Q_{ij} / 2  for i ≠ j
    J = Q_sym / 2.0
    np.fill_diagonal(J, 0.0)   # diagonal has no meaning in Ising

    # --- Local fields h ---
    # h_i = −row_sum_i / 2
    row_sums = Q_sym.sum(axis=1)          # Σ_j Q_{ij}
    h = -row_sums / 2.0

    # --- Constant offset ---
    # offset = Σ_i Q_{ii}/2 + Σ_{i<j} Q_{ij}/2
    diag      = np.diag(Q_sym)
    upper_sum = np.triu(Q_sym, k=1).sum()
    offset    = float(diag.sum() / 2.0 + upper_sum / 2.0)

    return IsingModel(
        h=h,
        J=J,
        offset=offset,
        n_spins=N,
        metadata={"source_qubo_shape": list(Q.shape)},
    )


def ising_to_qubo(model: IsingModel) -> np.ndarray:
    """
    Inverse conversion: Ising (J, h, offset) → QUBO matrix Q.

    Uses the inverse substitution  s_i = 1 − 2 x_i:

        J_{ij} s_i s_j = J_{ij}(1 − 2x_i)(1 − 2x_j)
                       = J_{ij}(1 − 2x_i − 2x_j + 4 x_i x_j)

        h_i s_i = h_i(1 − 2x_i)

    Collecting QUBO terms:
        Q_{ij} = 2 J_{ij}                    for i ≠ j  (since J = Q/2)
        Q_{ii} = −2 h_i − Σ_{j≠i} Q_{ij}   (diagonal)
               = −2 h_i − 2 Σ_{j≠i} J_{ij}

    Parameters
    ----------
    model : IsingModel

    Returns
    -------
    ndarray of shape (N, N) — symmetric QUBO matrix
    """
    if not isinstance(model, IsingModel):
        raise TypeError(f"model must be IsingModel, got {type(model)}")

    N = model.n_spins
    J = model.J
    h = model.h

    Q = 2.0 * J                                    # off-diagonal terms (J = Q/2)
    row_sums_J = J.sum(axis=1)                     # Σ_{j≠i} J_{ij}
    diag_Q = -2.0 * h - 2.0 * row_sums_J          # diagonal terms
    np.fill_diagonal(Q, diag_Q)

    # Enforce exact symmetry
    Q = 0.5 * (Q + Q.T)
    return Q


# ---------------------------------------------------------------------------
# Energy evaluation
# ---------------------------------------------------------------------------

def ising_energy(model: IsingModel, spins: np.ndarray) -> float:
    """
    Evaluate the Ising Hamiltonian energy for a given spin configuration.

        H(s) = Σ_{i<j} J_{ij} s_i s_j  +  Σ_i h_i s_i  +  offset

    Parameters
    ----------
    model  : IsingModel
    spins  : ndarray of shape (N,) with values in {−1, +1}

    Returns
    -------
    float — scalar Hamiltonian energy

    Raises
    ------
    ValueError — if spins has wrong shape or invalid values
    """
    _validate_spins(spins, model.n_spins)

    coupling_energy = 0.5 * float(spins @ model.J @ spins)   # Σ_{i<j} J_{ij} s_i s_j
    field_energy    = float(model.h @ spins)                  # Σ_i h_i s_i
    return coupling_energy + field_energy + model.offset


def energy_from_qubo_spins(Q: np.ndarray, spins: np.ndarray) -> float:
    """
    Compute Ising energy directly from Q and a spin vector (no IsingModel needed).

    Convenience wrapper: converts Q → IsingModel, then evaluates energy.

    Parameters
    ----------
    Q     : ndarray (N, N) — QUBO matrix
    spins : ndarray (N,)   — spin vector ∈ {−1, +1}^N

    Returns
    -------
    float
    """
    model = qubo_to_ising(Q)
    return ising_energy(model, spins)


def sample_ising_energy(
    model: IsingModel,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """
    Sample random spin configurations and evaluate their Ising energies.

    Parameters
    ----------
    model     : IsingModel
    n_samples : int
    seed      : int

    Returns
    -------
    dict with keys:
        min_energy, max_energy, mean_energy,
        best_spins, best_energy
    """
    rng = np.random.default_rng(seed)
    N   = model.n_spins

    # Random ±1 spin configurations
    samples  = rng.choice([-1, 1], size=(n_samples, N)).astype(float)
    energies = np.array([ising_energy(model, s) for s in samples])

    best_idx = int(np.argmin(energies))
    return {
        "min_energy":  float(energies.min()),
        "max_energy":  float(energies.max()),
        "mean_energy": float(energies.mean()),
        "best_spins":  samples[best_idx],
        "best_energy": float(energies[best_idx]),
    }


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_qubo(Q: np.ndarray) -> None:
    """Raise informative exceptions for invalid QUBO input."""
    if not isinstance(Q, np.ndarray):
        raise TypeError(f"Q must be a numpy ndarray, got {type(Q)}")
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError(f"Q must be a square 2D matrix, got shape {Q.shape}")
    if not np.isfinite(Q).all():
        raise ValueError("Q contains NaN or Inf values")
    if not np.allclose(Q, Q.T, atol=1e-6):
        raise ValueError("Q must be symmetric (|Q - Q^T| > 1e-6 detected)")


def _validate_spins(spins: np.ndarray, n_spins: int) -> None:
    """Raise informative exceptions for invalid spin vector."""
    if not isinstance(spins, np.ndarray):
        raise TypeError(f"spins must be a numpy ndarray, got {type(spins)}")
    if spins.shape != (n_spins,):
        raise ValueError(
            f"spins shape {spins.shape} != ({n_spins},) expected for this model"
        )
    if not np.all(np.isin(spins, [-1, 1])):
        raise ValueError("spins must contain only values in {-1, +1}")


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_coupling_heatmap(
    model: IsingModel,
    labels: list[str] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Generate a heatmap of the Ising coupling matrix J.

    Parameters
    ----------
    model     : IsingModel
    labels    : list of spin labels (e.g. ['AAPL_b0', …])
    save_path : file path to save the figure (PNG)

    Returns
    -------
    matplotlib Figure
    """
    N = model.n_spins
    tick_labels = labels if labels else [str(i) for i in range(N)]

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        model.J,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        linewidths=0.0,
        cbar_kws={"label": "J coupling strength", "shrink": 0.75},
    )
    ax.set_title(
        f"Ising Coupling Matrix J  —  {N} Spins\n"
        f"||J||_F = {np.linalg.norm(model.J, 'fro'):.4f}   "
        f"offset = {model.offset:+.4f}",
        fontsize=13,
        pad=14,
    )
    ax.tick_params(axis="x", rotation=90, labelsize=6.5)
    ax.tick_params(axis="y", rotation=0,  labelsize=6.5)
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_interaction_graph(
    model: IsingModel,
    labels: list[str] | None = None,
    threshold: float = 0.01,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Generate a NetworkX interaction graph of the Ising model.

    Nodes represent spins; edges represent non-negligible couplings J_{ij}.
    Node colour encodes the local field h_i.
    Edge width and colour encode coupling strength J_{ij}.

    Parameters
    ----------
    model     : IsingModel
    labels    : list of spin labels
    threshold : float — minimum |J_{ij}| to draw an edge
    save_path : file path to save the figure (PNG)

    Returns
    -------
    matplotlib Figure
    """
    N = model.n_spins
    node_labels = labels if labels else [str(i) for i in range(N)]

    G = nx.Graph()
    G.add_nodes_from(range(N))

    # Add edges for significant couplings (upper triangle only)
    for i in range(N):
        for j in range(i + 1, N):
            w = float(model.J[i, j])
            if abs(w) >= threshold:
                G.add_edge(i, j, weight=w)

    fig, ax = plt.subplots(figsize=(16, 14))

    # Layout: spring layout with fixed seed for reproducibility
    pos = nx.spring_layout(G, seed=42, k=2.5 / max(N ** 0.5, 1))

    # Node colours from h values (normalised)
    h_vals  = model.h
    h_norm  = (h_vals - h_vals.min()) / (h_vals.ptp() + 1e-12)
    node_colors = plt.cm.coolwarm(h_norm)

    # Edge colours and widths from J values
    edges      = list(G.edges(data="weight"))
    edge_weights = np.array([d for _, _, d in edges]) if edges else np.array([])
    if len(edge_weights) > 0:
        max_abs = max(abs(edge_weights).max(), 1e-12)
        edge_widths = 0.5 + 3.0 * np.abs(edge_weights) / max_abs
        edge_colors = ["#d73027" if w > 0 else "#4575b4" for _, _, w in edges]
    else:
        edge_widths = []
        edge_colors = []

    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colors,
        node_size=max(80, 1200 // N),
        alpha=0.9,
    )
    if edges:
        nx.draw_networkx_edges(
            G, pos, ax=ax,
            edgelist=[(u, v) for u, v, _ in edges],
            width=edge_widths,
            edge_color=edge_colors,
            alpha=0.6,
        )

    label_map = {i: node_labels[i] for i in range(N)}
    nx.draw_networkx_labels(
        G, pos, labels=label_map, ax=ax,
        font_size=max(4, 9 - N // 10),
        font_weight="bold",
    )

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="#d73027", linewidth=2, label="J > 0 (anti-ferromagnetic)"),
        Line2D([0], [0], color="#4575b4", linewidth=2, label="J < 0 (ferromagnetic)"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=10)

    n_edges = G.number_of_edges()
    ax.set_title(
        f"Ising Interaction Graph  —  {N} Spins,  {n_edges} Couplings\n"
        f"(|J_{{ij}}| ≥ {threshold:.3f},  node colour = h_i field strength)",
        fontsize=13,
        pad=14,
    )
    ax.axis("off")
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_coefficient_distribution(
    model: IsingModel,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot the distribution of h (local fields) and J (couplings).

    Parameters
    ----------
    model     : IsingModel
    save_path : file path to save the figure (PNG)

    Returns
    -------
    matplotlib Figure
    """
    J_upper = model.J[np.triu_indices(model.n_spins, k=1)]
    J_nonzero = J_upper[J_upper != 0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # h distribution
    axes[0].hist(model.h, bins=30, color="#4575b4", edgecolor="white", alpha=0.85)
    axes[0].axvline(0, color="black", linewidth=1.0, linestyle="--")
    axes[0].set_title("Local Field Distribution  h_i", fontsize=12)
    axes[0].set_xlabel("h_i value")
    axes[0].set_ylabel("Count")
    axes[0].text(
        0.97, 0.95,
        f"mean={model.h.mean():+.4f}\nstd={model.h.std():.4f}",
        transform=axes[0].transAxes,
        ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
    )

    # J distribution
    if len(J_nonzero) > 0:
        axes[1].hist(J_nonzero, bins=30, color="#d73027", edgecolor="white", alpha=0.85)
        axes[1].axvline(0, color="black", linewidth=1.0, linestyle="--")
        axes[1].text(
            0.97, 0.95,
            f"mean={J_nonzero.mean():+.4f}\nstd={J_nonzero.std():.4f}\nn={len(J_nonzero)}",
            transform=axes[1].transAxes,
            ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
        )
    axes[1].set_title("Coupling Distribution  J_{ij}  (upper triangle, non-zero)", fontsize=12)
    axes[1].set_xlabel("J_{ij} value")
    axes[1].set_ylabel("Count")

    fig.suptitle("Ising Hamiltonian Coefficient Distributions", fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
