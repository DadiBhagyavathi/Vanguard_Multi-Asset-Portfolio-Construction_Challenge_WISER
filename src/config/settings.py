"""
Global application settings loaded from environment variables with sensible defaults.

Usage:
    from src.config.settings import settings
    print(settings.RISK_FREE_RATE)
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    # ── Data ──────────────────────────────────────────────────────────────────
    DEFAULT_ASSETS: list[str] = field(
        default_factory=lambda: ["AAPL", "MSFT", "NVDA", "GOOGL", "JPM"]
    )
    DATA_START_DATE: str = "2020-01-01"
    DATA_END_DATE: str = "2024-01-01"

    # ── Classical Optimization ────────────────────────────────────────────────
    RISK_FREE_RATE: float = 0.04          # Annual risk-free rate
    RISK_AVERSION: float = 0.5            # λ in mean-variance objective

    # ── QUBO / Ising ──────────────────────────────────────────────────────────
    PENALTY_BUDGET: float = 10.0          # Penalty coefficient A (budget constraint)
    PENALTY_CARDINALITY: float = 10.0     # Penalty coefficient B (cardinality constraint)
    DEFAULT_CARDINALITY: int = 3          # Default number of assets to select (K)

    # ── QAOA ──────────────────────────────────────────────────────────────────
    QAOA_P_LAYERS: int = 2                # Circuit depth (number of QAOA layers)
    QAOA_MAX_ITER: int = 200              # Classical optimizer max iterations
    QAOA_BACKEND: str = "aer_simulator"   # Qiskit backend name
    QAOA_SHOTS: int = 1024                # Measurement shots per circuit evaluation
    RANDOM_SEED: int = 42

    # ── Paths ─────────────────────────────────────────────────────────────────
    DATA_DIR: str = "datasets"
    RESULTS_DIR: str = "experiments/results"
    FIGURES_DIR: str = "paper/figures"


settings = Settings()
