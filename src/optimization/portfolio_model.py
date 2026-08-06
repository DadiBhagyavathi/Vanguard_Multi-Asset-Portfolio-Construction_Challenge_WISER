"""
Portfolio Model
===============
Core data structures for portfolio optimization inputs and outputs.
Shared data contract between classical and quantum optimization modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PortfolioInput:
    """
    Inputs required to define a portfolio optimization problem.

    Attributes:
        assets: List of asset ticker symbols.
        expected_returns: Expected return vector μ of shape (N,).
        covariance_matrix: Covariance matrix Σ of shape (N, N).
        risk_aversion: Risk-return trade-off parameter λ.
    """

    assets: list[str]
    expected_returns: np.ndarray
    covariance_matrix: np.ndarray
    risk_aversion: float = 0.5

    @property
    def n_assets(self) -> int:
        return len(self.assets)

    def validate(self) -> None:
        """Validate weight-related constraints on the input data."""
        n = self.n_assets
        if self.expected_returns.shape != (n,):
            raise ValueError(f"expected_returns shape {self.expected_returns.shape} != ({n},)")
        if self.covariance_matrix.shape != (n, n):
            raise ValueError(f"covariance_matrix shape {self.covariance_matrix.shape} != ({n},{n})")
        if self.risk_aversion <= 0:
            raise ValueError(f"risk_aversion must be positive, got {self.risk_aversion}")


@dataclass
class PortfolioSolution:
    """
    Output of a portfolio optimization run.

    Attributes:
        assets: Asset ticker symbols.
        weights: Optimal weight vector of shape (N,).
        expected_return: Portfolio expected return.
        volatility: Portfolio standard deviation.
        sharpe_ratio: Risk-adjusted return metric.
        solver: Name of the solver that produced this solution.
        metadata: Additional solver-specific information.
    """

    assets: list[str]
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe_ratio: float
    solver: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize solution to a JSON-compatible dictionary."""
        return {
            "solver": self.solver,
            "assets": self.assets,
            "weights": self.weights.tolist(),
            "metrics": {
                "expected_return": round(float(self.expected_return), 6),
                "volatility": round(float(self.volatility), 6),
                "sharpe_ratio": round(float(self.sharpe_ratio), 6),
                "n_assets_selected": int(np.sum(self.weights > 0.01)),
            },
            "metadata": {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in self.metadata.items()
            },
        }

    def __repr__(self) -> str:
        lines = [
            f"PortfolioSolution(solver={self.solver!r})",
            f"  Return:  {self.expected_return:.2%}",
            f"  Vol:     {self.volatility:.2%}",
            f"  Sharpe:  {self.sharpe_ratio:.4f}",
            "  Weights:",
        ]
        order = np.argsort(self.weights)[::-1]
        for i in order:
            if self.weights[i] > 0.001:
                bar = "█" * int(self.weights[i] * 30)
                lines.append(f"    {self.assets[i]:6s}  {self.weights[i]:.1%}  {bar}")
        return "\n".join(lines)
