"""
API Schemas — Portfolio Co-Pilot
=================================
Pydantic v2 request/response models for all FastAPI endpoints.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

VALID_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "JPM",
    "SPY", "GLD", "TLT", "VNQ", "USO",
]


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class OptimizeRequest(BaseModel):
    """Shared fields for all optimization requests."""
    assets: list[str] = Field(
        default=["AAPL", "MSFT", "NVDA", "GOOGL", "JPM"],
        min_length=2,
        description="Asset tickers to include",
    )
    risk_aversion: float = Field(
        default=0.5,
        ge=0.01,
        le=10.0,
        description="Risk-aversion lambda (higher = more conservative)",
    )
    max_weight: float = Field(
        default=0.40,
        gt=0.0,
        le=1.0,
        description="Maximum allocation per asset (0–1)",
    )
    budget: float = Field(
        default=100_000.0,
        gt=0.0,
        description="Total investment budget in USD",
    )
    transaction_cost: float = Field(
        default=0.001,
        ge=0.0,
        le=0.05,
        description="Per-trade transaction cost fraction",
    )

    @field_validator("assets")
    @classmethod
    def validate_assets(cls, v: list[str]) -> list[str]:
        upper = [a.upper() for a in v]
        invalid = [a for a in upper if a not in VALID_TICKERS]
        if invalid:
            raise ValueError(f"Unknown tickers: {invalid}. Valid: {VALID_TICKERS}")
        if len(set(upper)) != len(upper):
            raise ValueError("Duplicate tickers are not allowed")
        return upper


class ClassicalOptimizeRequest(OptimizeRequest):
    """Request body for classical MVO optimization."""
    solver: str = Field(
        default="mean_variance",
        description="Solver type: 'mean_variance' or 'max_sharpe'",
    )

    @field_validator("solver")
    @classmethod
    def validate_solver(cls, v: str) -> str:
        allowed = {"mean_variance", "max_sharpe"}
        if v not in allowed:
            raise ValueError(f"solver must be one of {allowed}")
        return v


class QAOAOptimizeRequest(OptimizeRequest):
    """Request body for standard QAOA optimization."""
    p_layers: int = Field(default=1, ge=1, le=5, description="QAOA circuit depth")
    shots: int = Field(default=256, ge=64, le=4096, description="Measurement shots")
    max_iter: int = Field(default=80, ge=10, le=500, description="COBYLA max iterations")
    cardinality: int = Field(default=3, ge=1, description="Assets to select (K)")
    n_bits: int = Field(default=2, ge=1, le=4, description="Bits per weight")

    @model_validator(mode="after")
    def cardinality_le_assets(self) -> "QAOAOptimizeRequest":
        if self.cardinality > len(self.assets):
            raise ValueError("cardinality cannot exceed number of assets")
        return self


class ImprovedQAOAOptimizeRequest(QAOAOptimizeRequest):
    """Request body for improved hybrid QAOA optimization."""
    n_starts: int = Field(default=3, ge=1, le=10, description="Multi-start count")
    use_warm_start: bool = Field(default=True)
    use_adaptive_penalties: bool = Field(default=True)
    use_repair: bool = Field(default=True)


class CompareRequest(BaseModel):
    """Run all three solvers and compare results."""
    assets: list[str] = Field(
        default=["AAPL", "MSFT", "NVDA", "GOOGL", "JPM"],
        min_length=2,
    )
    risk_aversion: float = Field(default=0.5, ge=0.01, le=10.0)
    max_weight: float = Field(default=0.40, gt=0.0, le=1.0)
    budget: float = Field(default=100_000.0, gt=0.0)

    @field_validator("assets")
    @classmethod
    def validate_assets(cls, v: list[str]) -> list[str]:
        upper = [a.upper() for a in v]
        invalid = [a for a in upper if a not in VALID_TICKERS]
        if invalid:
            raise ValueError(f"Unknown tickers: {invalid}")
        return upper


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class AllocationItem(BaseModel):
    asset: str
    weight: float
    amount_usd: float
    expected_return: float
    volatility: float


class PortfolioMetrics(BaseModel):
    expected_return: float
    volatility: float
    sharpe_ratio: float
    diversification_ratio: float
    max_weight: float
    n_assets_selected: int


class OptimizeResponse(BaseModel):
    solver: str
    status: str
    allocations: list[AllocationItem]
    metrics: PortfolioMetrics
    runtime_seconds: float
    explanation: str
    metadata: dict[str, Any] = {}


class CompareResponse(BaseModel):
    classical: OptimizeResponse
    qaoa: OptimizeResponse
    improved_qaoa: OptimizeResponse
    summary: dict[str, Any]


class EfficientFrontierPoint(BaseModel):
    risk_aversion: float
    expected_return: float
    volatility: float
    sharpe_ratio: float
    weights: dict[str, float]


class EfficientFrontierResponse(BaseModel):
    points: list[EfficientFrontierPoint]
    assets: list[str]


class CorrelationResponse(BaseModel):
    assets: list[str]
    matrix: list[list[float]]


class AssetsResponse(BaseModel):
    assets: list[dict[str, str]]


class HealthResponse(BaseModel):
    status: str
    version: str
    solvers_available: list[str]
