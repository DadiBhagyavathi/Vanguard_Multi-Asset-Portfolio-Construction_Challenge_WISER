"""
Backend API Tests
=================
Tests for all FastAPI endpoints using httpx TestClient.

Run:
    pytest copilot/backend/tests/test_api.py -v
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pytest
from fastapi.testclient import TestClient
from copilot.backend.app import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "classical_mvo" in data["solvers_available"]


# ---------------------------------------------------------------------------
# Market Data
# ---------------------------------------------------------------------------

def test_get_assets():
    r = client.get("/api/v1/assets")
    assert r.status_code == 200
    data = r.json()
    assert "assets" in data
    assert len(data["assets"]) == 10
    tickers = [a["ticker"] for a in data["assets"]]
    assert "AAPL" in tickers
    assert "NVDA" in tickers


def test_get_market_data():
    r = client.get("/api/v1/market-data")
    assert r.status_code == 200
    data = r.json()
    assert "tickers" in data
    assert "expected_returns" in data
    assert "volatilities" in data
    assert "sharpe_ratios" in data
    assert len(data["tickers"]) == 10


def test_get_correlation():
    r = client.get("/api/v1/correlation", params={"assets": "AAPL,MSFT,NVDA"})
    assert r.status_code == 200
    data = r.json()
    assert data["assets"] == ["AAPL", "MSFT", "NVDA"]
    assert len(data["matrix"]) == 3
    # Diagonal should be 1.0
    for i in range(3):
        assert abs(data["matrix"][i][i] - 1.0) < 1e-4


def test_get_correlation_invalid_ticker():
    r = client.get("/api/v1/correlation", params={"assets": "AAPL,FAKE"})
    assert r.status_code == 400


def test_get_price_history():
    r = client.get("/api/v1/price-history", params={"assets": "AAPL,MSFT", "period": "1y"})
    assert r.status_code == 200
    data = r.json()
    assert "dates" in data
    assert "prices" in data
    assert "AAPL" in data["prices"]
    assert len(data["dates"]) == len(data["prices"]["AAPL"])


# ---------------------------------------------------------------------------
# Efficient Frontier
# ---------------------------------------------------------------------------

def test_efficient_frontier():
    r = client.get("/api/v1/efficient-frontier", params={"assets": "AAPL,MSFT,NVDA,GOOGL", "n_points": 10})
    assert r.status_code == 200
    data = r.json()
    assert "points" in data
    assert len(data["points"]) > 0
    pt = data["points"][0]
    assert "expected_return" in pt
    assert "volatility" in pt
    assert "sharpe_ratio" in pt


# ---------------------------------------------------------------------------
# Classical Optimization
# ---------------------------------------------------------------------------

def test_optimize_classical_basic():
    r = client.post("/api/v1/optimize/classical", json={
        "assets": ["AAPL", "MSFT", "NVDA"],
        "risk_aversion": 0.5,
        "max_weight": 0.5,
        "budget": 100000,
        "transaction_cost": 0.001,
        "solver": "mean_variance",
    })
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert data["solver"] == "Classical MVO"
    assert len(data["allocations"]) == 3
    total_weight = sum(a["weight"] for a in data["allocations"])
    assert abs(total_weight - 1.0) < 1e-4
    assert data["metrics"]["sharpe_ratio"] is not None
    assert data["metrics"]["expected_return"] > 0


def test_optimize_classical_all_assets():
    r = client.post("/api/v1/optimize/classical", json={
        "assets": ["AAPL", "MSFT", "NVDA", "GOOGL", "JPM"],
        "risk_aversion": 2.0,
        "max_weight": 0.40,
        "budget": 50000,
        "transaction_cost": 0.001,
        "solver": "mean_variance",
    })
    assert r.status_code == 200
    data = r.json()
    assert data["metrics"]["max_weight"] <= 0.401  # allow tiny float error


def test_optimize_classical_invalid_ticker():
    r = client.post("/api/v1/optimize/classical", json={
        "assets": ["AAPL", "FAKE"],
        "risk_aversion": 0.5,
        "max_weight": 0.5,
        "budget": 100000,
        "transaction_cost": 0.001,
        "solver": "mean_variance",
    })
    assert r.status_code == 422  # Pydantic validation error


def test_optimize_classical_too_few_assets():
    r = client.post("/api/v1/optimize/classical", json={
        "assets": ["AAPL"],
        "risk_aversion": 0.5,
        "max_weight": 0.5,
        "budget": 100000,
        "transaction_cost": 0.001,
        "solver": "mean_variance",
    })
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# QAOA Optimization
# ---------------------------------------------------------------------------

def test_optimize_qaoa_basic():
    r = client.post("/api/v1/optimize/qaoa", json={
        "assets": ["AAPL", "MSFT", "NVDA"],
        "risk_aversion": 0.5,
        "max_weight": 0.5,
        "budget": 100000,
        "transaction_cost": 0.001,
        "solver": "mean_variance",
        "p_layers": 1,
        "shots": 128,
        "max_iter": 20,
        "cardinality": 2,
        "n_bits": 2,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert data["solver"] == "QAOA"
    assert len(data["allocations"]) == 3


# ---------------------------------------------------------------------------
# Improved QAOA Optimization
# ---------------------------------------------------------------------------

def test_optimize_improved_qaoa_basic():
    r = client.post("/api/v1/optimize/improved-qaoa", json={
        "assets": ["AAPL", "MSFT", "NVDA"],
        "risk_aversion": 0.5,
        "max_weight": 0.5,
        "budget": 100000,
        "transaction_cost": 0.001,
        "solver": "mean_variance",
        "p_layers": 1,
        "shots": 128,
        "max_iter": 20,
        "cardinality": 2,
        "n_bits": 2,
        "n_starts": 2,
        "use_warm_start": True,
        "use_adaptive_penalties": True,
        "use_repair": True,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert data["solver"] == "ImprovedQAOA"


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def test_compare_solvers():
    r = client.post("/api/v1/compare", json={
        "assets": ["AAPL", "MSFT", "NVDA"],
        "risk_aversion": 0.5,
        "max_weight": 0.5,
        "budget": 100000,
    })
    assert r.status_code == 200
    data = r.json()
    assert "classical" in data
    assert "qaoa" in data
    assert "improved_qaoa" in data
    assert "summary" in data
    assert "best_solver" in data["summary"]
    assert data["summary"]["best_solver"] in ["Classical MVO", "QAOA", "Improved QAOA"]


# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------

def test_explain_classical():
    r = client.get("/api/v1/explain/classical")
    assert r.status_code == 200
    data = r.json()
    assert "name" in data
    assert "strengths" in data
    assert "limitations" in data
    assert "math" in data


def test_explain_qaoa():
    r = client.get("/api/v1/explain/qaoa")
    assert r.status_code == 200


def test_explain_improved_qaoa():
    r = client.get("/api/v1/explain/improved-qaoa")
    assert r.status_code == 200


def test_explain_invalid():
    r = client.get("/api/v1/explain/unknown_solver")
    assert r.status_code == 404
