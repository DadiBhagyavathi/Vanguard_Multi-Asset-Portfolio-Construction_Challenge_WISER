"""
Tests for Portfolio Co-Pilot API
=================================
Integration tests for the FastAPI backend in copilot/backend/
"""

import pytest
from fastapi.testclient import TestClient
from copilot.backend.app import app

client = TestClient(app)


def test_classical_optimize_endpoint():
    """POST /optimize/classical must return 200 with valid weights."""
    response = client.post("/api/v1/optimize/classical", json={
        "assets": ["AAPL", "MSFT", "NVDA"],
        "risk_aversion": 0.5,
        "max_weight": 0.5,
        "budget": 100000,
        "transaction_cost": 0.001,
        "solver": "mean_variance",
    })
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["solver"] == "Classical MVO"
    assert len(data["allocations"]) == 3
    total_weight = sum(a["weight"] for a in data["allocations"])
    assert abs(total_weight - 1.0) < 1e-4


def test_quantum_optimize_endpoint():
    """POST /optimize/qaoa must return 200 with selected assets."""
    response = client.post("/api/v1/optimize/qaoa", json={
        "assets": ["AAPL", "MSFT", "NVDA"],
        "risk_aversion": 0.5,
        "max_weight": 0.5,
        "budget": 100000,
        "transaction_cost": 0.001,
        "solver": "mean_variance",
        "p_layers": 1,
        "shots": 256,
        "max_iter": 50,
        "cardinality": 2,
        "n_bits": 2,
    })
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["solver"] == "QAOA"
    assert len(data["allocations"]) == 3


def test_invalid_assets_returns_422():
    """Request with empty assets list must return HTTP 422 Unprocessable Entity."""
    response = client.post("/api/v1/optimize/classical", json={
        "assets": [],
        "risk_aversion": 0.5,
        "max_weight": 0.5,
        "budget": 100000,
        "transaction_cost": 0.001,
        "solver": "mean_variance",
    })
    assert response.status_code == 422
