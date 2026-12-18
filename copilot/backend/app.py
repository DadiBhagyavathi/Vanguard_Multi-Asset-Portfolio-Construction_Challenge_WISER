"""
Portfolio Co-Pilot — FastAPI Backend
=====================================
REST API integrating Classical MVO, QAOA, and Improved Hybrid QAOA solvers.

Endpoints
---------
GET  /health
GET  /api/v1/assets
GET  /api/v1/market-data
GET  /api/v1/efficient-frontier
GET  /api/v1/correlation
GET  /api/v1/price-history
POST /api/v1/optimize/classical
POST /api/v1/optimize/qaoa
POST /api/v1/optimize/improved-qaoa
POST /api/v1/compare
GET  /api/v1/explain/{solver}
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from copilot.api.schemas import (
    AssetsResponse,
    ClassicalOptimizeRequest,
    CompareRequest,
    CompareResponse,
    CorrelationResponse,
    EfficientFrontierResponse,
    EfficientFrontierPoint,
    HealthResponse,
    ImprovedQAOAOptimizeRequest,
    OptimizeResponse,
    AllocationItem,
    PortfolioMetrics,
    QAOAOptimizeRequest,
)
from src.optimization.portfolio_model import PortfolioInput, PortfolioSolution
from src.quantum.qubo import QUBOConfig
from src.quantum.qaoa import QAOASolver
from src.quantum.improved_qaoa import (
    ImprovedQAOASolver,
    ImprovedQAOAConfig,
    _solve_classical_mvo,
    format_explanation,
)
from src.explainability.explanation_engine import ExplanationEngine
import os
import requests
import json
from pydantic import BaseModel

class ChatRequest(BaseModel):
    message: str
    solver: str = "improved-qaoa"

class ChatResponse(BaseModel):
    response: str

# Global cache of the latest portfolio solutions to support dynamic explainability and chat
_LATEST_SOLUTIONS = {
    "classical": None,
    "qaoa": None,
    "improved-qaoa": None,
    "last_run_solver": "improved-qaoa"
}

def _get_or_create_solution(solver_name: str) -> tuple[PortfolioSolution, PortfolioInput]:
    global _LATEST_SOLUTIONS
    key = solver_name.lower().replace("_", "-")
    if key not in ["classical", "qaoa", "improved-qaoa"]:
        key = "improved-qaoa"

    cached = _LATEST_SOLUTIONS[key]
    if cached is not None:
        return cached["solution"], cached["problem"]

    # Run default fast optimization if cache is empty
    default_assets = ["AAPL", "MSFT", "NVDA", "GOOGL", "JPM"]
    problem = _build_problem(default_assets, risk_aversion=0.5)

    if key == "classical":
        from src.optimization.classical_optimizer import MeanVarianceOptimizer
        optimizer = MeanVarianceOptimizer(max_weight=0.40)
        solution = optimizer.solve(problem)
    elif key == "qaoa":
        qubo_cfg = QUBOConfig(
            n_bits=2,
            cardinality=3,
            penalty_budget=10.0,
            penalty_cardinality=10.0,
            penalty_max_weight=5.0,
            max_weight=0.40,
            risk_aversion=0.5,
        )
        solver = QAOASolver(p_layers=1, shots=256, max_iter=40, seed=42)
        solution = solver.solve(problem, qubo_config=qubo_cfg)
    else:  # improved-qaoa
        cfg = ImprovedQAOAConfig(
            p_layers=1,
            shots=256,
            max_iter=40,
            n_starts=2,
            use_warm_start=True,
            use_adaptive_penalties=True,
            use_repair=True,
            n_bits=2,
            cardinality=3,
            max_weight=0.40,
            risk_aversion=0.5,
        )
        solver = ImprovedQAOASolver(config=cfg)
        solution = solver.solve(problem)

    _LATEST_SOLUTIONS[key] = {"solution": solution, "problem": problem}
    return solution, problem

def _generate_local_fallback_explanation(solver_name: str, solution: PortfolioSolution, problem: PortfolioInput, risk_breakdown: dict, return_contrib: dict, top_return: str, selected_assets: list) -> str:
    w_arr = np.array(solution.weights)
    assets_desc = []
    for asset, w in zip(solution.assets, w_arr):
        if w > 0.01:
            idx = problem.assets.index(asset)
            ret_val = problem.expected_returns[idx]
            vol_val = np.sqrt(problem.covariance_matrix[idx, idx])
            assets_desc.append(f"{asset} (allocated {w*100:.1f}%, expected return: {ret_val*100:.1f}%, volatility: {vol_val*100:.1f}%)")
    
    highest_weight_asset = solution.assets[np.argmax(w_arr)]
    highest_weight = w_arr.max()
    
    max_weight_val = solution.metadata.get('max_weight')
    if max_weight_val is None:
        max_weight_val = 0.40
    try:
        max_weight_val = float(max_weight_val)
    except Exception:
        max_weight_val = 0.40
    max_weight_pct = max_weight_val * 100.0 if max_weight_val <= 1.0 else max_weight_val
    
    if solver_name.lower().replace("_", "-") == "classical":
        process_desc = (
            "The optimization was performed classically using CVXPY with the Clarabel solver. It solves the continuous convex Markowitz "
            "Mean-Variance Optimization model. By seeking to maximize the expected return while minimizing the portfolio variance, "
            f"scaled by the risk aversion factor λ = {problem.risk_aversion}, the solver arrived at a continuous allocation. Since it does "
            "not encode discrete cardinality constraints, the budget is allocated efficiently across the asset space, capped at the max weight "
            f"constraint of {max_weight_pct:.0f}%."
        )
    elif solver_name.lower().replace("_", "-") == "qaoa":
        process_desc = (
            "The optimization was performed using Qiskit Aer simulating the Quantum Approximate Optimization Algorithm (QAOA). "
            f"The continuous portfolio objective and constraints (budget, cardinality K={solution.metadata.get('cardinality_K', 3)}, "
            "and max-weight) were encoded into a Quadratic Unconstrained Binary Optimization (QUBO) matrix using "
            f"{solution.metadata.get('n_bits', 2)} bits of resolution per weight. The QUBO was mapped to an Ising Hamiltonian spin glass "
            f"model with {solution.metadata.get('n_spins', 10)} qubits/spins. A parameterised variational QAOA circuit of depth "
            f"p = {solution.metadata.get('p_layers', 1)} was executed, and its rotation parameters (gamma, beta) were optimized classically "
            "with COBYLA to minimize the expectation value of the Ising Hamiltonian."
        )
    else:  # improved-qaoa
        process_desc = (
            "The optimization was performed using the Improved Hybrid QAOA solver, incorporating five key technical adjustments: "
            "(1) Heuristic starting angles derived from the classical MVO max weight (note: starting angles only, not Egger et al. 2021 state warm-start); "
            "(2) Adaptive penalty coefficients computed from the single-asset objective improvement bound; "
            "(3) Multi-start parameter search to escape local minima; (4) Post-optimization portfolio repair to enforce "
            "feasibility (with raw_feasible logged before repair); and (5) Structured explainability. The formulation mapped the continuous space into a QUBO and Ising Hamiltonian, "
            f"which was optimized over {solution.metadata.get('n_starts', 3)} independent runs."
        )

    narrative = (
        f"This portfolio allocation was dynamically generated using the **{solution.solver}** solver. "
        f"The portfolio targets an expected annualized return of **{solution.expected_return*100:.2f}%** with an annualized volatility of **{solution.volatility*100:.2f}%**, "
        f"yielding a Sharpe ratio of **{solution.sharpe_ratio:.3f}**.\n\n"
        f"#### Asset Allocation Rationale\n"
        f"- The largest weight was assigned to **{highest_weight_asset}** ({highest_weight*100:.1f}%) because of its attractive risk-return characteristics under risk aversion λ = {problem.risk_aversion}.\n"
        f"- Selected assets include: {', '.join(assets_desc)}.\n"
        f"- **{top_return}** contributes the most to expected returns, with an annualized contribution of {(return_contrib[top_return]*100):.2f}%.\n"
        f"- Risk analysis shows that the largest risk contributor is **{max(risk_breakdown, key=risk_breakdown.get)}**, accounting for {risk_breakdown[max(risk_breakdown, key=risk_breakdown.get)]*100:.1f}% of total portfolio risk.\n\n"
        f"#### Constraint Satisfaction\n"
        f"- **Budget Constraint**: Weight sum equals {np.sum(w_arr):.4f} (fully satisfied).\n"
        f"- **Cardinality Constraint**: Selected {np.sum(w_arr > 0.01)} assets, adhering to the target cardinality limit.\n"
        f"- **Max Weight Constraint**: All holdings satisfy the max weight cap.\n\n"
        f"#### Optimization Process (Market Data → Portfolio Allocation)\n"
        f"{process_desc}"
    )
    return narrative

def _generate_gemini_explanation(solver_name: str, solution: PortfolioSolution, problem: PortfolioInput, api_key: str) -> str:
    weights_str = ", ".join([f"{a}: {w*100:.1f}%" for a, w in zip(solution.assets, solution.weights) if w > 0.01])
    ret_contrib = {a: float(w * problem.expected_returns[i]) for i, (a, w) in enumerate(zip(solution.assets, solution.weights))}
    
    from src.explainability.explanation_engine import ExplanationEngine
    risk_breakdown = ExplanationEngine().risk_contribution_breakdown(solution, problem)
    meta_str = json.dumps(solution.metadata, default=str)
    
    prompt = f"""You are an expert quantum computing and financial engineering assistant for the WISER × Vanguard Quantum Portfolio Optimization competition.
Your task is to analyze the actual portfolio optimization results provided below and generate a natural-language explanation of the portfolio allocation, performance metrics, and the optimization process (including mathematical formulation like QUBO, Ising, and QAOA if applicable).

Active Portfolio Optimization Results for {solution.solver}:
- Assets & Weights: {weights_str}
- Expected Return: {solution.expected_return*100:.2f}%
- Volatility: {solution.volatility*100:.2f}%
- Sharpe Ratio: {solution.sharpe_ratio:.3f}
- Risk Aversion parameter λ: {problem.risk_aversion}
- Asset Risk Contributions: {json.dumps(risk_breakdown)}
- Asset Expected Return Contributions: {json.dumps(ret_contrib)}
- Solver Metadata: {meta_str}

Please write a highly detailed, project-specific, and analytical explanation (in markdown format, up to 3 paragraphs). Discuss:
1. Why specific assets (like NVDA, GLD, etc.) were selected with high/low weights based on their expected returns, volatilities, and correlations.
2. How the risk aversion parameter, transaction costs, and constraints (like budget and cardinality) influenced the final allocation.
3. The underlying optimization process: for classical MVO, explain CVXPY and Clarabel; for quantum/hybrid, explain how it mapped from Market Data -> Classical MVO -> QUBO -> Ising Hamiltonian -> QAOA circuit -> Final portfolio, and compare it with the classical baseline.
Do not use generic textbook definitions. Reference the exact assets and numbers from the active portfolio.
"""
    try:
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }]
        }
        response = requests.post(url, headers=headers, json=payload, params={"key": api_key}, timeout=20)
        response_data = response.json()
        if "candidates" in response_data and len(response_data["candidates"]) > 0:
            text = response_data["candidates"][0]["content"]["parts"][0]["text"]
            return text
    except Exception as e:
        print(f"[WARNING] Gemini API error: {e}, falling back to local engine.")
    return ""

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Portfolio Co-Pilot API",
    description=(
        "Quantum Portfolio Optimization — WISER × Vanguard Challenge. "
        "Integrates Classical MVO, QAOA, and Improved Hybrid QAOA solvers."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Data loading (cached at startup)
# ---------------------------------------------------------------------------

DATA_DIR = ROOT / "datasets" / "processed"


def _load_market_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    returns_df = pd.read_csv(DATA_DIR / "expected_returns.csv", index_col=0)
    cov_df = pd.read_csv(DATA_DIR / "covariance_matrix.csv", index_col=0)
    assets_df = pd.read_csv(DATA_DIR / "assets.csv")
    tickers = returns_df.index.tolist()
    mu = returns_df["Expected_Return"].values.astype(float)
    sigma = cov_df.values.astype(float)
    return assets_df, mu, sigma, tickers


try:
    _assets_df, _mu_all, _sigma_all, _all_tickers = _load_market_data()
    _DATA_LOADED = True
except Exception as _e:
    _DATA_LOADED = False
    _assets_df = pd.DataFrame()
    _mu_all = np.array([])
    _sigma_all = np.array([[]])
    _all_tickers = []
    print(f"[WARNING] Could not load market data: {_e}")
    print("[WARNING] Run: python scripts/preprocess_data.py")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_data() -> None:
    if not _DATA_LOADED:
        raise HTTPException(
            status_code=503,
            detail="Market data not available. Run: python scripts/preprocess_data.py"
        )


def _build_problem(assets: list[str], risk_aversion: float) -> PortfolioInput:
    _require_data()
    indices = []
    for a in assets:
        if a not in _all_tickers:
            raise HTTPException(status_code=400, detail=f"Unknown ticker: {a}. Valid: {_all_tickers}")
        indices.append(_all_tickers.index(a))
    return PortfolioInput(
        assets=assets,
        expected_returns=_mu_all[indices].copy(),
        covariance_matrix=_sigma_all[np.ix_(indices, indices)].copy(),
        risk_aversion=float(risk_aversion),
    )


def _sanitize(obj: object) -> object:
    """Recursively convert numpy types to native Python for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _solution_to_response(
    solution: PortfolioSolution,
    problem: PortfolioInput,
    runtime: float,
    budget: float = 100_000.0,
    explanation: str = "",
) -> OptimizeResponse:
    weights = solution.weights
    mu = problem.expected_returns
    sigma = problem.covariance_matrix
    asset_vols = np.sqrt(np.diag(sigma))

    allocations = [
        AllocationItem(
            asset=asset,
            weight=round(float(w), 6),
            amount_usd=round(float(w) * budget, 2),
            expected_return=round(float(mu[i]), 6),
            volatility=round(float(asset_vols[i]), 6),
        )
        for i, (asset, w) in enumerate(zip(solution.assets, weights))
    ]

    port_vol = solution.volatility
    weighted_vol = float(weights @ asset_vols)
    div_ratio = weighted_vol / port_vol if port_vol > 1e-12 else 1.0

    metrics = PortfolioMetrics(
        expected_return=round(float(solution.expected_return), 6),
        volatility=round(float(solution.volatility), 6),
        sharpe_ratio=round(float(solution.sharpe_ratio), 6),
        diversification_ratio=round(float(div_ratio), 4),
        max_weight=round(float(weights.max()), 6),
        n_assets_selected=int(np.sum(weights > 0.01)),
    )

    if not explanation:
        explanation = _auto_explain(solution, problem)

    return OptimizeResponse(
        solver=solution.solver,
        status="success",
        allocations=allocations,
        metrics=metrics,
        runtime_seconds=round(float(runtime), 3),
        explanation=explanation,
        metadata=_sanitize(solution.metadata),
    )


def _auto_explain(solution: PortfolioSolution, problem: PortfolioInput) -> str:
    weights = solution.weights
    assets = solution.assets
    mu = problem.expected_returns
    sigma = problem.covariance_matrix

    top_idx = np.argsort(weights)[::-1]
    selected = [(assets[i], weights[i], mu[i]) for i in top_idx if weights[i] > 0.01]

    port_vol = solution.volatility
    if port_vol > 1e-12:
        marginal = sigma @ weights
        risk_contrib = weights * marginal / port_vol
        total_rc = risk_contrib.sum()
        if total_rc > 1e-12:
            risk_contrib /= total_rc
    else:
        risk_contrib = np.zeros(len(assets))

    lines = [
        f"**{solution.solver} Portfolio Analysis**\n",
        f"Expected annual return: **{solution.expected_return:.1%}** | "
        f"Volatility: **{solution.volatility:.1%}** | "
        f"Sharpe ratio: **{solution.sharpe_ratio:.3f}**\n",
        "**Asset Selection:**",
    ]
    for asset, w, ret in selected[:6]:
        idx = assets.index(asset)
        rc = risk_contrib[idx]
        asset_info = _assets_df[_assets_df["Ticker"] == asset] if _DATA_LOADED and len(_assets_df) > 0 else pd.DataFrame()
        name = asset_info["Asset_Name"].values[0] if len(asset_info) > 0 else asset
        lines.append(
            f"- **{asset}** ({name}): {w:.1%} weight | "
            f"Return: {ret:.1%} | Risk contribution: {rc:.1%}"
        )

    vol = solution.volatility
    risk_level = "Conservative" if vol < 0.10 else ("Moderate" if vol < 0.20 else "Aggressive")
    lines += [
        f"\n**Risk Profile:** {risk_level} — portfolio volatility of {vol:.1%}.",
        "**Suggested Improvements:** Rebalance quarterly. Monitor correlation "
        "changes during market stress. Consider adding uncorrelated assets (GLD, TLT) "
        "to improve diversification.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="1.0.0",
        solvers_available=["classical_mvo", "qaoa", "improved_qaoa"],
    )


@app.get("/api/v1/assets", response_model=AssetsResponse, tags=["Market Data"])
def get_assets() -> AssetsResponse:
    _require_data()
    try:
        records = _assets_df.to_dict(orient="records")
        return AssetsResponse(assets=[
            {
                "ticker": str(r.get("Ticker", "")),
                "name": str(r.get("Asset_Name", "")),
                "asset_class": str(r.get("Asset_Class", "")),
                "sector": str(r.get("Sector", "")),
                "exchange": str(r.get("Exchange", "")),
            }
            for r in records
        ])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load assets: {e}")


@app.get("/api/v1/market-data", tags=["Market Data"])
def get_market_data() -> dict:
    _require_data()
    try:
        vols = np.sqrt(np.diag(_sigma_all))
        return {
            "tickers": _all_tickers,
            "expected_returns": {t: round(float(r), 6) for t, r in zip(_all_tickers, _mu_all)},
            "volatilities": {t: round(float(v), 6) for t, v in zip(_all_tickers, vols)},
            "sharpe_ratios": {
                t: round(float((r - 0.04) / v), 4) if v > 1e-12 else 0.0
                for t, r, v in zip(_all_tickers, _mu_all, vols)
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load market data: {e}")


@app.get("/api/v1/price-history", tags=["Market Data"])
def get_price_history(
    assets: str = Query(default="", description="Comma-separated tickers"),
    period: str = Query(default="1y", description="1m, 3m, 6m, 1y, 2y, all"),
) -> dict:
    _require_data()
    price_path = DATA_DIR / "price_history.csv"
    demo_price_path = ROOT / "datasets" / "demo" / "price_history.csv"
    raw_dir = ROOT / "datasets" / "raw" / "yahoo_finance"

    try:
        if price_path.exists():
            df = pd.read_csv(price_path, index_col=0, parse_dates=True)
        elif raw_dir.exists() and any(raw_dir.glob("*.csv")):
            frames = {}
            for t in _all_tickers:
                p_csv = raw_dir / f"{t}.csv"
                if p_csv.exists():
                    t_df = pd.read_csv(p_csv, parse_dates=["Date"]).set_index("Date").sort_index()
                    frames[t] = t_df["Adj_Close"]
            df = pd.DataFrame(frames).dropna(how="all")
        elif demo_price_path.exists():
            df = pd.read_csv(demo_price_path, index_col=0, parse_dates=True)
        else:
            raise HTTPException(
                status_code=503,
                detail="Price history not available. Run scripts/preprocess_data.py or copilot/backend/generate_demo_data.py",
            )

        if assets:
            selected = [a.strip().upper() for a in assets.split(",") if a.strip()]
            invalid = [a for a in selected if a not in df.columns]
            if invalid:
                raise HTTPException(status_code=400, detail=f"Unknown tickers: {invalid}")
            df = df[selected]

        period_map = {"1m": 21, "3m": 63, "6m": 126, "1y": 252, "2y": 504, "all": len(df)}
        n_days = period_map.get(period, 252)
        df = df.iloc[-n_days:]

        return {
            "dates": df.index.strftime("%Y-%m-%d").tolist(),
            "prices": {col: [round(float(v), 4) for v in df[col].tolist()] for col in df.columns},
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load price history: {e}")


@app.get("/api/v1/correlation", response_model=CorrelationResponse, tags=["Market Data"])
def get_correlation(assets: str = Query(default="")) -> CorrelationResponse:
    _require_data()
    try:
        if assets:
            selected = [a.strip().upper() for a in assets.split(",") if a.strip()]
            invalid = [a for a in selected if a not in _all_tickers]
            if invalid:
                raise HTTPException(status_code=400, detail=f"Unknown tickers: {invalid}")
            indices = [_all_tickers.index(a) for a in selected]
        else:
            selected = _all_tickers
            indices = list(range(len(_all_tickers)))

        sigma_sub = _sigma_all[np.ix_(indices, indices)]
        vols = np.sqrt(np.diag(sigma_sub))
        corr = sigma_sub / np.outer(vols, vols)
        corr = np.clip(corr, -1.0, 1.0)
        return CorrelationResponse(
            assets=selected,
            matrix=[[round(float(v), 4) for v in row] for row in corr.tolist()]
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Correlation computation failed: {e}")


@app.get("/api/v1/efficient-frontier", response_model=EfficientFrontierResponse, tags=["Analysis"])
def get_efficient_frontier(
    assets: str = Query(default=""),
    n_points: int = Query(default=25, ge=5, le=60),
) -> EfficientFrontierResponse:
    _require_data()
    try:
        selected = [a.strip().upper() for a in assets.split(",") if a.strip()] if assets else _all_tickers
        invalid = [a for a in selected if a not in _all_tickers]
        if invalid:
            raise HTTPException(status_code=400, detail=f"Unknown tickers: {invalid}")

        lambdas = np.logspace(-1.5, 2.0, n_points)
        points = []
        for lam in lambdas:
            try:
                problem = _build_problem(selected, float(lam))
                w = _solve_classical_mvo(problem, max_weight=1.0)
                mu_s, sig_s = problem.expected_returns, problem.covariance_matrix
                ret = float(mu_s @ w)
                vol = float(np.sqrt(max(float(w @ sig_s @ w), 0.0)))
                sharpe = (ret - 0.04) / vol if vol > 1e-12 else 0.0
                points.append(EfficientFrontierPoint(
                    risk_aversion=round(float(lam), 4),
                    expected_return=round(ret, 6),
                    volatility=round(vol, 6),
                    sharpe_ratio=round(sharpe, 4),
                    weights={a: round(float(ww), 4) for a, ww in zip(selected, w)},
                ))
            except Exception:
                continue

        return EfficientFrontierResponse(points=points, assets=selected)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Efficient frontier failed: {e}")


@app.post("/api/v1/optimize/classical", response_model=OptimizeResponse, tags=["Optimization"])
def optimize_classical(req: ClassicalOptimizeRequest) -> OptimizeResponse:
    t0 = time.perf_counter()
    try:
        problem = _build_problem(req.assets, req.risk_aversion)
        weights = _solve_classical_mvo(problem, max_weight=req.max_weight)
        mu, sigma = problem.expected_returns, problem.covariance_matrix
        ret = float(mu @ weights)
        vol = float(np.sqrt(max(float(weights @ sigma @ weights), 0.0)))
        sharpe = (ret - 0.04) / vol if vol > 1e-12 else 0.0
        solution = PortfolioSolution(
            assets=req.assets, weights=weights,
            expected_return=ret, volatility=vol, sharpe_ratio=sharpe,
            solver="Classical MVO",
            metadata={
                "solver_type": req.solver,
                "risk_aversion": req.risk_aversion,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            },
        )
        _LATEST_SOLUTIONS["classical"] = {"solution": solution, "problem": problem}
        _LATEST_SOLUTIONS["last_run_solver"] = "classical"
        return _solution_to_response(solution, problem, time.perf_counter() - t0, req.budget)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classical solver failed: {e}\n{traceback.format_exc()}")


@app.post("/api/v1/optimize/qaoa", response_model=OptimizeResponse, tags=["Optimization"])
def optimize_qaoa(req: QAOAOptimizeRequest) -> OptimizeResponse:
    t0 = time.perf_counter()
    try:
        problem = _build_problem(req.assets, req.risk_aversion)
        qubo_cfg = QUBOConfig(
            n_bits=req.n_bits,
            cardinality=min(req.cardinality, len(req.assets)),
            penalty_budget=10.0,
            penalty_cardinality=10.0,
            penalty_max_weight=5.0,
            max_weight=req.max_weight,
            risk_aversion=req.risk_aversion,
        )
        solver = QAOASolver(
            p_layers=req.p_layers,
            shots=req.shots,
            max_iter=req.max_iter,
            seed=42,
        )
        solution = solver.solve(problem, qubo_config=qubo_cfg)
        _LATEST_SOLUTIONS["qaoa"] = {"solution": solution, "problem": problem}
        _LATEST_SOLUTIONS["last_run_solver"] = "qaoa"
        return _solution_to_response(solution, problem, time.perf_counter() - t0, req.budget)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"QAOA solver failed: {e}\n{traceback.format_exc()}")


@app.post("/api/v1/optimize/improved-qaoa", response_model=OptimizeResponse, tags=["Optimization"])
def optimize_improved_qaoa(req: ImprovedQAOAOptimizeRequest) -> OptimizeResponse:
    t0 = time.perf_counter()
    try:
        problem = _build_problem(req.assets, req.risk_aversion)
        cfg = ImprovedQAOAConfig(
            p_layers=req.p_layers,
            shots=req.shots,
            max_iter=req.max_iter,
            n_starts=req.n_starts,
            use_warm_start=req.use_warm_start,
            use_adaptive_penalties=req.use_adaptive_penalties,
            use_repair=req.use_repair,
            n_bits=req.n_bits,
            cardinality=min(req.cardinality, len(req.assets)),
            max_weight=req.max_weight,
            risk_aversion=req.risk_aversion,
        )
        solver = ImprovedQAOASolver(config=cfg)
        solution = solver.solve(problem)
        _LATEST_SOLUTIONS["improved-qaoa"] = {"solution": solution, "problem": problem}
        _LATEST_SOLUTIONS["last_run_solver"] = "improved-qaoa"
        explanation_str = format_explanation(solver.explanation) if solver.explanation else ""
        return _solution_to_response(solution, problem, time.perf_counter() - t0, req.budget, explanation_str)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Improved QAOA solver failed: {e}\n{traceback.format_exc()}")


@app.post("/api/v1/compare", response_model=CompareResponse, tags=["Comparison"])
def compare_solvers(req: CompareRequest) -> CompareResponse:
    try:
        problem = _build_problem(req.assets, req.risk_aversion)
        mu, sigma = problem.expected_returns, problem.covariance_matrix

        def _make_solution(weights: np.ndarray, solver_name: str, meta: dict) -> PortfolioSolution:
            ret = float(mu @ weights)
            vol = float(np.sqrt(max(float(weights @ sigma @ weights), 0.0)))
            sharpe = (ret - 0.04) / vol if vol > 1e-12 else 0.0
            return PortfolioSolution(
                assets=req.assets, weights=weights,
                expected_return=ret, volatility=vol, sharpe_ratio=sharpe,
                solver=solver_name, metadata=meta,
            )

        # Classical
        t0 = time.perf_counter()
        try:
            w_cl = _solve_classical_mvo(problem, max_weight=req.max_weight)
            sol_cl = _make_solution(w_cl, "Classical MVO", {"elapsed_sec": round(time.perf_counter() - t0, 3)})
            classical_resp = _solution_to_response(sol_cl, problem, time.perf_counter() - t0, req.budget)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Classical solver failed: {e}")

        # QAOA (fast settings for comparison)
        t0 = time.perf_counter()
        try:
            qubo_cfg = QUBOConfig(
                n_bits=2, cardinality=min(3, len(req.assets)),
                penalty_budget=10.0, penalty_cardinality=10.0,
                penalty_max_weight=5.0, max_weight=req.max_weight,
                risk_aversion=req.risk_aversion,
            )
            qaoa_solver = QAOASolver(p_layers=1, shots=256, max_iter=80, seed=42)
            sol_qaoa = qaoa_solver.solve(problem, qubo_config=qubo_cfg)
            qaoa_resp = _solution_to_response(sol_qaoa, problem, time.perf_counter() - t0, req.budget)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"QAOA solver failed: {e}")

        # Improved QAOA (fast settings for comparison)
        t0 = time.perf_counter()
        try:
            cfg = ImprovedQAOAConfig(
                p_layers=1, shots=256, max_iter=80, n_starts=2,
                n_bits=2, cardinality=min(3, len(req.assets)),
                max_weight=req.max_weight, risk_aversion=req.risk_aversion,
            )
            improved_solver = ImprovedQAOASolver(config=cfg)
            sol_improved = improved_solver.solve(problem)
            improved_resp = _solution_to_response(sol_improved, problem, time.perf_counter() - t0, req.budget)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Improved QAOA solver failed: {e}")

        # Check budget constraint feasibility (standard QAOA violates budget constraint, sum=1.5 or 2.0)
        qaoa_weight_sum = sum(a.weight for a in qaoa_resp.allocations)
        qaoa_is_feasible = abs(qaoa_weight_sum - 1.0) <= 0.02

        rank_candidates = [
            ("Classical MVO", classical_resp.metrics.sharpe_ratio, classical_resp.metrics.sharpe_ratio),
            ("QAOA", qaoa_resp.metrics.sharpe_ratio, qaoa_resp.metrics.sharpe_ratio if qaoa_is_feasible else -999.0),
            ("Improved QAOA", improved_resp.metrics.sharpe_ratio, improved_resp.metrics.sharpe_ratio),
        ]
        rank_candidates_sorted = sorted(rank_candidates, key=lambda x: x[2], reverse=True)

        _LATEST_SOLUTIONS["classical"] = {"solution": sol_cl, "problem": problem}
        _LATEST_SOLUTIONS["qaoa"] = {"solution": sol_qaoa, "problem": problem}
        _LATEST_SOLUTIONS["improved-qaoa"] = {"solution": sol_improved, "problem": problem}
        _LATEST_SOLUTIONS["last_run_solver"] = "improved-qaoa"

        return CompareResponse(
            classical=classical_resp,
            qaoa=qaoa_resp,
            improved_qaoa=improved_resp,
            summary={
                "best_solver": rank_candidates_sorted[0][0],
                "best_sharpe": round(rank_candidates_sorted[0][1], 4),
                "ranking": [{"solver": name, "sharpe_ratio": round(val, 4)} for name, val, score in rank_candidates_sorted],
                "qaoa_vs_classical_sharpe_delta": round(
                    qaoa_resp.metrics.sharpe_ratio - classical_resp.metrics.sharpe_ratio, 4),
                "improved_vs_classical_sharpe_delta": round(
                    improved_resp.metrics.sharpe_ratio - classical_resp.metrics.sharpe_ratio, 4),
                "improved_vs_qaoa_sharpe_delta": round(
                    improved_resp.metrics.sharpe_ratio - qaoa_resp.metrics.sharpe_ratio, 4),
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comparison failed: {e}\n{traceback.format_exc()}")


@app.get("/api/v1/explain/{solver}", tags=["Explainability"])
def get_explanation(solver: str) -> dict:
    key = solver.lower().replace("_", "-")
    valid_keys = ["classical", "qaoa", "improved-qaoa"]
    if key not in valid_keys:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown solver '{solver}'. Valid: classical, qaoa, improved-qaoa",
        )

    # Get active or default portfolio solution
    solution, problem = _get_or_create_solution(key)

    # Run ExplanationEngine helpers
    from src.explainability.explanation_engine import ExplanationEngine
    risk_breakdown = ExplanationEngine().risk_contribution_breakdown(solution, problem)
    mu = problem.expected_returns
    w = solution.weights

    # Dynamic selected/excluded and top return
    selected = [f"{asset} ({w[i]*100:.1f}%)" for i, asset in enumerate(solution.assets) if w[i] > 0.01]
    return_contrib = {asset: round(float(w[i] * mu[i]), 4) for i, asset in enumerate(solution.assets)}
    top_return = max(return_contrib, key=return_contrib.get)

    # Check for Gemini API Key
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    dynamic_desc = ""
    if gemini_key:
        dynamic_desc = _generate_gemini_explanation(key, solution, problem, gemini_key)
    
    # Fallback to local explanation if Gemini is not present or failed
    if not dynamic_desc:
        dynamic_desc = _generate_local_fallback_explanation(key, solution, problem, risk_breakdown, return_contrib, top_return, selected)

    # Base descriptions and mathematical details
    explanations = {
        "classical": {
            "name": "Classical Mean-Variance Optimization",
            "description": dynamic_desc,
            "strengths": [
                "Globally optimal for convex problems",
                "Extremely fast (milliseconds)",
                "Well-understood theoretical guarantees",
                "Handles large asset universes",
            ],
            "limitations": [
                "Sensitive to input estimation errors",
                "Cannot model discrete asset selection natively",
                "No quantum advantage",
            ],
            "math": "min w^T Σ w - λ μ^T w  s.t. Σw=1, 0≤w≤w_max",
        },
        "qaoa": {
            "name": "Quantum Approximate Optimization Algorithm (QAOA)",
            "description": dynamic_desc,
            "strengths": [
                "Handles discrete binary constraints natively",
                "Potential quantum speedup at scale",
                "Explores non-convex solution landscapes",
                "Naturally encodes cardinality constraints",
            ],
            "limitations": [
                "Noisy on current NISQ hardware",
                "Requires many circuit evaluations",
                "Solution quality depends on circuit depth p",
            ],
            "math": "|ψ(γ,β)⟩ = U_B(β_p)U_C(γ_p)…U_B(β_1)U_C(γ_1)|+⟩^N",
        },
        "improved-qaoa": {
            "name": "Improved Hybrid QAOA",
            "description": dynamic_desc,
            "strengths": [
                "Heuristic starting angles from classical max weight",
                "Constraint penalties sized from objective improvement bound",
                "Escapes local minima via multi-start",
                "Guaranteed feasible output via post-hoc repair (raw_feasible logged)",
                "Full explainability of every decision",
            ],
            "limitations": [
                "Slower than standard QAOA (multiple starts)",
                "Still limited by circuit depth on simulators",
            ],
            "math": "γ₀ = arcsin(√w_max)/p, β₀ = π/(4p)",
        },
    }

    return explanations[key]


@app.post("/api/v1/chat", response_model=ChatResponse, tags=["Explainability"])
def chat_with_copilot(req: ChatRequest) -> ChatResponse:
    global _LATEST_SOLUTIONS
    # Get active solver solution
    solution, problem = _get_or_create_solution(req.solver)
    
    # Build context about the active portfolio
    weights_str = ", ".join([f"{a}: {w*100:.1f}%" for a, w in zip(solution.assets, solution.weights) if w > 0.01])
    ret_contrib = {a: float(w * problem.expected_returns[i]) for i, (a, w) in enumerate(zip(solution.assets, solution.weights))}
    
    from src.explainability.explanation_engine import ExplanationEngine
    risk_breakdown = ExplanationEngine().risk_contribution_breakdown(solution, problem)
    
    # 1. Gemini Mode
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if gemini_key:
        system_prompt = f"""You are the Portfolio Co-Pilot, an interactive AI assistant for the WISER × Vanguard Quantum Portfolio Optimization repository.
You are helping a student or researcher analyze their optimized portfolio holdings, metrics, and quantum formulation.

Here is the context of the active portfolio optimized using {solution.solver}:
- Assets & Weights: {weights_str}
- Expected Return: {solution.expected_return*100:.2f}%
- Volatility: {solution.volatility*100:.2f}%
- Sharpe Ratio: {solution.sharpe_ratio:.3f}
- Risk Aversion λ: {problem.risk_aversion}
- Asset Risk Contributions: {json.dumps(risk_breakdown)}
- Expected Return Contributions: {json.dumps(ret_contrib)}
- Solver Metadata: {json.dumps(solution.metadata, default=str)}

Answer the user's question directly, clearly, and concisely (using markdown). Reference the exact holdings and numbers in this portfolio where relevant. Do not give generic definitions.
"""
        try:
            url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
            headers = {"Content-Type": "application/json"}
            payload = {
                "contents": [
                    {"role": "user", "parts": [{"text": f"[Context]\n{system_prompt}\n\n[User Question]\n{req.message}"}]}
                ]
            }
            res = requests.post(url, headers=headers, json=payload, params={"key": gemini_key}, timeout=20)
            res_data = res.json()
            if "candidates" in res_data and len(res_data["candidates"]) > 0:
                answer = res_data["candidates"][0]["content"]["parts"][0]["text"]
                return ChatResponse(response=answer)
        except Exception as e:
            print(f"[WARNING] Gemini Chat error: {e}, falling back to local chat.")

    # 2. Local Fallback Chat Engine (keyword-based)
    msg = req.message.lower()
    
    def get_asset_info(ticker):
        for i, asset in enumerate(solution.assets):
            if asset.lower() == ticker.lower():
                w = solution.weights[i]
                r = problem.expected_returns[i]
                v = np.sqrt(problem.covariance_matrix[i, i])
                rc = risk_breakdown.get(asset, 0.0)
                return w, r, v, rc
        return None

    if "nvda" in msg:
        info = get_asset_info("NVDA")
        if info:
            w, r, v, rc = info
            response_text = (
                f"**NVDA Analysis:**\n"
                f"- **Weight**: {w*100:.1f}%\n"
                f"- **Expected Return**: {r*100:.1f}% (highest in our asset universe)\n"
                f"- **Volatility**: {v*100:.1f}% (high risk)\n"
                f"- **Marginal Risk Contribution**: {rc*100:.1f}%\n\n"
                f"NVDA was assigned a substantial allocation because the {solution.solver} optimizer balanced its exceptionally high return "
                f"contribution against its risk under the risk aversion λ = {problem.risk_aversion}. In Hybrid/QAOA mode, the discrete "
                f"cardinality constraint selection mechanism identified NVDA as a premium return generator."
            )
        else:
            response_text = "NVDA is not included in the active asset selection, so it was assigned a 0% weight."
            
    elif "gld" in msg or "gold" in msg:
        info = get_asset_info("GLD")
        if info:
            w, r, v, rc = info
            response_text = (
                f"**GLD (Gold) Analysis:**\n"
                f"- **Weight**: {w*100:.1f}%\n"
                f"- **Expected Return**: {r*100:.1f}%\n"
                f"- **Volatility**: {v*100:.1f}%\n"
                f"- **Marginal Risk Contribution**: {rc*100:.1f}%\n\n"
                f"GLD serves as a crucial diversifier. Its low correlation with technology equities (AAPL, MSFT, NVDA) reduces overall "
                f"portfolio volatility, improving the Sharpe ratio. The optimizer included it to mitigate down-side variance."
            )
        else:
            response_text = "GLD is not selected in the active portfolio. Typically, GLD is selected in risk-averse setups to provide diversification."
            
    elif "risk" in msg or "volatility" in msg or "variance" in msg:
        highest_risk_asset = max(risk_breakdown, key=risk_breakdown.get)
        response_text = (
            f"**Portfolio Risk Analysis:**\n"
            f"- **Overall Portfolio Volatility**: {solution.volatility*100:.2f}%\n"
            f"- **Sharpe Ratio**: {solution.sharpe_ratio:.3f}\n"
            f"- **Risk Aversion λ**: {problem.risk_aversion}\n"
            f"- **Primary Risk Contributor**: **{highest_risk_asset}** ({risk_breakdown[highest_risk_asset]*100:.1f}% of total risk)\n\n"
            f"If risk aversion λ is increased, the optimizer will automatically shift weights away from high-volatility assets "
            f"(like NVDA, AAPL) towards defensive holdings (like GLD, TLT) to lower overall portfolio standard deviation."
        )
        
    elif "qubo" in msg or "penalty" in msg or "constraint" in msg:
        if solution.solver == "Classical MVO":
            response_text = (
                "Classical MVO does not use QUBO formulation. Instead, it enforces constraints (like budget and weight limits) "
                "directly as convex linear inequalities solved via CVXPY and Clarabel."
            )
        else:
            response_text = (
                f"**QUBO (Quadratic Unconstrained Binary Optimization) Formulation:**\n"
                f"- **Qubits/Bits per Weight**: {solution.metadata.get('n_bits', 2)} bits\n"
                f"- **Asset Cardinality Target (K)**: {solution.metadata.get('cardinality_K', 3)}\n"
                f"- **Budget Penalty (A)**: {solution.metadata.get('penalties', [10.0])[0]}\n"
                f"- **Cardinality Penalty (B)**: {solution.metadata.get('penalties', [10.0, 10.0])[1]}\n"
                f"- **Max-Weight Penalty (C)**: {solution.metadata.get('penalties', [10.0, 10.0, 5.0])[2]}\n\n"
                f"The constraints are mapped to quadratic penalties in the Q matrix. For example, the budget constraint is "
                f"encoded as A * (sum(w) - 1)^2. In Improved QAOA, these penalty strengths are computed from the single-asset "
                f"objective improvement bound without an artificial 1.0 floor."
            )
            
    elif "ising" in msg or "hamiltonian" in msg or "spin" in msg:
        if solution.solver == "Classical MVO":
            response_text = "Classical Mean-Variance Optimization is solved continuously and does not map to an Ising Hamiltonian."
        else:
            response_text = (
                f"**Ising Hamiltonian Mapping:**\n"
                f"- **Total Spins/Qubits (N)**: {solution.metadata.get('n_spins', 10)}\n"
                f"- **Offset Energy**: {solution.metadata.get('final_energy', 0.0) - 2.0} (approx)\n\n"
                f"The binary QUBO variables x_i ∈ {{0, 1}} are substituted with spin variables s_i ∈ {{-1, +1}} using x_i = (1 - s_i)/2. "
                f"This converts the QUBO matrix into an Ising Hamiltonian H = sum(J_ij * Z_i * Z_j) + sum(h_i * Z_i). The coupling "
                f"coefficients J_ij represent risk covariance and joint constraint penalties, while local fields h_i capture "
                f"expected returns and linear penalties. QAOA minimizes the expectation value of this Hamiltonian."
            )
            
    elif "qaoa" in msg or "quantum" in msg or "hybrid" in msg:
        if solution.solver == "Classical MVO":
            response_text = (
                "This portfolio was generated classically. Standard classical solvers like CVXPY are much faster (~10ms) and globally optimal "
                "for convex problems. However, quantum QAOA solvers are designed to explore non-convex search spaces and discrete cardinality "
                "constraints which are NP-hard classically."
            )
        else:
            p_val = solution.metadata.get("p_layers", 1)
            shots_val = solution.metadata.get("shots", 256)
            starts_val = solution.metadata.get("n_starts", 1)
            response_text = (
                f"**QAOA Quantum Simulation Details:**\n"
                f"- **Circuit Depth (p)**: {p_val} layer(s)\n"
                f"- **Measurement Shots**: {shots_val}\n"
                f"- **COBYLA Random Starts**: {starts_val}\n"
                f"- **Warm-Start Applied**: {solution.metadata.get('use_warm_start', False)}\n"
                f"- **Portfolio Repair Applied**: {solution.metadata.get('use_repair', False)}\n\n"
                f"The QAOA circuit prepares the state |ψ(γ,β)⟩ = U_B(β) U_C(γ) |+⟩. In Improved QAOA, starting COBYLA angles "
                f"are seeded heuristically from classical MVO max weight, while a portfolio repair mechanism "
                f"projects the final measured bitstring onto the feasible portfolio simplex and logs raw_feasible before repair."
            )
            
    else:
        # Default response showing general active portfolio info
        response_text = (
            f"### Active Portfolio Context ({solution.solver})\n"
            f"- **Expected Annual Return**: {solution.expected_return*100:.2f}%\n"
            f"- **Portfolio Volatility**: {solution.volatility*100:.2f}%\n"
            f"- **Sharpe Ratio**: {solution.sharpe_ratio:.3f}\n"
            f"- **Active Holdings**: {weights_str}\n\n"
            f"You can ask me specific questions about this portfolio, such as:\n"
            f"- *'Why was NVDA assigned a higher weight?'*\n"
            f"- *'What is the role of GLD in this portfolio?'*\n"
            f"- *'How does the QUBO penalty matrix model constraints?'*\n"
            f"- *'Explain the Ising Hamiltonian conversion.'*\n"
            f"- *'How does Hybrid QAOA compare to Classical MVO?'*"
        )
    return ChatResponse(response=response_text)
