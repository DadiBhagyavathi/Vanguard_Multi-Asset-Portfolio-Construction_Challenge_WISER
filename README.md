# Quantum Portfolio Optimization — WISER x Vanguard 2026

A hybrid classical-quantum system for multi-asset portfolio construction, built for the WISER Global Quantum + AI Program 2026 in collaboration with Vanguard.

---

## Overview

Cardinality-constrained portfolio construction (selecting exactly $K$ assets from a universe of $N$ subject to budget and per-asset weight caps) is NP-hard. This repository implements and benchmarks:

1. **Classical Mean-Variance Optimization (MVO)** (`src/optimization/classical_optimizer.py`) — continuous CVXPY relaxation plus exact $K$-subset allocation (`allocate_subset`) and brute-force $K$-asset enumeration (`brute_force_best_subset`).
2. **Legacy 20-Qubit Weight-Bit QUBO/QAOA** (`src/quantum/qubo.py`, `src/quantum/qaoa.py`, `src/quantum/improved_qaoa.py`) — multi-bit discretized weights converted to an Ising Hamiltonian (`src/quantum/ising.py`) with heuristic starting angles, objective-bound penalty sizing, multi-start COBYLA, and simplex repair.
3. **1-Qubit-per-Asset Select-K QAOA** (`src/quantum/selection_qubo.py`, `src/quantum/selection_qaoa.py`) — binary subset selection via `penalty_x` and Dicke + XY ring mixer (`xy`) with CVaR objective, paired with exact CVXPY allocation (`allocate_subset`).
4. **Portfolio Co-Pilot Web Application** (`copilot/`) — FastAPI REST backend and React + TypeScript + Material UI + Plotly frontend, backed by an explainability engine (`src/explainability/explanation_engine.py`).

---

## Challenge Deliverables

| Requirement | Implementation |
|---|---|
| Portfolio QUBO formulation | `src/quantum/qubo.py`, `src/quantum/selection_qubo.py` |
| QUBO to Ising Hamiltonian mapping | `src/quantum/ising.py` |
| QAOA solvers | `src/quantum/qaoa.py`, `src/quantum/improved_qaoa.py`, `src/quantum/selection_qaoa.py` |
| Classical baselines | `src/optimization/classical_optimizer.py` (CVXPY) |
| Classical vs. quantum benchmark | `run_benchmark.py`, `results/experiments/benchmark_summary.md` |
| Portfolio Co-Pilot web app | `copilot/` (React + FastAPI) |
| Explainability engine | `src/explainability/explanation_engine.py` |
| Reproducible experiments | Fixed seeds (`RANDOM_SEED = 42` in `src/config/settings.py`) |

---

## Key Benchmark Results

Evaluated on a 10-asset universe (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `JPM`, `SPY`, `GLD`, `TLT`, `VNQ`, `USO`) with risk aversion $\lambda = 2.0$, cardinality $K = 3$, and max weight $40\%$ (`results/experiments/benchmark_summary.md`, 20 seeds per QAOA depth):

| Solver | Scope / Raw Feasibility | Sharpe Ratio | Utility |
|---|---|---|---|
| **Classical MVO** | Continuous relaxation, no cardinality limit (4 assets) | **1.0615** | 0.179155 |
| **Brute-Force Best $K=3$** | Exact optimum over $\binom{10}{3}=120$ subsets (`AAPL, NVDA, GLD`) | **1.0547** | 0.177760 |
| Random Feasible $K=3$ | Uniform random $K=3$ + exact CVXPY weights (20 seeds) | 0.5648 +/- 0.3381 | 0.082896 +/- 0.052004 |
| Legacy Standard QAOA (20q) | Infeasible: raw weights sum to `2.0000` (not ranked) | — | — |
| Legacy Improved QAOA (20q) | Raw infeasible (`sum=1.7500`, `repair_max_delta=0.417`) | 1.0442 (post-repair) | — |
| **Select-K QAOA (`penalty_x`, 10q)** | `p=3` raw feasibility `41.8% +/- 6.7%`, `P(best)=0.57%` | 0.9984 +/- 0.0561 | gap 0.01467 +/- 0.01370 |
| **Select-K QAOA (`xy` ring, 10q)** | `p=3` native raw feasibility `100.0%`, `P(best)=2.49%` | **1.0143 +/- 0.0637** | gap 0.01012 +/- 0.01500 |

**Findings:**
- Replacing the 20-qubit weight-bits QUBO with 1-qubit-per-asset selection (`SelectKQAOASolver`) + exact CVXPY allocation (`allocate_subset`) removes the brittle `sum(w)=1` and `(w_i - w_max)^2` penalties.
- Under ideal simulation, the Dicke + XY ring mixer preserves $K=3$ natively in-circuit (`100%` raw feasibility vs. `41.8%` for `penalty_x` and `0%` raw feasibility for legacy 20-qubit QAOA).
- Against the $K=3$ baselines (Random Feasible Sharpe `0.5648` to Brute-Force Best Sharpe `1.0547`), `SelectKQAOASolver(xy, p=3)` reaches a shortlist-winner Sharpe of `1.0143 +/- 0.0637` (91.7% of the Sharpe gap and 89.3% of the utility gap above random feasible). Most of that portfolio quality comes from evaluating the top-5 sampled subsets with exact CVXPY (`allocate_subset`); the raw quantum approximation ratio `(E_mean_feas - E_sampled)/(E_mean_feas - E_min)` at shallow depth $p \in \{1..4\}$ is near zero (`+0.042` to `+0.054` for `xy`).

### Limitations

- **Simulator only:** All runs use local Qiskit Aer ideal simulation and a `FakeSherbrooke` noise model; no real quantum hardware was executed.
- **Single dataset:** Evaluated on one 10-asset historical dataset (2014–2026 Yahoo Finance log returns); performance on other universes or out-of-sample windows is untested.
- **Shallow circuit depth ($p \in \{1, 2, 3, 4\}$):** Deeper circuits become slow to simulate classically and accumulate gate noise (under `FakeSherbrooke` noise at $p=1$, 10-qubit Dicke `StatePreparation` decomposes to >7,000 gates and raw feasibility drops from `100%` to `15.6%`).
- **QAOA near random at small $p$:** Raw QAOA expectation values remain close to uniform random sampling over feasible subsets (`AR ~ 0.05` for `xy`), and for $n=10, K=3$ classical brute force over $\binom{10}{3}=120$ subsets finishes in ~1.2s.

### Result Figures & Artifacts

| Figure / Report | Location |
|---|---|
| Solver Metrics & Weights (6-panel) | `results/experiments/comparison_plot.png` |
| Efficient Frontier & Portfolios | `paper/figures/fig4_efficient_frontier.png` |
| Asset Correlation Heatmap | `paper/figures/fig5_correlation_heatmap.png` |
| Optimal Weights Allocation | `paper/figures/fig2_allocation_comparison.png` |
| Runtime & Qubit Scaling | `paper/figures/fig6_runtime_comparison.png` |
| Main Benchmark Report | `results/experiments/benchmark_summary.md` |
| Compiled Results Data | `experiments/results/benchmark_results.json` |

---

## Project Structure

```
Quantum-Portfolio-Optimization-WISER/
├── src/                             # Core Python package
│   ├── config/                      # Settings and domain constants
│   ├── data/                        # Data loading and preprocessing
│   ├── optimization/                # Classical MVO, constraints, evaluation, benchmark
│   ├── quantum/                     # QUBO, Ising, QAOA, Improved QAOA, Select-K QAOA
│   ├── explainability/              # Explanation engine and summary formatting
│   ├── visualization/               # Portfolio and quantum plotting utilities
│   └── main.py                      # CLI entry point
├── copilot/                         # Portfolio Co-Pilot web application
│   ├── api/schemas.py               # Pydantic request/response models
│   ├── backend/                     # FastAPI REST API + demo data generator + API tests
│   └── frontend/                    # React + TypeScript + MUI + Plotly frontend
├── datasets/                        # Processed, raw, and synthetic scenario datasets
├── scripts/                         # Data download and preprocessing scripts
├── results/                         # Generated CSVs, plots, and summaries
├── experiments/                     # Experiment configs and aggregated JSON results
├── docs/                            # Technical formulation and architecture docs
├── tests/                           # Core Python and API integration tests
├── paper/                           # Research paper PDF, figures, tables, references
├── presentation/                    # Presentation slides and architecture diagram
├── demo/                            # UI screenshots, sample JSON outputs, video link
├── run_benchmark.py                 # Multi-seed classical vs. QAOA benchmark runner
├── pyproject.toml                   # Project and pytest/ruff configuration
└── requirements.txt                 # Python dependencies
```

---

## Setup & Running

### Prerequisites

- Python 3.12
- Node.js 18+ and npm
- Git

### 1. Environment Setup

```bash
git clone https://github.com/DadiBhagyavathi/Vanguard_Multi-Asset-Portfolio-Construction_Challenge_WISER.git
cd Vanguard_Multi-Asset-Portfolio-Construction_Challenge_WISER

# Windows
py -3.12 -m venv .venv312
.venv312\Scripts\activate

# macOS / Linux
python3.12 -m venv .venv312
source .venv312/bin/activate

pip install -r requirements.txt
```

Install frontend dependencies:

```bash
cd copilot/frontend
npm install
cd ../..
```

### 2. Data Preparation

Build the processed dataset in `datasets/processed/` from `datasets/raw/yahoo_finance/`:

```bash
python scripts/preprocess_data.py
```

Or generate synthetic offline demo data in `datasets/demo/` (without modifying `datasets/processed/`):

```bash
python copilot/backend/generate_demo_data.py
```

### 3. Start the Backend

```bash
uvicorn copilot.backend.app:app --reload --port 8000 --host 127.0.0.1
```

- API root: `http://localhost:8000`
- Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### 4. Start the Frontend

```bash
cd copilot/frontend
npm run dev
```

Open `http://localhost:5173`.

---

## CLI Usage

```bash
# Classical MVO
python src/main.py --mode classical --assets AAPL MSFT NVDA GOOGL JPM

# Standard QAOA
python src/main.py --mode qaoa --assets AAPL MSFT NVDA GOOGL JPM --p-layers 2 --shots 512

# Improved Hybrid QAOA
python src/main.py --mode hybrid --assets AAPL MSFT NVDA GOOGL JPM --cardinality 3

# Benchmark suite
python run_benchmark.py
```

---

## Running Tests

```bash
# Core + Backend API Python tests (300 tests)
python -m pytest tests/ copilot/backend/tests/ -v

# Frontend tests (26 tests)
cd copilot/frontend
npm test
```

---

## Mathematical Summary

1. **Classical Problem:**
   ```
   minimize    λ · wᵀΣw − μᵀw
   subject to  Σwᵢ = 1,  0 ≤ wᵢ ≤ w_max
   ```
2. **Selection QUBO (`selection_qubo.py`):** 1 qubit per asset ($z_i \in \{0, 1\}$) with objective-bound penalty $P = \text{penalty\_mult} \cdot (\max|\mu|/K + \lambda \max_i \sum_j |\Sigma_{ij}| / K^2)$, paired with exact CVXPY allocation (`allocate_subset`).
3. **Ising Conversion (`ising.py`):** $x_i = (1 - s_i)/2 \implies H(s) = \sum_{i<j} J_{ij} s_i s_j + \sum_i h_i s_i + \text{offset}$.
4. **QAOA Circuit (`selection_qaoa.py`, `qaoa.py`):** Alternating cost and mixer unitaries ($U_B(\beta)$ via `RX` or Hamming-weight-preserving XY ring `RXX+RYY` from Dicke state $|D_K^n\rangle$) optimized with COBYLA.

---

## Co-Pilot Web App & API

Pages: `/` (Dashboard), `/builder` (Portfolio Builder), `/compare` (Comparison), `/charts` (Charts), `/explain` (AI Explanation).

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | System health check |
| GET | `/api/v1/assets` | List 10-asset universe metadata |
| GET | `/api/v1/market-data` | Expected returns, volatilities, Sharpe ratios |
| GET | `/api/v1/price-history` | Historical prices (`1m`, `3m`, `6m`, `1y`, `2y`, `all`) |
| GET | `/api/v1/correlation` | Correlation matrix for selected assets |
| GET | `/api/v1/efficient-frontier` | Efficient frontier sweep |
| POST | `/api/v1/optimize/classical` | Run Classical MVO |
| POST | `/api/v1/optimize/qaoa` | Run QAOA |
| POST | `/api/v1/optimize/improved-qaoa` | Run Improved Hybrid QAOA |
| POST | `/api/v1/compare` | Run all 3 solvers and compare |
| GET | `/api/v1/explain/{solver}` | Solver explanation |
| POST | `/api/v1/chat` | Portfolio Co-Pilot chat |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Quantum SDK & Simulator | Qiskit 2.0, Qiskit Aer |
| Classical Optimization | CVXPY + CLARABEL |
| Scientific Computing | NumPy, SciPy, Pandas |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | React, TypeScript, Material UI, Plotly.js |
| Testing | pytest, httpx, Vitest |

---

## Application Screenshots

### 1. Market Intelligence Dashboard
![Market Intelligence Dashboard](demo/screenshots/dashboard.png)

### 2. Quantum Portfolio Builder
![Quantum Portfolio Builder](demo/screenshots/portfolio_builder.png)

### 3. Solver Comparison Dashboard
![Solver Comparison Dashboard](demo/screenshots/comparison.png)

### 4. Interactive Analytics & Frontier Charts
![Interactive Analytics & Frontier Charts](demo/screenshots/charts.png)

### 5. Explainability & Portfolio Co-Pilot
![Explainability & AI Co-Pilot](demo/screenshots/ai_explanation.png)

---

## Video Demonstration

[Watch the Portfolio Co-Pilot Video Demonstration (Google Drive)](https://drive.google.com/file/d/124rgH4lQunjtT_PNYsDdfg6R3ihD8L2P/view?usp=sharing)

---

## Team — DBQI

1. **Dadi Bhagyavathi** (`dadilakshminarayana9@gmail.com`) — Prasad V Potluri Siddhartha Institute Of Technology, India. Research, backend integration, mathematical modeling, active-set repair algorithms.
2. **Vasu Desik Kota** (`vdesik24@gmail.com`) — University of Europe for Applied Sciences, Germany - India. Research, frontend UI design, charts dashboards, QUBO constraint mapping, paper formatting.

**WISER Global Quantum + AI Program 2026** | Industry Partner: **Vanguard**

---

## License

See [LICENSE](LICENSE) for details.

## References

1. Egger, D.J. et al. (2021). *Warm-starting quantum optimization*. Quantum, 5, 479.
2. Markowitz, H. (1952). *Portfolio Selection*. Journal of Finance, 7(1), 77–91.
3. Farhi, E. et al. (2014). *A Quantum Approximate Optimization Algorithm*. arXiv:1411.4028.
4. Lucas, A. (2014). *Ising formulations of many NP problems*. Frontiers in Physics, 2, 5.
5. Qiskit Documentation. https://docs.quantum.ibm.com/
