# Portfolio Co-Pilot — WISER × Vanguard Quantum Portfolio Optimization

A production-ready full-stack application integrating **Classical MVO**, **QAOA**, and **Improved Hybrid QAOA** portfolio optimization solvers with an interactive React dashboard.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | React 18, Vite, TypeScript, Material UI, Plotly.js, React Router |
| Backend | FastAPI, Uvicorn, Pydantic v2 |
| Optimization | CVXPY (Classical), Qiskit + Qiskit-Aer (QAOA) |
| Data | NumPy, Pandas, yfinance |
| Testing | pytest + httpx (backend), Vitest + Testing Library (frontend) |

---

## Project Structure

```
Quantum-Portfolio-Optimization-WISER/
├── src/                          # Core optimization modules
│   ├── config/                   # Settings and constants
│   ├── data/                     # Data loading and preprocessing
│   ├── optimization/             # Classical MVO, evaluation, portfolio model
│   ├── quantum/                  # QUBO, Ising, QAOA, Improved QAOA
│   ├── explainability/           # Explanation engine
│   ├── visualization/            # Matplotlib plots
│   └── main.py                   # CLI entry point
├── copilot/
│   ├── api/
│   │   └── schemas.py            # Pydantic request/response models
│   ├── backend/
│   │   ├── app.py                # FastAPI application
│   │   ├── generate_demo_data.py # Synthetic demo dataset generator
│   │   └── tests/
│   │       └── test_api.py       # Backend API tests
│   └── frontend/                 # React/Vite/TypeScript app
│       ├── src/
│       │   ├── api/client.ts     # Typed API client
│       │   ├── components/       # Layout, ResultPanel
│       │   ├── pages/            # Dashboard, Builder, Compare, Charts, Explain
│       │   ├── theme/            # MUI dark theme
│       │   ├── utils/export.ts   # CSV/PDF export
│       │   └── test/             # Vitest tests
│       ├── vite.config.ts
│       └── package.json
├── datasets/
│   └── processed/                # Generated sample data (CSV files)
├── requirements.txt
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.10+
- Node.js 18+
- npm 9+

### 1. Clone and set up Python environment

```bash
cd Quantum-Portfolio-Optimization-WISER

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (macOS/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate demo dataset (optional, offline)

```bash
python copilot/backend/generate_demo_data.py
```

This creates synthetic demo files in `datasets/demo/` without overwriting `datasets/processed/`:
- `assets.csv` — 10 assets with metadata
- `expected_returns.csv` — annualized expected returns
- `covariance_matrix.csv` — annualized covariance matrix
- `price_history.csv` — 4 years of simulated price history
- `summary_stats.csv` — per-asset statistics

### 3. Install frontend dependencies

```bash
cd copilot/frontend
npm install
cd ../..
```

---

## Running the Application

### Backend

```bash
# From project root, with virtual environment activated
uvicorn copilot.backend.app:app --reload --host 0.0.0.0 --port 8000
```

### Frontend

```bash
cd copilot/frontend
npm run dev
```

---

## URLs

| Service | URL |
|---------|-----|
| **Frontend App** | http://localhost:5173 |
| **API Docs (Swagger)** | http://localhost:8000/docs |
| **API Docs (ReDoc)** | http://localhost:8000/redoc |
| **Health Check** | http://localhost:8000/health |

---

## Pages

| Page | Route | Description |
|------|-------|-------------|
| Dashboard | `/` | Project overview, market summary, price chart |
| Portfolio Builder | `/builder` | Configure and run any solver |
| Comparison | `/compare` | Run all 3 solvers side-by-side |
| Charts | `/charts` | Efficient frontier, correlation heatmap, price history |
| AI Explanation | `/explain` | Solver explanations and quantum concepts |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/api/v1/assets` | List all available assets |
| GET | `/api/v1/market-data` | Returns, volatilities, Sharpe ratios |
| GET | `/api/v1/price-history` | Historical price data |
| GET | `/api/v1/correlation` | Correlation matrix |
| GET | `/api/v1/efficient-frontier` | Efficient frontier points |
| POST | `/api/v1/optimize/classical` | Classical MVO optimization |
| POST | `/api/v1/optimize/qaoa` | QAOA optimization |
| POST | `/api/v1/optimize/improved-qaoa` | Improved Hybrid QAOA |
| POST | `/api/v1/compare` | Run all 3 solvers and compare |
| GET | `/api/v1/explain/{solver}` | Solver explanation |

---

## Running Tests

### Backend tests

```bash
# From project root, with virtual environment activated
pytest copilot/backend/tests/test_api.py -v
```

### Frontend tests

```bash
cd copilot/frontend
npm test
```

---

## Solvers

### Classical MVO
Solves the Markowitz mean-variance problem:
```
minimize  w^T Σ w - λ μ^T w
subject to  Σw = 1,  0 ≤ w ≤ w_max
```
Uses CVXPY with CLARABEL solver. Runtime: ~10ms.

### QAOA
Encodes portfolio as QUBO → Ising Hamiltonian → variational quantum circuit:
```
|ψ(γ,β)⟩ = U_B(β_p) U_C(γ_p) … U_B(β_1) U_C(γ_1) |+⟩^N
```
Optimized with COBYLA. Simulated with Qiskit Aer.

### Improved Hybrid QAOA
Enhances QAOA with 5 improvements:
1. **Heuristic starting angles** — γ₀ = arcsin(√w_max)/p, β₀ = π/(4p)
2. **Adaptive penalties** — computed from objective improvement bound
3. **Multi-start** — n_starts independent COBYLA runs
4. **Portfolio repair** — clip, normalize, enforce max-weight (logs `raw_feasible` pre-repair)
5. **Explainable summary** — structured explanation of every decision

---

## Export

From the Portfolio Builder or Comparison pages:
- **CSV** — allocation table + metrics
- **PDF** — formatted report with tables

---

## Screenshots to Capture for Presentation

1. **Dashboard** (`/`) — Market summary table + normalized price chart
2. **Portfolio Builder** (`/builder`) — After running Classical MVO with 5 assets
3. **Portfolio Builder — Holdings Table tab** — Showing allocation breakdown
4. **Portfolio Builder — AI Explanation tab** — Showing explanation text
5. **Comparison Dashboard** (`/compare`) — After running all 3 solvers, showing metrics table + winner banner
6. **Comparison — Allocation Comparison chart** — Grouped bar chart
7. **Charts** (`/charts`) — Efficient frontier + correlation heatmap
8. **AI Explanation** (`/explain`) — Solver cards with strengths/limitations
9. **API Docs** (`http://localhost:8000/docs`) — Swagger UI

---

## Asset Universe

| Ticker | Name | Class | Sector |
|--------|------|-------|--------|
| AAPL | Apple Inc. | Equity | Technology |
| MSFT | Microsoft Corp. | Equity | Technology |
| NVDA | NVIDIA Corp. | Equity | Technology |
| GOOGL | Alphabet Inc. | Equity | Communication |
| JPM | JPMorgan Chase | Equity | Financials |
| SPY | SPDR S&P 500 ETF | ETF | Broad Market |
| GLD | SPDR Gold Shares | Commodity ETF | Commodities |
| TLT | iShares 20Y Treasury | Bond ETF | Fixed Income |
| VNQ | Vanguard Real Estate ETF | REIT ETF | Real Estate |
| USO | United States Oil Fund | Commodity ETF | Energy |
