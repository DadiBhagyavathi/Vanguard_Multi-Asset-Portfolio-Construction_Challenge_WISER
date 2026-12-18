# 🧠 Quantum Portfolio Optimization — WISER × Vanguard 2026

> **A hybrid classical–quantum system for optimal multi-asset portfolio construction, built for the WISER Global Quantum + AI Program 2026 in collaboration with Vanguard.**

---

## 👋 What Is This Project?

This project tackles one of the hardest problems in quantitative finance — **how do you pick the best combination of assets for a portfolio when there are thousands of possible combinations?**

The classical approach (Markowitz Mean-Variance Optimization) works well but struggles when you add real-world constraints like "pick exactly 5 assets" (cardinality constraint) — that makes the problem NP-hard. This is exactly where **quantum computing** can help.

We built a complete system that:
1. Solves portfolio optimization **classically** as a baseline
2. Encodes the same problem as a **QUBO** (Quadratic Unconstrained Binary Optimization) and converts it to an **Ising Hamiltonian**
3. Solves it using **QAOA** (Quantum Approximate Optimization Algorithm) on a quantum simulator
4. Adds **5 practical improvements** to QAOA (warm-start, adaptive penalties, multi-start, repair, explainability)
5. Wraps everything in an interactive **Portfolio Co-Pilot** web app

---

## 🎯 The WISER Challenge — What Was Asked

The WISER × Vanguard challenge asked us to build a system that:

| Requirement | Our Solution |
|---|---|
| Formulate portfolio optimization as QUBO | ✅ `src/quantum/qubo.py` — full derivation with budget, cardinality, max-weight penalties |
| Convert QUBO to Ising Hamiltonian | ✅ `src/quantum/ising.py` — exact J, h, offset derivation |
| Implement QAOA | ✅ `src/quantum/qaoa.py` — parameterized circuit, COBYLA optimizer |
| Classical baseline for comparison | ✅ `src/optimization/classical_optimizer.py` — CVXPY mean-variance |
| Benchmark quantum vs classical | ✅ `results/experiments/benchmark_summary.md` |
| Portfolio Co-Pilot prototype | ✅ Full React + FastAPI web app in `copilot/` |
| Explainable recommendations | ✅ `src/explainability/explanation_engine.py` |
| Reproducible experiments | ✅ All experiments use `RANDOM_SEED = 42` |
| Working demonstration | ✅ Live web app + demo video |

---

## 📊 Key Results

We tested our solvers on a 10-asset universe (AAPL, MSFT, NVDA, GOOGL, JPM, SPY, GLD, TLT, VNQ, USO) with risk aversion $\lambda = 2.0$, target cardinality $K=3$, and max weight $40\%$ (`results/experiments/benchmark_summary.md`, 20 seeds per QAOA depth):

| Solver | Scope / Raw Feasibility | Sharpe Ratio | Utility |
|---|---|---|---|
| **Classical MVO** | Continuous relaxation, no cardinality limit (4 assets) | **1.0615** | 0.179155 |
| **Brute-Force Best $K=3$** | Exact optimum over $\binom{10}{3}=120$ subsets (`AAPL, NVDA, GLD`) | **1.0547** | 0.177760 |
| Random Feasible $K=3$ | Uniform random $K=3$ + exact CVXPY weights (20 seeds) | 0.5648 ± 0.3381 | 0.082896 ± 0.052004 |
| Legacy Standard QAOA (20q) | **Infeasible**: raw weights sum to `2.0000` (not ranked) | — | — |
| Legacy Improved QAOA (20q) | Raw infeasible (`sum=1.7500`, `repair_max_delta=0.417`) | 1.0442 (post-repair) | — |
| **Select-K QAOA (`penalty_x`, 10q)** | `p=3` raw feasibility `41.8% ± 6.7%`, `P(best)=0.57%` | 0.9984 ± 0.0561 | gap 0.01467 ± 0.01370 |
| **Select-K QAOA (`xy` ring, 10q)** | `p=3` native raw feasibility **`100.0%`**, `P(best)=2.49%` | **1.0143 ± 0.0637** | gap 0.01012 ± 0.01500 |

**Key findings:**
- Replacing the 20-qubit weight-bits QUBO with **1-qubit-per-asset selection (`SelectKQAOASolver`) + exact CVXPY allocation (`allocate_subset`)** eliminates the broken `sum(w)=1` and `(w_i - w_max)^2` penalties.
- Under ideal simulation, the **Dicke + XY ring mixer** preserves $K=3$ natively in-circuit (`100%` raw feasibility vs. `41.8%` for `penalty_x` and `0%` raw feasibility for legacy 20-qubit QAOA).
- Against the fair $K=3$ baselines (Random Feasible Sharpe `0.5648` to Brute-Force Best Sharpe `1.0547`), `SelectKQAOASolver(xy, p=3)` reaches a shortlist-winner Sharpe of **`1.0143 ± 0.0637`** (**91.7%** of the Sharpe gap and **89.3%** of the utility gap above random feasible). Crucially, most of that portfolio quality comes from evaluating the top-5 sampled subsets with exact CVXPY (`allocate_subset`); the raw quantum approximation ratio `(E_mean_feas - E_sampled)/(E_mean_feas - E_min)` at shallow depth $p \in \{1..4\}$ is near zero (`+0.042` to `+0.054` for `xy`).

### Limitations

- **Simulator only:** All runs use local Qiskit Aer ideal simulation and a `FakeSherbrooke` noise model — no real quantum hardware was executed.
- **Single dataset:** Evaluated on one 10-asset historical dataset (2014–2026 Yahoo Finance log returns); performance on other universes or out-of-sample windows is untested.
- **Shallow circuit depth ($p \in \{1, 2, 3, 4\}$):** Deeper circuits become slow to simulate classically and accumulate heavy gate noise (under `FakeSherbrooke` noise at $p=1$, 10-qubit Dicke `StatePreparation` decomposes to >7,000 gates and raw feasibility drops from `100%` to `15.6%`).
- **QAOA near random at small $p$:** Raw QAOA expectation values remain close to uniform random sampling over feasible subsets (`AR ≈ 0.05` for `xy`), and for $n=10, K=3$ classical brute force over $\binom{10}{3}=120$ subsets finishes in ~1.2s, faster than QAOA simulation.

### Result Figures & Artifacts

| Figure | Location |
|---|---|
| Solver Metrics & Weights (6-panel) | `results/experiments/comparison_plot.png` |
| Efficient Frontier & Portfolios | `paper/figures/fig4_efficient_frontier.png` |
| Asset Correlation Heatmap | `paper/figures/fig5_correlation_heatmap.png` |
| Optimal Weights Allocation | `paper/figures/fig2_allocation_comparison.png` |
| Runtime & Qubit Scaling | `paper/figures/fig6_runtime_comparison.png` |
| Main Benchmark Report | `results/experiments/benchmark_summary.md` |
| Compiled Results Data | `experiments/results/benchmark_results.json` |

---

## 🔄 The 8-Phase Project Development Journey

This project was built step-by-step from raw financial data to a production-ready hybrid classical-quantum solver. You will see references to these phases throughout our source files, documentation, and diagrams:

*   **Phase 1 — Problem Definition & Asset Selection**: Defining the 10-asset universe (AAPL, MSFT, NVDA, GOOGL, JPM, SPY, GLD, TLT, VNQ, USO) to represent various market sectors (equities, bonds, commodities, real estate).
*   **Phase 2 — Ingestion & Preprocessing**: Processing raw price data from Yahoo Finance into daily log returns, calculating annualized covariance matrices, asset volatilities, and historical performance statistics.
*   **Phase 3 — Classical Baseline Formulation**: Setting up the continuous Markowitz Mean-Variance Optimization model as a benchmark.
*   **Phase 4 — Mathematical Formulation**: Delineating the risk-return utility function, risk aversion $\lambda$, and discrete boundary constraints.
*   **Phase 5 — QUBO Compilation**: Translating continuous constraints into binary variables using multi-bit discretization ($B$ bits per asset) and compiling quadratic boundary/budget penalty matrices.
*   **Phase 6 — Ising Hamiltonian Mapping**: Mapping the binary variables $x_i \in \{0, 1\}$ to quantum spin operators $Z_i \in \{-1, +1\}$ to compile the Cost Hamiltonian.
*   **Phase 7 — Standard QAOA Solver**: Setting up the parameterized quantum circuit (alternating cost/mixer layers) and executing VQC expectations on the Qiskit Aer simulator with classical COBYLA optimizer.
*   **Phase 8 — Improved Hybrid QAOA & Upgrades**: Developing the five performance upgrades (Warm-start, Adaptive penalties, Multi-start COBYLA, Simplex projection repair, and Explainability) to guarantee 100% feasibility and close the optimality gap.

---

## 🗂️ Project Structure

```
Quantum-Portfolio-Optimization-WISER/
│
├── 📁 src/                          # Core Python source code
│   ├── config/                      # Settings and constants
│   ├── data/                        # Data loading and preprocessing
│   ├── optimization/                # Classical optimizer, benchmark, evaluation
│   ├── quantum/                     # QUBO → Ising → QAOA → Improved QAOA
│   ├── explainability/              # Explanation engine + recommendation summary
│   ├── visualization/               # Portfolio and quantum plots
│   └── main.py                      # CLI entry point (run all 3 solvers)
│
├── 📁 copilot/                      # Portfolio Co-Pilot web application
│   ├── backend/app.py               # FastAPI REST API (11 endpoints)
│   ├── api/schemas.py               # Pydantic request/response models
│   └── frontend/                    # React + TypeScript + MUI frontend
│       └── src/pages/               # Dashboard, Builder, Comparison, Charts, AI
│
├── 📁 datasets/
│   ├── processed/                   # Ready-to-use CSV files (10 assets)
│   └── raw/yahoo_finance/           # Raw price CSVs
│
├── 📁 results/
│   ├── classical/                   # Efficient frontier, weights, correlation
│   ├── qaoa/                        # Convergence, energy landscape
│   ├── qubo/                        # QUBO matrix heatmap
│   ├── ising/                       # Ising model visualization
│   └── experiments/                 # Benchmark summary, comparison CSV, plots
│
├── 📁 experiments/
│   ├── baseline/                    # Classical baseline experiment configs
│   ├── improved_qaoa/               # Improved QAOA experiment configs
│   ├── comparison/                  # Head-to-head solver comparison
│   ├── scenario_analysis/           # Different market regime scenarios
│   └── results/                     # Aggregated JSON results
│
├── 📁 docs/                         # Full technical documentation (10 docs)
├── 📁 tests/                        # 282 core Python tests (+ 18 backend API tests, 27 frontend tests)
├── 📁 optimization/                 # Standalone classical optimizer module
├── 📁 paper/                        # Research paper (add your PDF here)
├── 📁 presentation/                 # Slides and diagrams (add your PPT here)
├── 📁 demo/                         # Screenshots and videos (add after recording)
│
├── start.bat                        # One-click launcher (Windows)
├── run_backend.bat                  # Backend only launcher
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

---

## 🚀 How to Run This Project

### Prerequisites

- Python 3.12
- Node.js 18+ and npm
- Git

### Step 1 — Clone and Set Up

```bash
git clone https://github.com/DadiBhagyavathi/Vanguard_Multi-Asset-Portfolio-Construction_Challenge_WISER.git
cd Vanguard_Multi-Asset-Portfolio-Construction_Challenge_WISER
```

Create and activate the virtual environment:

```bash
# Windows
py -3.12 -m venv .venv312
.venv312\Scripts\activate

# macOS / Linux
python3.12 -m venv .venv312
source .venv312/bin/activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install frontend dependencies:

```bash
cd copilot/frontend
npm install
cd ../..
```

### Step 2 — Generate Market or Demo Data

To build the real Yahoo Finance processed dataset in `datasets/processed/` (from `datasets/raw/yahoo_finance/`):

```bash
python scripts/preprocess_data.py
```

To generate synthetic offline demo data in `datasets/demo/` (without touching `datasets/processed/`):

```bash
python copilot/backend/generate_demo_data.py
```

### Step 3 — Start the Backend

Open a terminal and run:

```bash
.venv312\Scripts\python.exe -m uvicorn copilot.backend.app:app --reload --port 8000 --host 127.0.0.1
```

The API is now live at `http://localhost:8000`
- Swagger docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### Step 4 — Start the Frontend

Open a **second terminal** and run:

```bash
cd copilot/frontend
npm run dev
```

Open your browser at **`http://localhost:5173`** 🎉

### One-Click Launch (Windows only)

```bash
start.bat
```

This runs all steps automatically.

---

## 🧪 Running the Optimization Pipeline (CLI)

You can also run the optimization directly from the command line without the web app:

```bash
# Classical MVO
python src/main.py --mode classical --assets AAPL MSFT NVDA GOOGL JPM

# QAOA (quantum)
python src/main.py --mode qaoa --assets AAPL MSFT NVDA GOOGL JPM --p-layers 2 --shots 512

# Improved Hybrid QAOA
python src/main.py --mode hybrid --assets AAPL MSFT NVDA GOOGL JPM --cardinality 3

# Save results to JSON
python src/main.py --mode classical --output results/classical/my_run.json
```

---

## 🧪 Running Tests

```bash
# Core Python tests (282 tests)
python -m pytest tests/ -v

# Plus backend API tests (18 tests -> 300 Python tests total)
python -m pytest tests/ copilot/backend/tests/ -v

# Frontend tests (27 tests)
cd copilot/frontend
npm test
```

---



## 🔬 The Math (Quick Summary)

### Step 1 — Classical Problem
```
minimize   λ · wᵀΣw  −  μᵀw
subject to  Σwᵢ = 1,  wᵢ ≥ 0,  wᵢ ≤ 0.4
```

### Step 2 — QUBO Encoding
Each weight `wᵢ` is encoded with B bits: `wᵢ ≈ Σₖ 2^(-(k+1)) · xᵢₖ`

The full QUBO matrix is:
```
Q = Q_return + Q_risk + A·Q_budget + B·Q_cardinality + C·Q_max_weight
```

### Step 3 — Ising Conversion
```
xᵢ = (1 − sᵢ)/2  →  H(s) = Σᵢ<ⱼ Jᵢⱼ sᵢsⱼ + Σᵢ hᵢ sᵢ + offset
```

### Step 4 — QAOA Circuit
```
|ψ(γ,β)⟩ = U_B(βₚ) U_C(γₚ) … U_B(β₁) U_C(γ₁) |+⟩^N
```
Optimized with COBYLA to minimize `⟨ψ|H_C|ψ⟩`.

### Step 5 — Improvements & New Select-K Architecture
1. **Select-K + Exact CVXPY (`selection_qubo.py`, `selection_qaoa.py`)** — 1 qubit per asset with Dicke + XY ring mixer (or penalty + RX) and CVaR objective; exact weights solved via `allocate_subset()`.
2. **Legacy heuristic starting angles (`improved_qaoa.py`)** — `γ₀ = arcsin(√w_max)/p`, `β₀ = π/(4p)` sets initial COBYLA angles only (not Egger et al. 2021 state-rotation warm-start).
3. **Objective-bound penalty (`compute_selection_penalty`)** — `P = penalty_mult * (max|μ|/K + λ·max_i Σ_j|Σ_ij|/K²)`.
4. **Multi-start COBYLA** — multiple independent COBYLA runs, keep best.
5. **Explainability** — structured explanation + raw pre-repair feasibility logging (`raw_feasible`, `repaired`, `repair_max_delta`).

Full derivations in `docs/Mathematical_Formulation.md` and `docs/QUBO_Formulation.md`.

---

## 🌐 Co-Pilot Web App — Pages

| Page | URL | What you can do |
|---|---|---|
| **Dashboard** | `/` | See market data, price history, asset summary |
| **Portfolio Builder** | `/builder` | Configure and run any of the 3 solvers |
| **Comparison** | `/compare` | Run all 3 solvers at once and compare |
| **Charts** | `/charts` | Efficient frontier, correlation heatmap, price history |
| **AI Explanation** | `/explain` | Understand how each solver works & chat with the AI Co-Pilot |

---

## 🌐 API Endpoints

The backend exposes 11 REST endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | System health check |
| GET | `/api/v1/assets` | List all 10 assets with metadata |
| GET | `/api/v1/market-data` | Returns, volatilities, Sharpe ratios |
| GET | `/api/v1/price-history` | Historical prices (1m/3m/6m/1y/2y) |
| GET | `/api/v1/correlation` | Correlation matrix for selected assets |
| GET | `/api/v1/efficient-frontier` | Efficient frontier points |
| POST | `/api/v1/optimize/classical` | Run Classical MVO |
| POST | `/api/v1/optimize/qaoa` | Run QAOA |
| POST | `/api/v1/optimize/improved-qaoa` | Run Improved Hybrid QAOA |
| POST | `/api/v1/compare` | Run all 3 solvers and compare |
| GET | `/api/v1/explain/{solver}` | Get solver explanation |
| POST | `/api/v1/chat` | Chat with the context-informed Portfolio Co-Pilot |

Full API docs at `http://localhost:8000/docs` when the backend is running.

---

## 📦 Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Quantum SDK | **Qiskit 2.0** | Industry standard, Aer simulator built-in |
| Quantum backend | **Qiskit Aer** | Local simulation, no hardware needed |
| Classical optimizer | **CVXPY + CLARABEL** | Convex optimization, globally optimal |
| Scientific computing | **NumPy, SciPy** | Matrix operations, COBYLA optimizer |
| Web backend | **FastAPI** | Fast, auto-generates Swagger docs |
| Web frontend | **React + TypeScript + MUI** | Modern, responsive UI |
| Charts | **Plotly.js** | Interactive financial charts |
| Testing | **pytest + Vitest** | 300 Python (282 core + 18 API) + 27 frontend tests |

---

## 📋 WISER Deliverables Checklist

| # | Deliverable | Status | Location |
|---|---|---|---|
| D1 | Mathematical formulation | ✅ Complete | `docs/Mathematical_Formulation.md` |
| D2 | QUBO formulation | ✅ Complete | `src/quantum/qubo.py` + `docs/QUBO_Formulation.md` |
| D3 | Synthetic dataset | ✅ Complete | `datasets/processed/` (10 assets, 4 years) |
| D4 | Classical baseline | ✅ Complete | `src/optimization/classical_optimizer.py` |
| D5 | QAOA implementation | ✅ Complete | `src/quantum/qaoa.py` |
| D6 | Performance comparison | ✅ Complete | `results/experiments/benchmark_summary.md` |
| D7 | Portfolio Co-Pilot | ✅ Complete | `copilot/` (React + FastAPI) |
| D8 | Working demonstration | ✅ Complete | Live web app + demo video |
| D9 | GitHub repository | ✅ Complete | This repository |
| D10 | Presentation | ✅ Complete | [WISER_Vanguard_Project_PPT.pptx](presentation/PPT/WISER_Vanguard_Project_PPT.pptx) |
| D11 | Research paper | ✅ Complete | [Hybrid_QAOA_Portfolio_Optimization_Paper.pdf](paper/My_Research_Paper/Hybrid_QAOA_Portfolio_Optimization_Paper.pdf) |

---

## 🏆 How This Addresses the Evaluation Criteria

| Criterion | What We Did |
|---|---|
| **Speed** | Classical: 0.020s vs QAOA: 11.5s — documented in `results/experiments/execution_times.csv` |
| **Optimality** | Select-K QAOA (`xy`, p=3) Sharpe = 1.014 ± 0.064 vs Brute-Force Best K=3 = 1.055 and Random Feasible = 0.565 |
| **Scalability** | Tested 4, 5, 10 asset universes; QUBO scales as O(n×B) qubits |
| **Mathematical rigor** | Full QUBO derivation with 5 penalty terms in `docs/Mathematical_Formulation.md` |
| **Code quality** | 300 passing Python tests, modular architecture, type hints throughout |
| **Explainability** | Every allocation decision explained in natural language via `ExplanationEngine` |
| **Prototype** | Full 5-page web app with real-time optimization, charts, and export |
| **Presentation** | Complete slides in `presentation/PPT/` |

---

## 📊 Application Screenshots

Here are the interface previews of the Portfolio Co-Pilot application:

### 1. Market Intelligence Dashboard
![Market Intelligence Dashboard](demo/screenshots/dashboard.png)

### 2. Quantum Portfolio Builder
![Quantum Portfolio Builder](demo/screenshots/portfolio_builder.png)

### 3. Solver Comparison Dashboard
![Solver Comparison Dashboard](demo/screenshots/comparison.png)

### 4. Interactive Analytics & Frontier Charts
![Interactive Analytics & Frontier Charts](demo/screenshots/charts.png)

### 5. Explainability & AI Co-Pilot
![Explainability & AI Co-Pilot](demo/screenshots/ai_explanation.png)

---

## 🎥 Project Video Demonstration

The 11-minute system demonstration and code walkthrough is hosted on Google Drive for high-quality streaming:
👉 **[Watch the Portfolio Co-Pilot Video Demonstration (Google Drive)](https://drive.google.com/file/d/124rgH4lQunjtT_PNYsDdfg6R3ihD8L2P/view?usp=sharing)**

---

## 👥 Team

### Team Name: **DBQI**

1. **Dadi Bhagyavathi**
   * **Email**: dadilakshminarayana9@gmail.com
   * **Institution**: Prasad V Potluri Siddhartha Institute Of Technology, India
   * **Roles**: Research, Coding, Data Analysis, Mathematical Modeling, Project Management, Presentation Development, Web Application Development. 
   * **Description**: Led the hybrid classical-quantum solver integration, developed the FastAPI optimization backend endpoints, and formulated the active-set portfolio repair algorithms.

2. **Vasu Desik Kota**
   * **Email**: vdesik24@gmail.com
   * **Institution**: University of Europe for Applied Sciences, Germany - India
   * **Roles**: Research, Coding, Design, Frontend Interface Design, QUBO compilation, and Literature Synthesis.
   * **Description**: Architected the React user interface, designed the charts dashboards, mapped constraint bounds to penalty Hamiltonian coefficients, and led the final paper draft formatting.

**WISER Global Quantum + AI Program 2026**
Industry Partner: **Vanguard**

---

## 📄 License

See [LICENSE](LICENSE) for details.

---

## 🙏 References

1. Egger, D.J. et al. (2021). *Warm-starting quantum optimization*. Quantum, 5, 479.
2. Markowitz, H. (1952). *Portfolio Selection*. Journal of Finance, 7(1), 77–91.
3. Farhi, E. et al. (2014). *A Quantum Approximate Optimization Algorithm*. arXiv:1411.4028.
4. Lucas, A. (2014). *Ising formulations of many NP problems*. Frontiers in Physics, 2, 5.
5. Qiskit Documentation. https://docs.quantum.ibm.com/
