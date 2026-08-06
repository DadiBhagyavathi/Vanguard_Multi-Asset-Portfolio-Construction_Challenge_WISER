# Problem Statement

## Project Title

**Quantum-Enhanced Multi-Asset Portfolio Construction using Hybrid Classical–Quantum Optimization**

---

## Program

**WISER Global Quantum + AI Program 2026**
Industry Partner: **Vanguard**

---

## 1. Problem Overview

Multi-asset portfolio construction is a foundational problem in quantitative finance. The goal is to allocate capital across a universe of assets in a way that maximizes expected returns, controls portfolio risk, and satisfies a set of investment constraints — all simultaneously.

As the number of assets and constraints grows, the problem becomes computationally intractable for classical solvers due to the combinatorial explosion introduced by:

- **Transaction costs** — rebalancing incurs costs that erode realized returns
- **Diversification requirements** — minimum and maximum exposure per asset or sector
- **Sector exposure limits** — caps on concentration within any single industry
- **Liquidity constraints** — assets must be tradeable within acceptable market impact bounds
- **Regulatory policies** — compliance guardrails that restrict certain allocations

The cardinality-constrained variant — selecting exactly K assets from a universe of N — is NP-hard under classical computation. This is the specific problem class where quantum optimization offers a potential computational advantage.

---

## 2. Formal Problem Statement

**Given:**

| Input | Symbol | Description |
|---|---|---|
| Expected returns | `μ ∈ R^N` | Forecasted annualized return per asset |
| Covariance matrix | `Σ ∈ R^{N×N}` | Asset return covariance (risk structure) |
| Asset volatilities | `σ ∈ R^N` | Per-asset annualized standard deviation |
| Transaction costs | `c ∈ R^N` | Cost per unit of weight change per asset |
| Current portfolio | `w₀ ∈ R^N` | Existing allocation before rebalancing |
| Investment constraints | — | Budget, cardinality, sector caps, long-only |
| Investment goals | — | Target return, risk tolerance, turnover limit |

**Develop** a hybrid classical–quantum optimization system that recommends an optimal portfolio allocation `w*` while:

1. Maximizing expected utility (return minus risk penalty)
2. Minimizing transaction costs incurred during rebalancing
3. Satisfying all predefined investment guardrails

**The optimization pipeline:**

```
Inputs (Forecasts + Investment Goals)
            │
            ▼
  Optimization Solver
  (Objective Function + Constraints)
            │
            ▼
  Portfolio Allocation + Recommendation + Rationale
```

For the full mathematical derivation of each stage, see [`Mathematical_Formulation.md`](Mathematical_Formulation.md).

---

## 3. Objectives

The solution must simultaneously achieve the following objectives:

| # | Objective | Description |
|---|---|---|
| O1 | Maximize expected return | Allocate toward assets with higher forecasted returns |
| O2 | Minimize portfolio risk | Control variance via the covariance structure |
| O3 | Minimize transaction costs | Penalize large deviations from the current portfolio |
| O4 | Satisfy all constraints | Budget, cardinality, sector limits, long-only |
| O5 | Generate explainable recommendations | Every allocation decision must be justifiable |
| O6 | Compare classical vs. quantum | Benchmark QAOA against the classical baseline |

---

## 4. System Inputs

The optimization system receives the following inputs at runtime:

### 4.1 Financial Inputs

- **Expected returns** (`μ`) — annualized return forecast per asset, sourced from the synthetic dataset
- **Risk estimates** — asset volatilities (`σ`) and the full covariance matrix (`Σ`)
- **Asset correlations** — derived from `Σ`, used for diversification analysis
- **Transaction costs** (`c`) — per-asset cost vector representing bid-ask spread and market impact

### 4.2 Portfolio Constraints

- **Budget constraint** — portfolio weights must sum to 1: `Σ wᵢ = 1`
- **Long-only constraint** — no short positions: `wᵢ ≥ 0 ∀ i`
- **Cardinality constraint** — select exactly K assets: `Σ zᵢ = K`, `zᵢ ∈ {0,1}`
- **Sector exposure limits** — maximum allocation per sector group
- **Turnover limit** — maximum total weight change from current portfolio `w₀`

### 4.3 Investment Goals

- Target risk tolerance (risk-aversion parameter `λ`)
- Minimum acceptable expected return
- Maximum acceptable portfolio volatility
- Maximum acceptable turnover

For the QUBO encoding of each constraint, see [`Mathematical_Formulation.md`](Mathematical_Formulation.md) §3.

---

## 5. Expected Outputs

For every optimization run, the system must produce:

| Output | Description |
|---|---|
| Recommended allocation `w*` | Asset weights summing to 1 |
| Expected portfolio return | `μ_p = μᵀ w*` |
| Portfolio risk (volatility) | `σ_p = √(w*ᵀ Σ w*)` |
| Sharpe ratio | `(μ_p − r_f) / σ_p` |
| Portfolio turnover | `Σ |wᵢ* − w₀ᵢ|` |
| Transaction cost | `cᵀ |w* − w₀|` |
| Constraint satisfaction report | Pass/fail for each constraint |
| Portfolio rationale | Natural language explanation of the allocation |
| Classical vs. quantum comparison | Side-by-side metric table |

These outputs are computed by `src/optimization/evaluation.py` and surfaced through the Portfolio Co-Pilot (see [`Architecture.md`](Architecture.md)).

---

## 6. Required Deliverables

| # | Deliverable | Location in Repository |
|---|---|---|
| D1 | Mathematical formulation | `docs/Mathematical_Formulation.md` |
| D2 | Quantum-compatible QUBO formulation | `src/quantum/qubo.py` + `docs/Mathematical_Formulation.md` |
| D3 | Synthetic dataset | `datasets/synthetic/` + `src/data/loader.py` |
| D4 | Classical optimization baseline | `src/optimization/classical_optimizer.py` |
| D5 | Quantum optimization (QAOA) | `src/quantum/qaoa.py` |
| D6 | Performance comparison | `src/optimization/benchmark.py` + `experiments/` |
| D7 | Portfolio Co-Pilot prototype | `copilot/` |
| D8 | Working demonstration | `demo/` + live web app |
| D9 | GitHub repository | Root of this repository |
| D10 | Presentation | `presentation/` + `paper/` |

---

## 7. Optimization Requirements

The optimization model must account for all of the following simultaneously:

- **Expected returns** — the primary driver of the objective function
- **Portfolio risk** — controlled via the covariance matrix `Σ`
- **Transaction costs** — penalized in the objective to reflect real-world implementation
- **Investment constraints** — hard constraints encoded as QUBO penalty terms
- **Diversification** — enforced via cardinality and sector exposure limits
- **Portfolio guardrails** — turnover limits and long-only restrictions

The objective function takes the form:

```
maximize   μᵀw  −  λ · wᵀΣw  −  cᵀ|w − w₀|
subject to  Σ wᵢ = 1
            wᵢ ≥ 0   ∀ i
            Σ zᵢ = K
            wᵢ ≤ zᵢ,  zᵢ ∈ {0,1}
```

See [`Mathematical_Formulation.md`](Mathematical_Formulation.md) for the full derivation and QUBO encoding.

---

## 8. Validation Requirements

The quantum solution must be validated against the classical baseline before any comparison is reported:

1. **Classical validation** — the classical optimizer (`src/optimization/classical_optimizer.py`) must produce a feasible, optimal solution that satisfies all constraints
2. **Constraint verification** — both solutions are checked for hard constraint violations via `src/optimization/evaluation.py`
3. **Metric comparison** — all evaluation metrics (return, risk, Sharpe, turnover, transaction cost, runtime) are computed for both solvers using the same evaluation function
4. **Reproducibility** — all experiments use `RANDOM_SEED = 42` (set in `src/config/settings.py`) and are logged with full hyperparameter records

---

## 9. Portfolio Co-Pilot Requirements

The Portfolio Co-Pilot (`copilot/`) is an interactive decision support application. It must allow a user to:

| Capability | Description |
|---|---|
| Enter investment goals | Risk tolerance, target return, turnover limit |
| Define constraints | Cardinality K, sector caps, long-only toggle |
| Run classical optimization | Trigger `MeanVarianceOptimizer` via the API |
| Run quantum optimization | Trigger `QAOASolver` via the API |
| Compare results | Side-by-side metric table: classical vs. QAOA |
| Read explanations | Natural language rationale from `ExplanationEngine` |
| Understand constraint satisfaction | Per-constraint pass/fail report |

The Co-Pilot backend is implemented in `copilot/backend/app.py` (FastAPI). The API contract is defined in `copilot/api/schemas.py`. See [`API_Documentation.md`](API_Documentation.md) for endpoint specifications.

---

## 10. Evaluation Criteria

Solutions will be evaluated by the WISER program judges on the following dimensions:

| Criterion | What is assessed |
|---|---|
| **Speed** | Runtime of classical vs. quantum solver |
| **Optimality** | Solution quality relative to the true optimum |
| **Scalability** | Performance as N (number of assets) increases |
| **Mathematical formulation** | Rigor, completeness, and clarity of the QUBO derivation |
| **Clean implementation** | Code quality, modularity, test coverage |
| **Explainability** | Quality and clarity of portfolio rationale |
| **Prototype demonstration** | Co-Pilot usability and completeness |
| **Presentation quality** | Clarity of slides, narrative, and live demo |

---

## 11. Dataset Requirements

Only the following data sources are permitted:

- **Synthetic data** — programmatically generated using `src/data/loader.py` with controlled statistical properties
- **Anonymized data** — real data with all identifying information removed
- **Challenge-approved datasets** — any dataset explicitly approved by the WISER program

**Prohibited:** No confidential Vanguard operational data, proprietary market data, or non-public financial information may be included in the repository or used in experiments.

The synthetic dataset must include realistic:
- Expected return vector `μ`
- Covariance matrix `Σ` (with realistic correlation structure)
- Asset volatility vector `σ`
- Transaction cost vector `c`

See `datasets/README.md` and `src/data/loader.py` for dataset generation details.

---

## 12. Technology Requirements

The following technologies are permitted and used in this project:

| Layer | Technology |
|---|---|
| Quantum SDK | Qiskit (primary), PennyLane (secondary) |
| Quantum backend | Qiskit Aer simulator (default), IBM Quantum (optional) |
| Classical optimization | CVXPY, SciPy |
| Data processing | NumPy, pandas, scikit-learn |
| Web application | FastAPI (backend), React (frontend) |
| Visualization | Matplotlib, Plotly, Seaborn |

Noise-model simulations are supported via Qiskit Aer's noise models and are used in `experiments/scenario_analysis/` to assess QAOA robustness on near-term hardware.

---

## 13. Research Questions

This project addresses the following research questions, which are explored in detail in [`Research_Gaps.md`](Research_Gaps.md):

1. Can QAOA produce portfolio allocations competitive with classical mean-variance optimization?
2. At what problem size (number of assets N) does quantum advantage begin to emerge?
3. How sensitive is the QUBO solution quality to the choice of penalty coefficients A and B?
4. Does warm-starting QAOA from the classical solution improve convergence and solution quality?
5. How does QAOA performance degrade under realistic noise models?

---

## 14. Cross-References

| Topic | Document |
|---|---|
| Mathematical derivation | [`Mathematical_Formulation.md`](Mathematical_Formulation.md) |
| System architecture | [`Architecture.md`](Architecture.md) |
| Literature and prior work | [`Literature_Review.md`](Literature_Review.md) |
| Open research problems | [`Research_Gaps.md`](Research_Gaps.md) |
| API specification | [`API_Documentation.md`](API_Documentation.md) |
| Installation and usage | [`User_Guide.md`](User_Guide.md) |
| Full technical report | [`paper/paper.md`](../paper/paper.md) |
