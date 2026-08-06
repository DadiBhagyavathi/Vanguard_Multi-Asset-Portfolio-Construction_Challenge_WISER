# Processed Data

This directory contains the statistical inputs that feed directly into the optimization pipeline.
All files are produced by `src/data/preprocessor.py` from the raw price data in `../raw/yahoo_finance/`.

These files represent the **complete input specification** for both the classical optimizer
(`src/optimization/classical_optimizer.py`) and the quantum QUBO formulation
(`src/quantum/qubo.py`). They correspond exactly to the mathematical inputs defined in
`docs/Problem_Statement.md` §4 and `docs/Mathematical_Formulation.md` §1.

---

## File Reference

### `assets.csv` — Asset Universe Registry

**Purpose:** The single source of truth for which assets are included in the optimization universe.
Every other processed file references tickers defined here.

**Schema:**

| Column | Type | Description |
|---|---|---|
| `Asset_ID` | Integer | Sequential identifier (1, 2, 3, ...) used as array index in numpy operations |
| `Ticker` | String | Exchange ticker symbol (e.g., `AAPL`, `MSFT`) — primary key across all processed files |
| `Asset_Name` | String | Full company name (e.g., `Apple Inc.`) |
| `Asset_Class` | String | Broad asset class: `Equity`, `ETF`, `REIT`, `Bond_ETF` |
| `Sector` | String | GICS sector classification (e.g., `Technology`, `Healthcare`, `Financials`) |
| `Exchange` | String | Listing exchange: `NASDAQ`, `NYSE`, `AMEX` |

**How it is populated:**
Manually curated based on the selected asset universe. Sector and exchange data
are sourced from Yahoo Finance metadata via `yfinance.Ticker(ticker).info`.

**Used by:**
- `src/data/preprocessor.py` — to validate that all tickers have price data
- `src/optimization/constraints.py` — `SectorConstraint` reads sector groupings from this file
- `src/explainability/explanation_engine.py` — sector labels appear in portfolio rationale
- `copilot/api/schemas.py` — asset metadata is returned in API responses

---

### `expected_returns.csv` — Annualized Return Forecasts

**Purpose:** The expected return vector `μ ∈ R^N` used in the optimization objective:
`maximize μᵀw − λ · wᵀΣw`

**Schema:**

| Column | Type | Description |
|---|---|---|
| `Ticker` | String | Asset ticker — foreign key to `assets.csv` |
| `Expected_Return` | Float | Annualized expected return as a decimal (e.g., `0.142` = 14.2% per year) |

**How it is computed:**
`src/data/preprocessor.py → compute_expected_returns(returns, method="historical")`

- **Historical method:** Annualized mean of daily log-returns × 252 trading days
- **CAPM method (future):** `r_f + β × (r_market − r_f)` using market beta

**Used by:**
- `src/optimization/portfolio_model.py` — loaded into `PortfolioInput.expected_returns`
- `src/quantum/qubo.py` — diagonal terms of the QUBO objective matrix
- `src/optimization/evaluation.py` — computing portfolio expected return `μ_p = μᵀw`

---

### `volatility.csv` — Annualized Asset Volatility

**Purpose:** The volatility vector `σ ∈ R^N` representing per-asset risk.
Used for risk reporting, constraint checking, and as a sanity check against
the diagonal of the covariance matrix (`σᵢ² = Σᵢᵢ`).

**Schema:**

| Column | Type | Description |
|---|---|---|
| `Ticker` | String | Asset ticker — foreign key to `assets.csv` |
| `Annualized_Volatility` | Float | Annualized standard deviation as a decimal (e.g., `0.287` = 28.7% per year) |

**How it is computed:**
`src/data/preprocessor.py → compute_returns()` then `std(returns) × √252`

**Relationship to covariance matrix:**
`Annualized_Volatility[i]² == covariance_matrix[i,i]` (within floating-point tolerance)

**Used by:**
- `src/optimization/evaluation.py` — individual asset risk reporting
- `src/explainability/explanation_engine.py` — "Asset X contributes Y% of portfolio risk"
- `src/visualization/portfolio_plots.py` — risk-return scatter plot

---

### `transaction_costs.csv` — Per-Asset Rebalancing Costs

**Purpose:** The transaction cost vector `c ∈ R^N` representing the cost of changing
the portfolio weight of each asset. Appears in the optimization objective as:
`minimize cᵀ|w* − w₀|`

**Schema:**

| Column | Type | Description |
|---|---|---|
| `Ticker` | String | Asset ticker — foreign key to `assets.csv` |
| `Transaction_Cost` | Float | Round-trip cost as a fraction of trade value (e.g., `0.001` = 10 basis points) |

**How it is estimated:**
Transaction costs are modeled as a fixed fraction of trade value, estimated from:
- Bid-ask spread (half-spread as one-way cost)
- Market impact (proportional to average daily volume)
- Brokerage commission (assumed negligible for large-cap equities)

For large-cap US equities, typical values range from 5–20 basis points (0.0005–0.002).

**How it is populated:**
`src/data/loader.py` computes bid-ask spread proxies from Yahoo Finance OHLCV data
using the Corwin-Schultz (2012) high-low spread estimator.

**Used by:**
- `src/optimization/portfolio_model.py` — loaded into `PortfolioInput.transaction_costs`
- `src/optimization/classical_optimizer.py` — penalized in the objective function
- `src/quantum/qubo.py` — encoded as a linear penalty term in the QUBO matrix
- `src/optimization/evaluation.py` — computing realized transaction cost of a solution

---

### `covariance_matrix.csv` — Asset Return Covariance Matrix

**Purpose:** The covariance matrix `Σ ∈ R^{N×N}` — the primary risk model.
Encodes both individual asset volatilities (diagonal) and pairwise co-movement (off-diagonal).
This is the most important input to the optimization: it determines the risk term `wᵀΣw`.

**Schema:**
A labeled N×N matrix. The first column (`Ticker`) is the row label.
The header row contains `Ticker` followed by all N asset tickers.

```
Ticker, AAPL,  MSFT,  GOOGL, ...
AAPL,   0.082, 0.041, 0.038, ...
MSFT,   0.041, 0.071, 0.035, ...
GOOGL,  0.038, 0.035, 0.094, ...
```

**Properties that must hold:**
- Symmetric: `Σᵢⱼ = Σⱼᵢ`
- Positive semi-definite: all eigenvalues ≥ 0
- Units: annualized (daily covariance × 252)

**How it is computed:**
`src/data/preprocessor.py → compute_covariance_matrix(returns, method="sample")`

- **Sample method:** `Σ = (1/(T-1)) × Rᵀ R` where R is the demeaned return matrix
- **Ledoit-Wolf method:** Shrinkage estimator from `sklearn.covariance.LedoitWolf`
  (more stable for small T / large N ratios)

**Used by:**
- `src/optimization/portfolio_model.py` — loaded into `PortfolioInput.covariance_matrix`
- `src/optimization/classical_optimizer.py` — quadratic term in CVXPY objective
- `src/quantum/qubo.py` — off-diagonal terms of the QUBO objective matrix
- `src/optimization/evaluation.py` — computing portfolio variance `σ²_p = wᵀΣw`

---

### `correlation_matrix.csv` — Asset Return Correlation Matrix

**Purpose:** The Pearson correlation matrix `ρ ∈ R^{N×N}` — a normalized view of `Σ`.
Used for visualization, diversification analysis, and explainability.
Not used directly in the optimization objective (covariance matrix is used instead).

**Schema:**
Same labeled N×N structure as `covariance_matrix.csv`.

```
Ticker, AAPL,  MSFT,  GOOGL, ...
AAPL,   1.000, 0.712, 0.658, ...
MSFT,   0.712, 1.000, 0.701, ...
GOOGL,  0.658, 0.701, 1.000, ...
```

**Properties that must hold:**
- All diagonal entries = 1.0
- All off-diagonal entries ∈ [-1.0, +1.0]
- Symmetric

**How it is computed:**
`ρᵢⱼ = Σᵢⱼ / (σᵢ × σⱼ)` — derived from `covariance_matrix.csv` and `volatility.csv`

**Used by:**
- `src/visualization/portfolio_plots.py → plot_correlation_matrix()` — heatmap figure
- `src/explainability/explanation_engine.py` — "Assets X and Y are highly correlated (ρ=0.71),
  so holding both provides limited diversification benefit"

---

## How to Regenerate All Processed Files

Once `src/data/loader.py` and `src/data/preprocessor.py` are implemented:

```bash
# Step 1: Fetch raw price data
python src/data/loader.py

# Step 2: Compute all processed statistics
python src/data/preprocessor.py

# Or run both via the main pipeline
python src/main.py --mode classical
```

All output files will be written to this directory, overwriting the header-only placeholders.

---

## Data Quality Checks

Before any processed file is used by the optimizer, `src/data/preprocessor.py` validates:

- No missing values (NaN) in any column
- Covariance matrix is positive semi-definite (all eigenvalues ≥ 0)
- All tickers in processed files exist in `assets.csv`
- `Annualized_Volatility[i]² ≈ covariance_matrix[i,i]` (within 1e-6 tolerance)
- All `Expected_Return` values are finite floats
- All `Transaction_Cost` values are positive and < 0.05 (5% cap)
