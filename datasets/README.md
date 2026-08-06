# Datasets

This directory contains all financial data used in the Quantum Portfolio Optimization project.
It is organized into three layers that mirror the data pipeline defined in `src/data/`.

---

## Directory Structure

```
datasets/
├── raw/                    Layer 1 — unmodified data as downloaded from source
│   ├── yahoo_finance/      Historical OHLCV price data fetched via yfinance
│   └── README.md
│
├── processed/              Layer 2 — statistical inputs ready for the optimizer
│   ├── assets.csv          Asset universe registry
│   ├── expected_returns.csv    Annualized return forecasts per asset
│   ├── covariance_matrix.csv   N×N return covariance matrix
│   ├── correlation_matrix.csv  N×N Pearson correlation matrix
│   ├── volatility.csv          Annualized standard deviation per asset
│   ├── transaction_costs.csv   Per-asset rebalancing cost estimates
│   └── README.md
│
├── synthetic/              Layer 3 — stress-test and scenario datasets
│   ├── scenarios/          Individual scenario files (bull, bear, crisis, etc.)
│   └── README.md
│
└── README.md               (this file)
```

---

## Data Pipeline Overview

```
Yahoo Finance API
      │
      ▼  src/data/loader.py → fetch_market_data()
datasets/raw/yahoo_finance/
      │
      ▼  src/data/preprocessor.py → compute_returns()
         src/data/preprocessor.py → compute_covariance_matrix()
         src/data/preprocessor.py → compute_expected_returns()
datasets/processed/
      │
      ├──► src/optimization/portfolio_model.py  (PortfolioInput)
      ├──► src/quantum/qubo.py                  (QUBO matrix construction)
      └──► src/visualization/portfolio_plots.py (correlation heatmap, frontier)

datasets/synthetic/scenarios/
      │
      └──► experiments/scenario_analysis/       (stress testing)
```

---

## Asset Universe

The project uses a curated universe of **publicly traded equities** drawn from major
US indices (S&P 500, NASDAQ-100). Assets are selected to provide:

- Coverage across multiple sectors (Technology, Healthcare, Financials, Energy, Consumer)
- Sufficient liquidity (large-cap, high average daily volume)
- Diverse correlation structure (not all assets move together)
- NISQ-era compatibility (universe size N ≤ 20 for quantum experiments)

The full asset registry is defined in `processed/assets.csv`.

---

## Data Sources

| Source | Access Method | License |
|---|---|---|
| Yahoo Finance | `yfinance` Python library | Public / free for research |

No proprietary, confidential, or Vanguard operational data is used.
All data is publicly available and permissible under the WISER program dataset requirements.
See `docs/Problem_Statement.md` §11 for the full dataset policy.

---

## Version Control Policy

| Folder | Committed to Git |
|---|---|
| `raw/yahoo_finance/` | No — excluded via `.gitignore` |
| `processed/*.csv` | Yes — headers only until populated |
| `synthetic/scenarios/` | Yes — generated files are small and reproducible |

Raw price data is excluded from git because:
1. Files can be large (multi-year daily OHLCV for 20 assets)
2. Data can always be regenerated deterministically from `src/data/loader.py`
3. Yahoo Finance terms of service discourage redistribution

To regenerate all data from scratch:

```bash
python src/data/loader.py
```

---

## Reproducibility

All data generation uses `RANDOM_SEED = 42` (defined in `src/config/settings.py`).
The full date range and asset list are also defined there:

```python
DATA_START_DATE = "2020-01-01"
DATA_END_DATE   = "2024-01-01"
DEFAULT_ASSETS  = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", ...]
```
