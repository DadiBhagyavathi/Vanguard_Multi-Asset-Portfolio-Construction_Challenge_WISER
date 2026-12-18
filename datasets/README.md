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

---

## Note on NVDA Expected Return (`+0.5000` in `preprocessing_report.md`)

`datasets/processed/preprocessing_report.md` lists NVDA's annualized expected log return as `+0.5000`, which looks like an artificial cap at first glance. Investigation of `datasets/raw/yahoo_finance/NVDA.csv` (3,159 trading days from 2014-01-02 to 2026-07-27) confirms there is **no cap**:

- Split-adjusted `Adj_Close` rose from `0.373409` (2014-01-02) to `196.509995` (2026-07-27), giving cumulative log return $\ln(196.51 / 0.3734) = 6.265795$.
- Mean daily log return over 3,158 return days is `0.0019841024`.
- Annualized on a 252-day basis: `0.0019841024 * 252 = 0.49999380` (stored unrounded in `datasets/processed/expected_returns.csv`).
- Formatting `0.49999380` to 4 decimal places (`>+.4f`) rounds to `+0.5000` purely by coincidence.

Synthetic demo files (for offline UI demos) are generated into `datasets/demo/` via `copilot/backend/generate_demo_data.py` and never overwrite `datasets/processed/`.
