"""
Generate Synthetic Demo Dataset
===============================
Creates synthetic demo market data files in ``datasets/demo/`` so the
Co-Pilot can be demoed without touching ``datasets/processed/`` (which holds
the real preprocessed Yahoo Finance data).

Run:
    python copilot/backend/generate_demo_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

# Write ONLY to datasets/demo/ so real processed Yahoo Finance data is never overwritten
OUTPUT_DIR = ROOT / "datasets" / "demo"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Asset universe
# ---------------------------------------------------------------------------

ASSETS = [
    {"Ticker": "AAPL",  "Asset_Name": "Apple Inc.",               "Asset_Class": "Equity",       "Sector": "Technology",        "Exchange": "NASDAQ"},
    {"Ticker": "MSFT",  "Asset_Name": "Microsoft Corp.",           "Asset_Class": "Equity",       "Sector": "Technology",        "Exchange": "NASDAQ"},
    {"Ticker": "NVDA",  "Asset_Name": "NVIDIA Corp.",              "Asset_Class": "Equity",       "Sector": "Technology",        "Exchange": "NASDAQ"},
    {"Ticker": "GOOGL", "Asset_Name": "Alphabet Inc.",             "Asset_Class": "Equity",       "Sector": "Communication",     "Exchange": "NASDAQ"},
    {"Ticker": "JPM",   "Asset_Name": "JPMorgan Chase & Co.",      "Asset_Class": "Equity",       "Sector": "Financials",        "Exchange": "NYSE"},
    {"Ticker": "SPY",   "Asset_Name": "SPDR S&P 500 ETF",          "Asset_Class": "ETF",          "Sector": "Broad Market",      "Exchange": "NYSE"},
    {"Ticker": "GLD",   "Asset_Name": "SPDR Gold Shares",          "Asset_Class": "Commodity ETF","Sector": "Commodities",       "Exchange": "NYSE"},
    {"Ticker": "TLT",   "Asset_Name": "iShares 20+ Year Treasury", "Asset_Class": "Bond ETF",     "Sector": "Fixed Income",      "Exchange": "NASDAQ"},
    {"Ticker": "VNQ",   "Asset_Name": "Vanguard Real Estate ETF",  "Asset_Class": "REIT ETF",     "Sector": "Real Estate",       "Exchange": "NYSE"},
    {"Ticker": "USO",   "Asset_Name": "United States Oil Fund",    "Asset_Class": "Commodity ETF","Sector": "Energy",            "Exchange": "NYSE"},
]

TICKERS = [a["Ticker"] for a in ASSETS]
N = len(TICKERS)

# ---------------------------------------------------------------------------
# Realistic expected returns (annualized)
# ---------------------------------------------------------------------------

EXPECTED_RETURNS = {
    "AAPL":  0.2241,
    "MSFT":  0.2087,
    "NVDA":  0.4512,
    "GOOGL": 0.1834,
    "JPM":   0.1423,
    "SPY":   0.1156,
    "GLD":   0.0823,
    "TLT":  -0.0312,
    "VNQ":   0.0934,
    "USO":   0.0612,
}

# ---------------------------------------------------------------------------
# Realistic covariance matrix (annualized)
# Based on approximate historical correlations 2020-2024
# ---------------------------------------------------------------------------

# Annualized volatilities
VOLS = {
    "AAPL":  0.2812,
    "MSFT":  0.2634,
    "NVDA":  0.5123,
    "GOOGL": 0.2745,
    "JPM":   0.2234,
    "SPY":   0.1823,
    "GLD":   0.1412,
    "TLT":   0.1534,
    "VNQ":   0.2012,
    "USO":   0.3845,
}

# Correlation matrix (symmetric, realistic)
CORR = np.array([
#  AAPL  MSFT  NVDA  GOOGL  JPM   SPY   GLD   TLT   VNQ   USO
  [1.00, 0.82, 0.68,  0.78, 0.52, 0.75, 0.05, -0.15, 0.42, 0.18],  # AAPL
  [0.82, 1.00, 0.65,  0.80, 0.55, 0.78, 0.03, -0.18, 0.44, 0.15],  # MSFT
  [0.68, 0.65, 1.00,  0.62, 0.42, 0.65, 0.02, -0.12, 0.35, 0.22],  # NVDA
  [0.78, 0.80, 0.62,  1.00, 0.50, 0.76, 0.04, -0.16, 0.41, 0.14],  # GOOGL
  [0.52, 0.55, 0.42,  0.50, 1.00, 0.72, 0.08, -0.10, 0.55, 0.25],  # JPM
  [0.75, 0.78, 0.65,  0.76, 0.72, 1.00, 0.06, -0.20, 0.62, 0.28],  # SPY
  [0.05, 0.03, 0.02,  0.04, 0.08, 0.06, 1.00,  0.25, 0.12, 0.32],  # GLD
  [-0.15,-0.18,-0.12,-0.16,-0.10,-0.20, 0.25,  1.00,-0.05,-0.08],  # TLT
  [0.42, 0.44, 0.35,  0.41, 0.55, 0.62, 0.12, -0.05, 1.00, 0.22],  # VNQ
  [0.18, 0.15, 0.22,  0.14, 0.25, 0.28, 0.32, -0.08, 0.22, 1.00],  # USO
])

# Build covariance matrix: Sigma_ij = corr_ij * vol_i * vol_j
vols_arr = np.array([VOLS[t] for t in TICKERS])
SIGMA = CORR * np.outer(vols_arr, vols_arr)

# Ensure positive semi-definite (add small regularization)
min_eig = np.linalg.eigvalsh(SIGMA).min()
if min_eig < 1e-8:
    SIGMA += (abs(min_eig) + 1e-6) * np.eye(N)

# ---------------------------------------------------------------------------
# Save files
# ---------------------------------------------------------------------------

# 1. Assets metadata
assets_df = pd.DataFrame(ASSETS)
assets_df.to_csv(OUTPUT_DIR / "assets.csv", index=False)
print(f"Saved: {OUTPUT_DIR / 'assets.csv'}")

# 2. Expected returns
mu_arr = np.array([EXPECTED_RETURNS[t] for t in TICKERS])
returns_df = pd.DataFrame({"Expected_Return": mu_arr}, index=TICKERS)
returns_df.index.name = "Ticker"
returns_df.to_csv(OUTPUT_DIR / "expected_returns.csv")
print(f"Saved: {OUTPUT_DIR / 'expected_returns.csv'}")

# 3. Covariance matrix
cov_df = pd.DataFrame(SIGMA, index=TICKERS, columns=TICKERS)
cov_df.to_csv(OUTPUT_DIR / "covariance_matrix.csv")
print(f"Saved: {OUTPUT_DIR / 'covariance_matrix.csv'}")

# 4. Synthetic price history (for charts)
rng = np.random.default_rng(42)
n_days = 1008  # ~4 years of trading days
dates = pd.bdate_range(end="2024-01-01", periods=n_days)

# Simulate correlated GBM
daily_mu = mu_arr / 252
daily_vol = vols_arr / np.sqrt(252)
L = np.linalg.cholesky(CORR)
z = rng.standard_normal((n_days, N))
corr_z = z @ L.T
log_returns = daily_mu + daily_vol * corr_z
prices = 100.0 * np.exp(np.cumsum(log_returns, axis=0))

prices_df = pd.DataFrame(prices, index=dates, columns=TICKERS)
prices_df.index.name = "Date"
prices_df.to_csv(OUTPUT_DIR / "price_history.csv")
print(f"Saved: {OUTPUT_DIR / 'price_history.csv'}")

# 5. Summary stats
summary = {
    "ticker": TICKERS,
    "expected_return": mu_arr.tolist(),
    "volatility": vols_arr.tolist(),
    "sharpe_ratio": ((mu_arr - 0.04) / vols_arr).tolist(),
}
summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUTPUT_DIR / "summary_stats.csv", index=False)
print(f"Saved: {OUTPUT_DIR / 'summary_stats.csv'}")

print("\nSample dataset generated successfully!")
print(f"Assets: {TICKERS}")
print(f"Output directory: {OUTPUT_DIR}")
