"""
Phase 2B: Preprocessing Pipeline
Converts raw Yahoo Finance OHLCV CSVs into clean financial datasets
for portfolio optimization.

Outputs (datasets/processed/):
  - daily_returns.csv        : daily log returns, wide format (Date x Ticker)
  - expected_returns.csv     : annualised mean log return per ticker
  - volatility.csv           : annualised volatility per ticker
  - covariance_matrix.csv    : annualised covariance matrix (N x N)
  - correlation_matrix.csv   : Pearson correlation matrix (N x N)
  - transaction_costs.csv    : round-trip transaction cost per ticker
  - preprocessing_report.md  : data quality & statistics report
"""

from __future__ import annotations

import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "datasets" / "raw" / "yahoo_finance"
OUT_DIR = ROOT / "datasets" / "processed"

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "JPM", "SPY", "GLD", "TLT", "VNQ", "USO"]
TRADING_DAYS = 252

# Round-trip transaction costs (bps → fraction): equities 10 bps, ETFs 5 bps
TRANSACTION_COSTS: dict[str, float] = {
    "AAPL": 0.0010, "MSFT": 0.0010, "NVDA": 0.0010,
    "GOOGL": 0.0010, "JPM": 0.0010,
    "SPY": 0.0005, "GLD": 0.0005, "TLT": 0.0005,
    "VNQ": 0.0005, "USO": 0.0005,
}


# ---------------------------------------------------------------------------
# Load & align prices
# ---------------------------------------------------------------------------
def load_prices() -> pd.DataFrame:
    frames = {}
    for ticker in TICKERS:
        df = pd.read_csv(RAW_DIR / f"{ticker}.csv", parse_dates=["Date"])
        df = df.set_index("Date").sort_index()
        frames[ticker] = df["Adj_Close"]

    prices = pd.DataFrame(frames)
    prices = prices.dropna(how="all")
    return prices


# ---------------------------------------------------------------------------
# Compute returns & statistics
# ---------------------------------------------------------------------------
def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna()


def annualised_returns(log_returns: pd.DataFrame) -> pd.Series:
    return log_returns.mean() * TRADING_DAYS


def annualised_volatility(log_returns: pd.DataFrame) -> pd.Series:
    return log_returns.std() * np.sqrt(TRADING_DAYS)


def annualised_covariance(log_returns: pd.DataFrame) -> pd.DataFrame:
    return log_returns.cov() * TRADING_DAYS


def correlation_matrix(log_returns: pd.DataFrame) -> pd.DataFrame:
    return log_returns.corr()


# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------
def save_daily_returns(log_returns: pd.DataFrame) -> None:
    log_returns.index = log_returns.index.strftime("%Y-%m-%d")
    log_returns.index.name = "Date"
    log_returns.to_csv(OUT_DIR / "daily_returns.csv", float_format="%.8f")


def save_expected_returns(ann_returns: pd.Series) -> None:
    ann_returns.rename("Expected_Return").rename_axis("Ticker").to_csv(
        OUT_DIR / "expected_returns.csv", float_format="%.8f", header=True
    )


def save_volatility(ann_vol: pd.Series) -> None:
    ann_vol.rename("Annualized_Volatility").rename_axis("Ticker").to_csv(
        OUT_DIR / "volatility.csv", float_format="%.8f", header=True
    )


def save_matrix(df: pd.DataFrame, filename: str) -> None:
    df.index.name = "Ticker"
    df.to_csv(OUT_DIR / filename, float_format="%.8f")


def save_transaction_costs() -> None:
    pd.Series(TRANSACTION_COSTS, name="Transaction_Cost").rename_axis("Ticker").to_csv(
        OUT_DIR / "transaction_costs.csv", float_format="%.6f", header=True
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def save_report(
    prices: pd.DataFrame,
    log_returns: pd.DataFrame,
    ann_returns: pd.Series,
    ann_vol: pd.Series,
    ann_cov: pd.DataFrame,
) -> None:
    missing = prices.isna().sum()
    sharpe = ann_returns / ann_vol

    stats_rows = "\n".join(
        f"| {t:<6} | {ann_returns[t]:>+.4f} | {ann_vol[t]:>.4f} | {sharpe[t]:>+.4f} |"
        for t in TICKERS
    )

    corr = correlation_matrix(log_returns)
    # highest off-diagonal pair
    corr_vals = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    top_corr = corr_vals.abs().idxmax()

    report = textwrap.dedent(f"""\
        # Preprocessing Report
        Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

        ## Data Range
        - Start : {prices.index.min().date()}
        - End   : {prices.index.max().date()}
        - Trading days (prices) : {len(prices)}
        - Trading days (returns): {len(log_returns)}

        ## Missing Values (price rows)
        {missing.to_string()}

        ## Annualised Statistics (log returns, 252-day basis)
        | Ticker | Exp. Return | Volatility | Sharpe (rf=0) |
        |--------|-------------|------------|---------------|
        {stats_rows}

        ## Covariance Matrix (diagonal = variance)
        {ann_cov.to_string(float_format=lambda x: f"{x:.6f}")}

        ## Highest Correlation Pair
        {top_corr[0]} — {top_corr[1]}: {corr.loc[top_corr]:+.4f}

        ## Output Files
        - daily_returns.csv
        - expected_returns.csv
        - volatility.csv
        - covariance_matrix.csv
        - correlation_matrix.csv
        - transaction_costs.csv
    """)

    (OUT_DIR / "preprocessing_report.md").write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("Loading prices...")
    prices = load_prices()
    print(f"  {len(prices)} trading days | {len(prices.columns)} tickers")

    print("Computing log returns...")
    log_returns = compute_log_returns(prices)

    ann_returns = annualised_returns(log_returns)
    ann_vol = annualised_volatility(log_returns)
    ann_cov = annualised_covariance(log_returns)

    print("Saving outputs...")
    save_daily_returns(log_returns)
    save_expected_returns(ann_returns)
    save_volatility(ann_vol)
    save_matrix(ann_cov, "covariance_matrix.csv")
    save_matrix(correlation_matrix(log_returns), "correlation_matrix.csv")
    save_transaction_costs()
    save_report(prices, log_returns, ann_returns, ann_vol, ann_cov)

    print("Done. Outputs written to datasets/processed/")
    print("\nExpected returns (annualised):")
    print(ann_returns.to_string(float_format=lambda x: f"{x:+.4f}"))
    print("\nAnnualised volatility:")
    print(ann_vol.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
