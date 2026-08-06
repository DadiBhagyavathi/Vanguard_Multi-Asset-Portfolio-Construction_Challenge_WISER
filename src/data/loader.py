"""
Data Loader
===========
Fetches and caches financial time series data from Yahoo Finance
and generates synthetic datasets for controlled experiments.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd


def fetch_market_data(
    assets: list[str],
    start_date: str,
    end_date: str,
    cache: bool = True,
) -> pd.DataFrame:
    """
    Fetch historical adjusted closing prices for the given assets.

    Args:
        assets: List of ticker symbols (e.g., ["AAPL", "MSFT"]).
        start_date: Start date in "YYYY-MM-DD" format.
        end_date: End date in "YYYY-MM-DD" format.
        cache: If True, save fetched data to datasets/raw/.

    Returns:
        DataFrame of shape (T, N) — dates × assets, adjusted close prices.
    """
    import yfinance as yf

    cache_path = os.path.join("datasets", "raw", f"{'_'.join(assets)}_{start_date}_{end_date}.csv")

    if cache and os.path.exists(cache_path):
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    data = yf.download(assets, start=start_date, end=end_date, auto_adjust=True, progress=False)
    prices = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data
    prices = prices[assets].dropna()

    if cache:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        prices.to_csv(cache_path)

    return prices


def generate_synthetic_data(
    n_assets: int,
    n_days: int,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic correlated asset price series via Geometric Brownian Motion.

    Args:
        n_assets: Number of synthetic assets.
        n_days: Number of trading days to simulate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame of shape (n_days, n_assets) — simulated price series.
    """
    rng = np.random.default_rng(seed)

    mu = rng.uniform(0.05, 0.20, size=n_assets) / 252
    sigma = rng.uniform(0.10, 0.35, size=n_assets) / np.sqrt(252)

    A = rng.standard_normal((n_assets, n_assets))
    cov = A @ A.T
    d = np.sqrt(np.diag(cov))
    corr = cov / np.outer(d, d)
    L = np.linalg.cholesky(corr)

    z = rng.standard_normal((n_days, n_assets))
    correlated_z = z @ L.T
    log_returns = mu + sigma * correlated_z

    prices = 100.0 * np.exp(np.cumsum(log_returns, axis=0))
    dates = pd.bdate_range(end="2024-01-01", periods=n_days)
    columns = [f"ASSET_{i+1}" for i in range(n_assets)]

    return pd.DataFrame(prices, index=dates, columns=columns)
