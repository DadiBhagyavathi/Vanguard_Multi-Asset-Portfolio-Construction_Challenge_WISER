"""
Data Preprocessor
=================
Transforms raw price data into the statistical inputs required by the
optimization pipeline: returns, covariance matrix, and expected return vector.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def compute_returns(prices: pd.DataFrame, method: str = "log") -> pd.DataFrame:
    """
    Compute asset returns from price series.

    Args:
        prices: DataFrame of shape (T, N).
        method: "log" for log-returns or "simple" for arithmetic returns.

    Returns:
        DataFrame of shape (T-1, N).
    """
    if method == "log":
        return np.log(prices / prices.shift(1)).dropna()
    elif method == "simple":
        return prices.pct_change().dropna()
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'log' or 'simple'.")


def compute_covariance_matrix(returns: pd.DataFrame, method: str = "sample") -> np.ndarray:
    """
    Estimate the annualized covariance matrix of asset returns.

    Args:
        returns: DataFrame of shape (T, N).
        method: "sample" or "ledoit_wolf".

    Returns:
        ndarray of shape (N, N) — annualized covariance matrix.
    """
    if method == "ledoit_wolf":
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf()
        lw.fit(returns.values)
        return lw.covariance_ * TRADING_DAYS_PER_YEAR
    else:
        return returns.cov().values * TRADING_DAYS_PER_YEAR


def compute_expected_returns(returns: pd.DataFrame, method: str = "historical") -> np.ndarray:
    """
    Estimate annualized expected returns for each asset.

    Args:
        returns: DataFrame of shape (T, N).
        method: "historical" (annualized mean).

    Returns:
        ndarray of shape (N,) — annualized expected returns.
    """
    if method == "historical":
        return returns.mean().values * TRADING_DAYS_PER_YEAR
    else:
        raise NotImplementedError(f"Method '{method}' is not yet implemented.")
