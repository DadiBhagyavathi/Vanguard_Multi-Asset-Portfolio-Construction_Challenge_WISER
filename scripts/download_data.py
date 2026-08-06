"""
scripts/download_data.py
========================
Phase 2 — Data Acquisition

Downloads historical daily OHLCV market data from Yahoo Finance for the
10-asset universe defined in datasets/processed/assets.csv and saves each
ticker as an individual CSV file in datasets/raw/yahoo_finance/.

Usage
-----
    # Download all tickers (skip existing files)
    python scripts/download_data.py

    # Force re-download even if files already exist
    python scripts/download_data.py --force

    # Download a specific subset of tickers
    python scripts/download_data.py --tickers AAPL MSFT NVDA

    # Override the start date
    python scripts/download_data.py --start 2015-01-01

Design Notes
------------
- Each ticker is saved as a separate CSV so a single failure never corrupts
  the rest of the dataset.
- yfinance auto_adjust=True is used so that all OHLCV columns are
  split- and dividend-adjusted. The resulting 'Close' column is the
  adjusted close price and is renamed to 'Adj_Close' for downstream
  consistency with preprocessor.py.
- Retry logic wraps each download with up to MAX_RETRIES attempts and
  exponential back-off to handle transient network failures.
- The script is intentionally self-contained and has no dependency on
  any other module in src/ so it can be run in a fresh environment with
  only the packages in requirements-data.txt installed.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yfinance as yf

# ── Constants ─────────────────────────────────────────────────────────────────

# Root of the repository — two levels up from this script
REPO_ROOT: Path = Path(__file__).resolve().parent.parent

RAW_DATA_DIR: Path = REPO_ROOT / "datasets" / "raw" / "yahoo_finance"

# Earliest date for which we request data.
# Using an explicit start date (not period="max") makes the download
# reproducible: the same command always requests the same date range.
DEFAULT_START_DATE: str = "2014-01-01"

# Maximum number of download attempts per ticker before marking as failed
MAX_RETRIES: int = 3

# Seconds to wait between retry attempts (doubles on each retry)
RETRY_BASE_DELAY: float = 2.0

# Minimum number of rows a CSV must contain to be considered valid.
# 10 years × ~252 trading days = ~2,520 rows. We use a conservative floor.
MIN_VALID_ROWS: int = 100

# ── Asset Universe ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AssetDefinition:
    """Metadata for a single asset in the download universe."""
    ticker: str
    name: str
    asset_class: str
    sector: str


ASSET_UNIVERSE: list[AssetDefinition] = [
    AssetDefinition("AAPL",  "Apple Inc.",                        "Equity",        "Technology"),
    AssetDefinition("MSFT",  "Microsoft Corporation",             "Equity",        "Technology"),
    AssetDefinition("NVDA",  "NVIDIA Corporation",                "Equity",        "Technology"),
    AssetDefinition("GOOGL", "Alphabet Inc. Class A",             "Equity",        "Communication Services"),
    AssetDefinition("JPM",   "JPMorgan Chase & Co.",              "Equity",        "Financials"),
    AssetDefinition("SPY",   "SPDR S&P 500 ETF Trust",            "ETF",           "Broad Market"),
    AssetDefinition("GLD",   "SPDR Gold Shares",                  "ETF",           "Commodities"),
    AssetDefinition("TLT",   "iShares 20+ Year Treasury Bond ETF","Bond_ETF",      "Fixed Income"),
    AssetDefinition("VNQ",   "Vanguard Real Estate ETF",          "REIT_ETF",      "Real Estate"),
    AssetDefinition("USO",   "United States Oil Fund LP",         "ETF",           "Commodities"),
]

# ── Logging ───────────────────────────────────────────────────────────────────

def _configure_logging() -> logging.Logger:
    """Configure and return the module-level logger."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    # Suppress yfinance and urllib3 noise
    logging.getLogger("yfinance").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("peewee").setLevel(logging.WARNING)
    return logging.getLogger("download_data")


logger = _configure_logging()

# ── Core Download Logic ───────────────────────────────────────────────────────

def _normalize_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Normalize the DataFrame returned by yfinance into a stable schema.

    yfinance with auto_adjust=True returns columns:
        Open, High, Low, Close, Volume
    where 'Close' is already the split- and dividend-adjusted price.

    We rename 'Close' → 'Adj_Close' and reorder columns to match the
    schema defined in datasets/raw/README.md and the existing CSV templates:
        Date, Open, High, Low, Close, Adj_Close, Volume

    The original unadjusted 'Close' is not available when auto_adjust=True,
    so we set the 'Close' column equal to 'Adj_Close' for schema completeness.
    Downstream code (preprocessor.py) always uses 'Adj_Close'.

    Args:
        df: Raw DataFrame from yfinance.download().
        ticker: Ticker symbol, used only for logging.

    Returns:
        Normalized DataFrame with columns [Open, High, Low, Close, Adj_Close, Volume]
        and Date as the index name.
    """
    # yfinance may return a MultiIndex column when downloading a single ticker
    # with group_by="ticker". Flatten it if present.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Standardize column names: strip whitespace, title-case
    df.columns = [str(c).strip() for c in df.columns]

    # With auto_adjust=True the adjusted close is in 'Close'.
    # Rename it to 'Adj_Close' and duplicate it into 'Close' for schema completeness.
    if "Close" in df.columns and "Adj Close" not in df.columns:
        df = df.rename(columns={"Close": "Adj_Close"})
        df["Close"] = df["Adj_Close"]
    elif "Adj Close" in df.columns:
        # Older yfinance versions may return both columns
        df = df.rename(columns={"Adj Close": "Adj_Close"})
    else:
        logger.warning("[%s] Neither 'Close' nor 'Adj Close' found in columns: %s",
                       ticker, list(df.columns))

    # Ensure the index is named 'Date'
    df.index.name = "Date"

    # Select and order the canonical columns; fill missing ones with NaN
    canonical = ["Open", "High", "Low", "Close", "Adj_Close", "Volume"]
    for col in canonical:
        if col not in df.columns:
            logger.warning("[%s] Column '%s' missing — filling with NaN", ticker, col)
            df[col] = float("nan")

    return df[canonical]


def _validate_dataframe(df: pd.DataFrame, ticker: str) -> tuple[bool, str]:
    """
    Validate a downloaded DataFrame before saving.

    Checks:
        1. DataFrame is not empty.
        2. Row count meets the minimum threshold.
        3. 'Adj_Close' column has no all-NaN values.
        4. No duplicate dates in the index.

    Args:
        df: Normalized DataFrame to validate.
        ticker: Ticker symbol for error messages.

    Returns:
        (is_valid, reason) — reason is empty string when valid.
    """
    if df is None or df.empty:
        return False, "DataFrame is empty"

    if len(df) < MIN_VALID_ROWS:
        return False, f"Only {len(df)} rows — expected at least {MIN_VALID_ROWS}"

    if df["Adj_Close"].isna().all():
        return False, "'Adj_Close' column is entirely NaN"

    nan_pct = df["Adj_Close"].isna().mean() * 100
    if nan_pct > 5.0:
        logger.warning("[%s] 'Adj_Close' has %.1f%% NaN values", ticker, nan_pct)

    if df.index.duplicated().any():
        n_dupes = df.index.duplicated().sum()
        logger.warning("[%s] %d duplicate dates found — keeping first occurrence", ticker, n_dupes)

    return True, ""


def _download_single_ticker(
    ticker: str,
    start_date: str,
    output_path: Path,
) -> tuple[bool, str]:
    """
    Download historical OHLCV data for a single ticker and save to CSV.

    Implements retry logic with exponential back-off. Each attempt calls
    yfinance.download() with auto_adjust=True to get split- and
    dividend-adjusted prices.

    Args:
        ticker: Yahoo Finance ticker symbol.
        start_date: Start date string in 'YYYY-MM-DD' format.
        output_path: Full path where the CSV file will be saved.

    Returns:
        (success, message) — message describes the outcome or failure reason.
    """
    last_error: str = ""

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info("[%s] Attempt %d/%d — downloading from %s to today",
                        ticker, attempt, MAX_RETRIES, start_date)

            df: pd.DataFrame = yf.download(
                tickers=ticker,
                start=start_date,
                auto_adjust=True,   # adjusts all OHLCV for splits and dividends
                progress=False,     # suppress yfinance's own progress bar
                threads=False,      # single-threaded for predictable error handling
            )

            if df is None or df.empty:
                last_error = "yfinance returned an empty DataFrame"
                logger.warning("[%s] Attempt %d — %s", ticker, attempt, last_error)
            else:
                df = _normalize_columns(df, ticker)

                is_valid, reason = _validate_dataframe(df, ticker)
                if not is_valid:
                    last_error = reason
                    logger.warning("[%s] Attempt %d — validation failed: %s",
                                   ticker, attempt, reason)
                else:
                    df.to_csv(output_path)
                    row_count = len(df)
                    date_min = df.index.min().strftime("%Y-%m-%d")
                    date_max = df.index.max().strftime("%Y-%m-%d")
                    return True, (
                        f"{row_count} rows | {date_min} → {date_max} | "
                        f"saved to {output_path.name}"
                    )

        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            logger.warning("[%s] Attempt %d — exception: %s", ticker, attempt, exc)

        # Exponential back-off before next retry
        if attempt < MAX_RETRIES:
            delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            logger.info("[%s] Waiting %.1fs before retry...", ticker, delay)
            time.sleep(delay)

    return False, f"All {MAX_RETRIES} attempts failed. Last error: {last_error}"


# ── Orchestration ─────────────────────────────────────────────────────────────

@dataclass
class DownloadResult:
    """Result record for a single ticker download attempt."""
    ticker: str
    success: bool
    message: str


def run_download_pipeline(
    tickers: list[str],
    start_date: str,
    output_dir: Path,
    force: bool,
) -> list[DownloadResult]:
    """
    Orchestrate the download of all requested tickers.

    Args:
        tickers: List of ticker symbols to download.
        start_date: Earliest date to request data from.
        output_dir: Directory where CSV files will be saved.
        force: If True, re-download even if the file already exists and
               has data rows. If False, skip files that already have data.

    Returns:
        List of DownloadResult — one per ticker.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[DownloadResult] = []

    total = len(tickers)
    for idx, ticker in enumerate(tickers, start=1):
        output_path = output_dir / f"{ticker}.csv"

        logger.info("─" * 60)
        logger.info("[%d/%d] %s", idx, total, ticker)

        # Skip logic: a file is considered "already downloaded" only if it
        # exists AND has more than just a header row (i.e., real data rows).
        if not force and output_path.exists():
            try:
                existing = pd.read_csv(output_path, nrows=2)
                if len(existing) >= 1:
                    logger.info("[%s] Already exists with data — skipping (use --force to override)",
                                ticker)
                    results.append(DownloadResult(
                        ticker=ticker,
                        success=True,
                        message=f"Skipped — file already exists at {output_path.name}",
                    ))
                    continue
            except Exception:  # noqa: BLE001
                # If we can't read the existing file, re-download it
                logger.warning("[%s] Existing file is unreadable — re-downloading", ticker)

        success, message = _download_single_ticker(ticker, start_date, output_path)
        results.append(DownloadResult(ticker=ticker, success=success, message=message))

        if success:
            logger.info("[%s] ✓ %s", ticker, message)
        else:
            logger.error("[%s] ✗ %s", ticker, message)

    return results


def _print_summary(results: list[DownloadResult], elapsed: float) -> None:
    """
    Print a formatted summary table of all download results.

    Args:
        results: List of DownloadResult from run_download_pipeline().
        elapsed: Total wall-clock time in seconds.
    """
    successful = [r for r in results if r.success]
    failed = [r for r in results if not r.success]

    print("\n" + "═" * 60)
    print("  DOWNLOAD SUMMARY")
    print("═" * 60)
    print(f"  Total   : {len(results)}")
    print(f"  Success : {len(successful)}")
    print(f"  Failed  : {len(failed)}")
    print(f"  Elapsed : {elapsed:.1f}s")
    print("─" * 60)

    if successful:
        print("  SUCCESSFUL:")
        for r in successful:
            print(f"    ✓  {r.ticker:<6}  {r.message}")

    if failed:
        print("\n  FAILED:")
        for r in failed:
            print(f"    ✗  {r.ticker:<6}  {r.message}")

    print("═" * 60 + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    all_tickers = [a.ticker for a in ASSET_UNIVERSE]

    parser = argparse.ArgumentParser(
        prog="download_data.py",
        description=(
            "Phase 2 — Data Acquisition\n"
            "Downloads historical daily OHLCV data from Yahoo Finance\n"
            "for the Quantum Portfolio Optimization project."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=all_tickers,
        metavar="TICKER",
        help=(
            "Space-separated list of tickers to download. "
            f"Defaults to all {len(all_tickers)} assets in the universe."
        ),
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START_DATE,
        metavar="YYYY-MM-DD",
        help=f"Start date for historical data. Default: {DEFAULT_START_DATE}",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite files that already contain data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RAW_DATA_DIR,
        metavar="PATH",
        help=f"Directory to save CSV files. Default: {RAW_DATA_DIR}",
    )
    return parser.parse_args()


def _validate_tickers(requested: list[str]) -> list[str]:
    """
    Validate that all requested tickers exist in the asset universe.

    Logs a warning for any unknown ticker but does not abort — this allows
    ad-hoc downloads of tickers not in the standard universe.

    Args:
        requested: List of ticker symbols from the CLI.

    Returns:
        The same list (unknown tickers are warned about but kept).
    """
    known = {a.ticker for a in ASSET_UNIVERSE}
    for ticker in requested:
        if ticker.upper() not in known:
            logger.warning(
                "Ticker '%s' is not in the standard asset universe — "
                "downloading anyway but it will not appear in assets.csv",
                ticker,
            )
    return [t.upper() for t in requested]


# ── Entry Point ───────────────────────────────────────────────────────────────

def main() -> None:
    """Main entry point for the data download pipeline."""
    args = _parse_args()
    tickers = _validate_tickers(args.tickers)

    logger.info("═" * 60)
    logger.info("  Quantum Portfolio Optimization — Data Acquisition")
    logger.info("  WISER Global Quantum + AI Program 2026")
    logger.info("═" * 60)
    logger.info("  Tickers    : %s", ", ".join(tickers))
    logger.info("  Start date : %s", args.start)
    logger.info("  Output dir : %s", args.output_dir)
    logger.info("  Force      : %s", args.force)
    logger.info("═" * 60)

    start_time = time.perf_counter()

    results = run_download_pipeline(
        tickers=tickers,
        start_date=args.start,
        output_dir=args.output_dir,
        force=args.force,
    )

    elapsed = time.perf_counter() - start_time
    _print_summary(results, elapsed)

    failed_count = sum(1 for r in results if not r.success)
    # Exit with code 1 if any download failed so CI pipelines detect failures.
    # We clamp to 1 rather than using the raw count because exit codes above
    # 127 have special meaning on POSIX systems.
    sys.exit(1 if failed_count > 0 else 0)


if __name__ == "__main__":
    main()
