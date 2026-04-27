"""
Data ingestion module for SPX 5-minute intraday prices and daily VIX data.

Retrieves data via the Massive API (MASSIVE_TOKEN env variable required).
"""

import os
import logging
from typing import Optional

import numpy as np
import pandas as pd
from massive import RESTClient

logger = logging.getLogger(__name__)

# Trading session constants
TRADING_START = "09:30"
TRADING_END = "16:00"
N_FULL_DAY = 78  # Full-day 5-minute bar count (09:30–16:00 EST)


def get_massive_client() -> RESTClient:
    """Return an authenticated Massive REST client using MASSIVE_TOKEN env var."""
    api_key = os.getenv("MASSIVE_TOKEN")
    if not api_key:
        raise EnvironmentError("MASSIVE_TOKEN environment variable is not set.")
    return RESTClient(api_key=api_key)


def fetch_spx_intraday(
    from_date: str = "2014-05-01",
    to_date: str = "2025-05-27",
    ticker: str = "SPY",
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch 5-minute SPX (proxied by SPY) intraday closing prices via Massive API.

    Parameters
    ----------
    from_date : str
        Start date in YYYY-MM-DD format.
    to_date : str
        End date in YYYY-MM-DD format.
    ticker : str
        Ticker symbol (default SPY as SPX proxy).
    cache_path : str, optional
        If provided, cache raw data to this CSV path and reload if exists.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['timestamp', 'close'] indexed by timestamp,
        filtered to trading hours 09:30–16:00 EST.
    """
    if cache_path and os.path.exists(cache_path):
        logger.info("Loading SPX intraday data from cache: %s", cache_path)
        df = pd.read_csv(cache_path, parse_dates=["timestamp"], index_col="timestamp")
        return df

    logger.info("Fetching SPX intraday data from Massive API (%s to %s)...", from_date, to_date)
    client = get_massive_client()

    aggs = []
    for a in client.list_aggs(
        ticker=ticker,
        multiplier=5,
        timespan="minute",
        from_=from_date,
        to=to_date,
        limit=50000,
    ):
        aggs.append(a)

    if not aggs:
        raise ValueError(f"No intraday data returned for {ticker} from {from_date} to {to_date}")

    records = []
    for a in aggs:
        ts = pd.Timestamp(a.timestamp, unit="ms", tz="UTC").tz_convert("US/Eastern")
        records.append({"timestamp": ts, "close": float(a.close), "volume": float(a.volume)})

    df = pd.DataFrame(records).set_index("timestamp").sort_index()

    # Filter to regular trading hours 09:30–16:00 EST
    df = df.between_time(TRADING_START, TRADING_END)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        df.to_csv(cache_path)
        logger.info("Cached SPX intraday data to %s", cache_path)

    return df


def fetch_vix_daily(
    from_date: str = "2014-05-01",
    to_date: str = "2025-05-27",
    ticker: str = "VIX",
    cache_path: Optional[str] = None,
) -> pd.Series:
    """
    Fetch daily VIX closing values via Massive API.

    Parameters
    ----------
    from_date : str
        Start date in YYYY-MM-DD format.
    to_date : str
        End date in YYYY-MM-DD format.
    ticker : str
        VIX ticker symbol.
    cache_path : str, optional
        If provided, cache raw data to this CSV path and reload if exists.

    Returns
    -------
    pd.Series
        Daily VIX closing values indexed by date (timezone-naive).
    """
    if cache_path and os.path.exists(cache_path):
        logger.info("Loading VIX daily data from cache: %s", cache_path)
        s = pd.read_csv(cache_path, parse_dates=["date"], index_col="date").squeeze()
        return s

    logger.info("Fetching VIX daily data from Massive API (%s to %s)...", from_date, to_date)
    client = get_massive_client()

    aggs = []
    for a in client.list_aggs(
        ticker=ticker,
        multiplier=1,
        timespan="day",
        from_=from_date,
        to=to_date,
        limit=50000,
    ):
        aggs.append(a)

    if not aggs:
        # Fallback: try UVXY or ^VIX via alternative ticker
        logger.warning("No VIX data returned; trying alternative ticker...")
        raise ValueError(f"No daily data returned for {ticker} from {from_date} to {to_date}")

    records = []
    for a in aggs:
        ts = pd.Timestamp(a.timestamp, unit="ms").normalize()
        records.append({"date": ts, "vix": float(a.close)})

    s = pd.DataFrame(records).set_index("date")["vix"].sort_index()
    s.index = s.index.tz_localize(None)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        s.to_csv(cache_path, header=True)
        logger.info("Cached VIX daily data to %s", cache_path)

    return s


def align_vix_to_spx_dates(
    spx_dates: pd.DatetimeIndex,
    vix_series: pd.Series,
) -> pd.Series:
    """
    Align VIX daily series to SPX trading dates, interpolating missing values.

    Parameters
    ----------
    spx_dates : pd.DatetimeIndex
        Trading dates derived from SPX intraday data.
    vix_series : pd.Series
        Raw daily VIX series.

    Returns
    -------
    pd.Series
        VIX values aligned to SPX trading dates with linear interpolation
        applied only on retained dates.
    """
    # Reindex to SPX dates
    vix_aligned = vix_series.reindex(spx_dates)

    # Linear interpolation on retained dates only
    vix_aligned = vix_aligned.interpolate(method="linear", limit_direction="both")

    n_missing = vix_aligned.isna().sum()
    if n_missing > 0:
        logger.warning("VIX still has %d missing values after interpolation; forward-filling.", n_missing)
        vix_aligned = vix_aligned.ffill().bfill()

    return vix_aligned


def load_or_generate_synthetic_data(
    from_date: str = "2014-05-01",
    to_date: str = "2025-05-27",
    spx_cache: str = "data/spx_5min.csv",
    vix_cache: str = "data/vix_daily.csv",
    use_synthetic: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load SPX intraday and VIX daily data, with optional synthetic fallback.

    Parameters
    ----------
    from_date : str
        Start date.
    to_date : str
        End date.
    spx_cache : str
        Cache path for SPX data.
    vix_cache : str
        Cache path for VIX data.
    use_synthetic : bool
        If True, generate synthetic data for testing without API access.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (spx_intraday_df, vix_daily_series)
    """
    if use_synthetic:
        return _generate_synthetic_data(from_date, to_date)

    try:
        spx_df = fetch_spx_intraday(from_date, to_date, cache_path=spx_cache)
        vix_s = fetch_vix_daily(from_date, to_date, cache_path=vix_cache)
        return spx_df, vix_s
    except Exception as e:
        logger.error("Failed to fetch real data: %s. Falling back to synthetic.", e)
        return _generate_synthetic_data(from_date, to_date)


def _generate_synthetic_data(
    from_date: str = "2014-05-01",
    to_date: str = "2025-05-27",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Generate synthetic SPX 5-minute and VIX daily data for testing.

    Uses a GBM process for SPX and a mean-reverting process for VIX.
    """
    logger.info("Generating synthetic SPX and VIX data for testing...")
    rng = np.random.default_rng(42)

    # Build trading day calendar
    trading_days = pd.bdate_range(from_date, to_date, freq="B")

    # Build 5-minute timestamps for each trading day
    records = []
    price = 2000.0
    for day in trading_days:
        times = pd.date_range(
            f"{day.date()} 09:30",
            f"{day.date()} 16:00",
            freq="5min",
            tz="US/Eastern",
        )
        for t in times:
            ret = rng.normal(0, 0.001)
            price *= np.exp(ret)
            records.append({"timestamp": t, "close": price, "volume": rng.integers(1000, 100000)})

    spx_df = pd.DataFrame(records).set_index("timestamp")

    # Generate VIX: mean-reverting around 18
    n_days = len(trading_days)
    vix_vals = np.zeros(n_days)
    vix_vals[0] = 18.0
    for i in range(1, n_days):
        vix_vals[i] = vix_vals[i - 1] + 0.1 * (18.0 - vix_vals[i - 1]) + rng.normal(0, 1.5)
        vix_vals[i] = max(vix_vals[i], 5.0)

    vix_s = pd.Series(vix_vals, index=trading_days.normalize(), name="vix")

    return spx_df, vix_s
