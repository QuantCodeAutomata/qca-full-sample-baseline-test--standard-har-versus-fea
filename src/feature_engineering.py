"""
Feature engineering module for realized volatility forecasting.

Computes:
  - Daily realized volatility (RV_t)
  - Realized kurtosis (KTS_t)  [reconstructed from OCR-corrupted appendix]
  - Bipower variation (BV_t)
  - Jump variation (JMP_t)     [dimensional mismatch documented]
  - Daily/weekly/monthly lagged averages for RV and VIX

AMBIGUITY NOTES:
  1. KTS formula: reconstructed as KTS_t = N * sum(r^4) / (sum(r^2))^2
     because the paper's appendix was OCR-corrupted.
  2. JMP dimensional mismatch: RV_t is volatility-scaled (sqrt of variance)
     while BV_t is variance-scaled; JMP = RV - BV mixes units.
     Implemented as-is to match the paper's stated formula.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

N_FULL_DAY = 78  # Full-day 5-minute bar count (09:30–16:00 EST)
WEEKLY_WINDOW = 5   # Trading days in a week
MONTHLY_WINDOW = 22  # Trading days in a month


def compute_intraday_log_returns(spx_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 5-minute intraday log returns from SPX closing prices.

    r_{t,i} = ln(P_{t,i} / P_{t,i-1})

    Parameters
    ----------
    spx_df : pd.DataFrame
        DataFrame with 'close' column indexed by timezone-aware timestamps.

    Returns
    -------
    pd.DataFrame
        DataFrame with 'log_return' column, same index as input (first bar NaN).
    """
    df = spx_df[["close"]].copy()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    # First return of each day is cross-day; set to NaN
    # Use Series comparison to avoid DatetimeIndex.shift NullFrequencyError
    dates_series = pd.Series(df.index.normalize(), index=df.index)
    first_bar_mask = dates_series.values != np.roll(dates_series.values, 1)
    first_bar_mask[0] = True  # Always mark the very first bar
    df.loc[first_bar_mask, "log_return"] = np.nan
    return df


def compute_daily_rv(spx_df: pd.DataFrame) -> pd.Series:
    """
    Compute daily realized volatility from 5-minute intraday log returns.

    RV_t = sqrt((N / n) * sum_i r_{t,i}^2)

    where n is the observed number of intraday returns that day and
    N = 78 is the full-day count for 5-minute data (09:30–16:00 EST).

    Parameters
    ----------
    spx_df : pd.DataFrame
        DataFrame with 'close' column indexed by timezone-aware timestamps.

    Returns
    -------
    pd.Series
        Daily RV series indexed by date (timezone-naive).
    """
    df = compute_intraday_log_returns(spx_df)
    df = df.dropna(subset=["log_return"])

    # Group by trading date
    df["date"] = df.index.normalize().tz_localize(None)

    def _rv_day(group: pd.Series) -> float:
        r = group.values
        n = len(r)
        if n == 0:
            return np.nan
        # Annualization-free: RV = sqrt((N/n) * sum(r^2))
        return float(np.sqrt((N_FULL_DAY / n) * np.sum(r ** 2)))

    rv = df.groupby("date")["log_return"].apply(_rv_day)
    rv.name = "RV"
    return rv


def compute_realized_kurtosis(spx_df: pd.DataFrame) -> pd.Series:
    """
    Compute daily realized kurtosis from 5-minute intraday log returns.

    KTS_t = N * sum_i r_{t,i}^4 / (sum_i r_{t,i}^2)^2

    AMBIGUITY: This formula is reconstructed from an OCR-corrupted appendix.
    The standard realized kurtosis formula is N * sum(r^4) / (sum(r^2))^2,
    which is implemented here.

    Parameters
    ----------
    spx_df : pd.DataFrame
        DataFrame with 'close' column indexed by timezone-aware timestamps.

    Returns
    -------
    pd.Series
        Daily KTS series indexed by date (timezone-naive).
    """
    df = compute_intraday_log_returns(spx_df)
    df = df.dropna(subset=["log_return"])
    df["date"] = df.index.normalize().tz_localize(None)

    def _kts_day(group: pd.Series) -> float:
        r = group.values
        n = len(r)
        if n < 2:
            return np.nan
        sum_r4 = np.sum(r ** 4)
        sum_r2_sq = np.sum(r ** 2) ** 2
        if sum_r2_sq == 0:
            return np.nan
        # Reconstructed formula: KTS = N * sum(r^4) / (sum(r^2))^2
        return float(N_FULL_DAY * sum_r4 / sum_r2_sq)

    kts = df.groupby("date")["log_return"].apply(_kts_day)
    kts.name = "KTS"
    return kts


def compute_bipower_variation(spx_df: pd.DataFrame) -> pd.Series:
    """
    Compute daily bipower variation from 5-minute intraday log returns.

    BV_t = (pi/2) * sum_{i=2}^{N} |r_{t,i}| * |r_{t,i-1}|

    Parameters
    ----------
    spx_df : pd.DataFrame
        DataFrame with 'close' column indexed by timezone-aware timestamps.

    Returns
    -------
    pd.Series
        Daily BV series indexed by date (timezone-naive).
    """
    df = compute_intraday_log_returns(spx_df)
    df = df.dropna(subset=["log_return"])
    df["date"] = df.index.normalize().tz_localize(None)

    def _bv_day(group: pd.Series) -> float:
        r = group.values
        if len(r) < 2:
            return np.nan
        abs_r = np.abs(r)
        # sum of |r_i| * |r_{i-1}| for i=2..N
        bv = (np.pi / 2) * np.sum(abs_r[1:] * abs_r[:-1])
        return float(bv)

    bv = df.groupby("date")["log_return"].apply(_bv_day)
    bv.name = "BV"
    return bv


def compute_jump_variation(rv: pd.Series, bv: pd.Series) -> pd.Series:
    """
    Compute daily jump variation as the difference between RV and BV.

    JMP_t = RV_t - BV_t

    AMBIGUITY / DIMENSIONAL MISMATCH:
    RV_t is volatility-scaled (sqrt of variance) while BV_t is variance-scaled.
    The paper states JMP = RV - BV, which mixes units. Implemented as-is
    to faithfully replicate the paper's stated formula.

    Parameters
    ----------
    rv : pd.Series
        Daily realized volatility series.
    bv : pd.Series
        Daily bipower variation series.

    Returns
    -------
    pd.Series
        Daily JMP series indexed by date.
    """
    jmp = rv - bv
    jmp.name = "JMP"
    return jmp


def compute_rolling_average(series: pd.Series, window: int) -> pd.Series:
    """
    Compute rolling average over a specified window of trading days.

    Uses only past observations (shift by 1 to avoid look-ahead).

    Parameters
    ----------
    series : pd.Series
        Input daily series.
    window : int
        Number of trading days in the rolling window.

    Returns
    -------
    pd.Series
        Rolling average series (lagged by 1 day to avoid look-ahead).
    """
    # Rolling mean of the past `window` days, then shift by 1 to get t-1 value
    return series.rolling(window=window, min_periods=window).mean().shift(1)


def build_feature_matrix(
    rv: pd.Series,
    vix: pd.Series,
    kts: pd.Series,
    jmp: pd.Series,
    include_vix_kts_jmp: bool = True,
) -> pd.DataFrame:
    """
    Build the full feature matrix for HAR-type models.

    Constructs lagged daily, weekly (5-day), and monthly (22-day) averages
    for RV and optionally VIX, plus KTS and JMP.

    All features are lagged by 1 day relative to the target date to avoid
    look-ahead bias in the predictor date.

    Parameters
    ----------
    rv : pd.Series
        Daily realized volatility series.
    vix : pd.Series
        Daily VIX series aligned to trading dates.
    kts : pd.Series
        Daily realized kurtosis series.
    jmp : pd.Series
        Daily jump variation series.
    include_vix_kts_jmp : bool
        If True, include VIX, KTS, and JMP features (feature-engineered HAR).
        If False, include only RV lags (standard HAR).

    Returns
    -------
    pd.DataFrame
        Feature matrix with columns:
        RV_d, RV_w, RV_m, [VIX_d, VIX_w, VIX_m, KTS, JMP]
        All features are lagged (no look-ahead relative to predictor date).
    """
    features = {}

    # RV lags: daily (t-1), weekly (5-day avg ending t-1), monthly (22-day avg ending t-1)
    features["RV_d"] = rv.shift(1)
    features["RV_w"] = rv.rolling(window=WEEKLY_WINDOW, min_periods=WEEKLY_WINDOW).mean().shift(1)
    features["RV_m"] = rv.rolling(window=MONTHLY_WINDOW, min_periods=MONTHLY_WINDOW).mean().shift(1)

    if include_vix_kts_jmp:
        # VIX lags: daily (t-1), weekly (5-day avg ending t-1), monthly (22-day avg ending t-1)
        features["VIX_d"] = vix.shift(1)
        features["VIX_w"] = vix.rolling(window=WEEKLY_WINDOW, min_periods=WEEKLY_WINDOW).mean().shift(1)
        features["VIX_m"] = vix.rolling(window=MONTHLY_WINDOW, min_periods=MONTHLY_WINDOW).mean().shift(1)

        # KTS and JMP: lagged by 1 day
        features["KTS"] = kts.shift(1)
        features["JMP"] = jmp.shift(1)

    feat_df = pd.DataFrame(features, index=rv.index)
    return feat_df


def build_modeling_dataset(
    rv: pd.Series,
    vix: pd.Series,
    kts: pd.Series,
    jmp: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build complete modeling datasets for both standard and feature-engineered HAR.

    Drops early observations lacking sufficient 22-day history.
    The first usable date should be approximately 2014-06-02.

    Parameters
    ----------
    rv : pd.Series
        Daily realized volatility.
    vix : pd.Series
        Daily VIX aligned to trading dates.
    kts : pd.Series
        Daily realized kurtosis.
    jmp : pd.Series
        Daily jump variation.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (standard_har_df, feature_har_df)
        Each DataFrame has target column 'RV' plus feature columns.
        Rows with any NaN are dropped.
    """
    # Standard HAR features (RV lags only)
    feat_std = build_feature_matrix(rv, vix, kts, jmp, include_vix_kts_jmp=False)
    df_std = feat_std.copy()
    df_std["RV"] = rv
    df_std = df_std.dropna()

    # Feature-engineered HAR features (RV + VIX + KTS + JMP)
    feat_eng = build_feature_matrix(rv, vix, kts, jmp, include_vix_kts_jmp=True)
    df_eng = feat_eng.copy()
    df_eng["RV"] = rv
    df_eng = df_eng.dropna()

    # Validate first usable date
    if len(df_std) > 0:
        first_date = df_std.index[0]
        logger.info("Standard HAR first usable date: %s", first_date.date())
    if len(df_eng) > 0:
        first_date = df_eng.index[0]
        logger.info("Feature-engineered HAR first usable date: %s", first_date.date())

    return df_std, df_eng


def build_full_daily_features(
    spx_df: pd.DataFrame,
    vix_raw: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Full pipeline: from raw SPX intraday + VIX to daily feature series.

    Parameters
    ----------
    spx_df : pd.DataFrame
        SPX 5-minute intraday data with 'close' column.
    vix_raw : pd.Series
        Raw daily VIX series (may have gaps).

    Returns
    -------
    tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]
        (rv, vix_aligned, kts, bv, jmp)
    """
    rv = compute_daily_rv(spx_df)
    kts = compute_realized_kurtosis(spx_df)
    bv = compute_bipower_variation(spx_df)
    jmp = compute_jump_variation(rv, bv)

    # Align VIX to SPX trading dates
    from src.data_ingestion import align_vix_to_spx_dates
    vix_aligned = align_vix_to_spx_dates(rv.index, vix_raw)

    # Validate bar counts
    _validate_bar_counts(spx_df, rv)

    return rv, vix_aligned, kts, bv, jmp


def _validate_bar_counts(spx_df: pd.DataFrame, rv: pd.Series) -> None:
    """
    Validate that most trading days have close to N_FULL_DAY = 78 5-minute bars.

    Logs a warning for days with significantly fewer bars.
    """
    df = spx_df[["close"]].copy()
    idx = df.index
    if hasattr(idx, "tz") and idx.tz is not None:
        df["date"] = idx.normalize().tz_localize(None)
    else:
        df["date"] = idx.normalize()
    bar_counts = df.groupby("date")["close"].count()

    low_bar_days = bar_counts[bar_counts < N_FULL_DAY * 0.8]
    if len(low_bar_days) > 0:
        logger.warning(
            "%d trading days have fewer than %d bars (80%% of full day).",
            len(low_bar_days),
            N_FULL_DAY,
        )

    # N_FULL_DAY = 78 is the number of returns; price observations = 79 (09:30..16:00 inclusive)
    # Accept either 78 or 79 bars as "normal" (depends on whether open bar is included)
    normal_days = ((bar_counts == N_FULL_DAY) | (bar_counts == N_FULL_DAY + 1)).sum()
    logger.info(
        "Bar count validation: %d/%d days have %d or %d bars (normal).",
        normal_days,
        len(bar_counts),
        N_FULL_DAY,
        N_FULL_DAY + 1,
    )


def standardize_within_window(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: Optional[np.ndarray] = None,
) -> tuple:
    """
    Z-score standardize features and target within a rolling training window.

    Uses training means and standard deviations only to avoid look-ahead.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix (n_train, n_features).
    y_train : np.ndarray
        Training target vector (n_train,).
    X_test : np.ndarray
        Test feature matrix (n_test, n_features).
    y_test : np.ndarray, optional
        Test target vector (n_test,) for inverse-transform validation.

    Returns
    -------
    tuple
        (X_train_std, y_train_std, X_test_std, x_mean, x_std, y_mean, y_std)
        where x_mean, x_std, y_mean, y_std are training-window statistics.
    """
    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0, ddof=1)
    x_std = np.where(x_std == 0, 1.0, x_std)  # Avoid division by zero

    y_mean = float(y_train.mean())
    y_std = float(y_train.std(ddof=1))
    if y_std == 0:
        y_std = 1.0

    X_train_std = (X_train - x_mean) / x_std
    y_train_std = (y_train - y_mean) / y_std
    X_test_std = (X_test - x_mean) / x_std

    return X_train_std, y_train_std, X_test_std, x_mean, x_std, y_mean, y_std


def inverse_transform_predictions(
    y_pred_std: np.ndarray,
    y_mean: float,
    y_std: float,
) -> np.ndarray:
    """
    Inverse-transform standardized predictions back to original RV units.

    Parameters
    ----------
    y_pred_std : np.ndarray
        Standardized predictions.
    y_mean : float
        Training-window target mean.
    y_std : float
        Training-window target standard deviation.

    Returns
    -------
    np.ndarray
        Predictions in original RV units.
    """
    return y_pred_std * y_std + y_mean
