"""
Shared utilities for HAR realized volatility forecasting experiments.

Includes:
  - Forecast error metrics (MSE, MAPE)
  - Rolling window generation
  - Residual diagnostics (ADF, Omnibus, JB, DW, condition number)
  - Forecast output formatting
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.stattools import durbin_watson, omni_normtest, jarque_bera
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)

ROLLING_WINDOW = 441  # Paper-specified rolling estimation window


def compute_mse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Compute Mean Squared Error.

    Parameters
    ----------
    actual : np.ndarray
        Actual RV values.
    predicted : np.ndarray
        Predicted RV values.

    Returns
    -------
    float
        MSE value.
    """
    assert len(actual) == len(predicted), "actual and predicted must have same length"
    return float(np.mean((actual - predicted) ** 2))


def compute_mape(actual: np.ndarray, predicted: np.ndarray, eps: float = 1e-10) -> float:
    """
    Compute Mean Absolute Percentage Error.

    Parameters
    ----------
    actual : np.ndarray
        Actual RV values.
    predicted : np.ndarray
        Predicted RV values.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    float
        MAPE value (as a fraction, not percentage).
    """
    assert len(actual) == len(predicted), "actual and predicted must have same length"
    return float(np.mean(np.abs((actual - predicted) / (np.abs(actual) + eps))))


def compute_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    scale_mse: bool = True,
) -> dict:
    """
    Compute MSE and MAPE forecast metrics.

    Parameters
    ----------
    actual : np.ndarray
        Actual RV values.
    predicted : np.ndarray
        Predicted RV values.
    scale_mse : bool
        If True, also return display-scaled MSE * 10^6 for paper-style tables.

    Returns
    -------
    dict
        Dictionary with keys 'MSE', 'MAPE', and optionally 'MSE_scaled'.
    """
    mse = compute_mse(actual, predicted)
    mape = compute_mape(actual, predicted)
    result = {"MSE": mse, "MAPE": mape}
    if scale_mse:
        result["MSE_scaled"] = mse * 1e6
    return result


def rolling_window_indices(
    n: int,
    window: int = ROLLING_WINDOW,
    step: int = 1,
) -> list[tuple[int, int, int]]:
    """
    Generate rolling window (train_start, train_end, forecast_idx) index tuples.

    Parameters
    ----------
    n : int
        Total number of observations.
    window : int
        Training window size.
    step : int
        Step size between forecast origins.

    Returns
    -------
    list[tuple[int, int, int]]
        List of (train_start, train_end, forecast_idx) tuples.
    """
    indices = []
    for i in range(window, n, step):
        train_start = i - window
        train_end = i  # exclusive
        forecast_idx = i
        indices.append((train_start, train_end, forecast_idx))
    return indices


def run_residual_diagnostics(
    residuals: np.ndarray,
    feature_matrix: Optional[np.ndarray] = None,
    feature_names: Optional[list] = None,
) -> dict:
    """
    Run residual diagnostics on HAR model residuals.

    Includes:
    - Omnibus normality test
    - Jarque-Bera normality test
    - Durbin-Watson autocorrelation test
    - Condition number of feature matrix (if provided)
    - ADF stationarity tests on features (if provided)

    Parameters
    ----------
    residuals : np.ndarray
        Model residuals.
    feature_matrix : np.ndarray, optional
        Feature matrix for condition number and ADF tests.
    feature_names : list, optional
        Names of features for ADF test labeling.

    Returns
    -------
    dict
        Dictionary of diagnostic statistics and p-values.
    """
    diagnostics = {}

    # Omnibus normality test
    try:
        omni_stat, omni_pval = omni_normtest(residuals)
        diagnostics["omnibus_stat"] = float(omni_stat)
        diagnostics["omnibus_pval"] = float(omni_pval)
    except Exception as e:
        logger.warning("Omnibus test failed: %s", e)

    # Jarque-Bera normality test
    try:
        jb_stat, jb_pval, jb_skew, jb_kurt = jarque_bera(residuals)
        diagnostics["jarque_bera_stat"] = float(jb_stat)
        diagnostics["jarque_bera_pval"] = float(jb_pval)
        diagnostics["skewness"] = float(jb_skew)
        diagnostics["kurtosis"] = float(jb_kurt)
    except Exception as e:
        logger.warning("Jarque-Bera test failed: %s", e)

    # Durbin-Watson statistic
    try:
        dw = durbin_watson(residuals)
        diagnostics["durbin_watson"] = float(dw)
    except Exception as e:
        logger.warning("Durbin-Watson test failed: %s", e)

    # Condition number of feature matrix
    if feature_matrix is not None:
        try:
            cond_num = np.linalg.cond(feature_matrix)
            diagnostics["condition_number"] = float(cond_num)
        except Exception as e:
            logger.warning("Condition number computation failed: %s", e)

    # ADF stationarity tests on features
    if feature_matrix is not None and feature_names is not None:
        adf_results = {}
        for i, name in enumerate(feature_names):
            try:
                col = feature_matrix[:, i]
                col = col[~np.isnan(col)]
                if len(col) > 20:
                    adf_stat, adf_pval, *_ = adfuller(col, autolag="AIC")
                    adf_results[name] = {"stat": float(adf_stat), "pval": float(adf_pval)}
            except Exception as e:
                logger.warning("ADF test failed for %s: %s", name, e)
        diagnostics["adf_tests"] = adf_results

    return diagnostics


def format_forecast_record(
    model: str,
    origin_date: pd.Timestamp,
    target_date: pd.Timestamp,
    horizon: int,
    actual_rv: float,
    predicted_rv: float,
    subperiod: Optional[str] = None,
    regime_label: Optional[int] = None,
    regime_probs: Optional[np.ndarray] = None,
    recursive_structure: Optional[str] = None,
) -> dict:
    """
    Format a single forecast record for output.

    Parameters
    ----------
    model : str
        Model name.
    origin_date : pd.Timestamp
        Forecast origin date.
    target_date : pd.Timestamp
        Forecast target date.
    horizon : int
        Forecast horizon in trading days.
    actual_rv : float
        Actual realized volatility.
    predicted_rv : float
        Predicted realized volatility.
    subperiod : str, optional
        Subperiod label (pre-COVID, COVID, post-COVID).
    regime_label : int, optional
        Hard regime assignment.
    regime_probs : np.ndarray, optional
        Soft regime probability vector.
    recursive_structure : str, optional
        'single' or 'dual' for recursive experiments.

    Returns
    -------
    dict
        Forecast record dictionary.
    """
    record = {
        "model": model,
        "origin_date": origin_date,
        "target_date": target_date,
        "horizon": horizon,
        "actual_rv": actual_rv,
        "predicted_rv": predicted_rv,
        "forecast_error": actual_rv - predicted_rv,
    }
    if subperiod is not None:
        record["subperiod"] = subperiod
    if regime_label is not None:
        record["regime_label"] = regime_label
    if regime_probs is not None:
        for k, p in enumerate(regime_probs):
            record[f"regime_prob_{k}"] = float(p)
    if recursive_structure is not None:
        record["recursive_structure"] = recursive_structure
    return record


def subperiod_mask(
    dates: pd.DatetimeIndex,
    subperiod: str,
) -> pd.Series:
    """
    Return a boolean mask for a named subperiod.

    Subperiod boundaries (left-closed, right-open for first two; closed for last):
    - pre-COVID:  2014-06-02 <= date < 2018-05-21
    - COVID:      2018-05-21 <= date < 2020-09-29
    - post-COVID: 2020-09-29 <= date <= 2025-04-29

    AMBIGUITY: The paper states overlapping endpoints. A practical non-overlapping
    rule is used: left-closed/right-open for pre-COVID and COVID, closed for post-COVID.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Index of trading dates.
    subperiod : str
        One of 'pre-COVID', 'COVID', 'post-COVID'.

    Returns
    -------
    pd.Series
        Boolean mask aligned to dates.
    """
    boundaries = {
        "pre-COVID": ("2014-06-02", "2018-05-21"),
        "COVID": ("2018-05-21", "2020-09-29"),
        "post-COVID": ("2020-09-29", "2025-04-29"),
    }
    if subperiod not in boundaries:
        raise ValueError(f"Unknown subperiod: {subperiod}. Choose from {list(boundaries.keys())}")

    start, end = boundaries[subperiod]
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    if subperiod == "post-COVID":
        mask = (dates >= start_ts) & (dates <= end_ts)
    else:
        mask = (dates >= start_ts) & (dates < end_ts)

    return pd.Series(mask, index=dates)


def compute_smoothed_target(
    y_std: np.ndarray,
    window: int = 5,
) -> np.ndarray:
    """
    Compute 5-day moving average of standardized target for HMM/Mood-test input.

    y_tilde_t = (1/5) * sum_{j=0}^{4} y_{t-j}

    Parameters
    ----------
    y_std : np.ndarray
        Standardized target series within training window.
    window : int
        Moving average window (default 5 trading days).

    Returns
    -------
    np.ndarray
        Smoothed series (first window-1 values are NaN-filled with forward fill).
    """
    s = pd.Series(y_std)
    smoothed = s.rolling(window=window, min_periods=window).mean()
    # Forward-fill initial NaNs for HMM input
    smoothed = smoothed.bfill()
    return smoothed.values


def safe_ols_fit(
    X: np.ndarray,
    y: np.ndarray,
    ridge_alpha: float = 1.0,
) -> np.ndarray:
    """
    Fit OLS regression with ridge fallback if rank-deficient.

    AMBIGUITY: Ridge fallback penalty alpha=1.0 is chosen as a deterministic
    default because the paper does not specify one.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features), should include intercept column.
    y : np.ndarray
        Target vector (n_samples,).
    ridge_alpha : float
        Ridge penalty for fallback (default 1.0).

    Returns
    -------
    np.ndarray
        Coefficient vector (n_features,).
    """
    try:
        cond = np.linalg.cond(X)
        if cond > 1e12:
            raise np.linalg.LinAlgError(f"Condition number too high: {cond:.2e}")
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        return coeffs
    except np.linalg.LinAlgError:
        logger.debug("OLS rank-deficient; falling back to ridge (alpha=%.2f)", ridge_alpha)
        # Ridge: (X'X + alpha*I)^{-1} X'y
        XtX = X.T @ X
        Xty = X.T @ y
        n_feat = X.shape[1]
        coeffs = np.linalg.solve(XtX + ridge_alpha * np.eye(n_feat), Xty)
        return coeffs


def safe_wls_fit(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    min_effective_n: int = 10,
    ridge_alpha: float = 1.0,
) -> np.ndarray:
    """
    Fit weighted least squares regression with OLS fallback for sparse weights.

    AMBIGUITY: The paper does not define the sparsity threshold for WLS fallback.
    We use effective sample size = sum(weights)^2 / sum(weights^2) < min_effective_n.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features), should include intercept column.
    y : np.ndarray
        Target vector (n_samples,).
    weights : np.ndarray
        Non-negative weight vector (n_samples,).
    min_effective_n : int
        Minimum effective sample size before falling back to OLS.
    ridge_alpha : float
        Ridge penalty for rank-deficient fallback.

    Returns
    -------
    np.ndarray
        Coefficient vector (n_features,).
    """
    weights = np.maximum(weights, 0)
    w_sum = weights.sum()
    if w_sum == 0:
        logger.debug("All weights zero; falling back to OLS.")
        return safe_ols_fit(X, y, ridge_alpha)

    # Effective sample size
    eff_n = w_sum ** 2 / np.sum(weights ** 2)
    if eff_n < min_effective_n:
        logger.debug("Effective WLS sample size %.1f < %d; falling back to OLS.", eff_n, min_effective_n)
        return safe_ols_fit(X, y, ridge_alpha)

    # WLS: (X'WX)^{-1} X'Wy
    W = np.diag(weights / w_sum)
    XtW = X.T @ W
    XtWX = XtW @ X
    XtWy = XtW @ y
    try:
        cond = np.linalg.cond(XtWX)
        if cond > 1e12:
            raise np.linalg.LinAlgError(f"WLS condition number too high: {cond:.2e}")
        coeffs = np.linalg.solve(XtWX, XtWy)
        return coeffs
    except np.linalg.LinAlgError:
        logger.debug("WLS rank-deficient; falling back to ridge.")
        n_feat = X.shape[1]
        coeffs = np.linalg.solve(XtWX + ridge_alpha * np.eye(n_feat), XtWy)
        return coeffs
