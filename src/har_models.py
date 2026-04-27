"""
HAR model implementations for realized volatility forecasting.

Implements:
  - Model A: Standard HAR (RV lags only)
  - Model B: Feature-engineered HAR (RV + VIX + KTS + JMP)

Both models use rolling 441-day estimation windows with z-score standardization
inside each window. Non-recursive forecasting uses target-aligned future predictors
(intentional look-ahead as per paper's non-recursive baseline setup).

Using arch.univariate.HARX for HAR model fitting — Context7 confirmed.
Custom rolling window loop — Context7 found no library equivalent for the
paper's specific non-recursive rolling forecast setup.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

from src.feature_engineering import standardize_within_window, inverse_transform_predictions
from src.utils import (
    ROLLING_WINDOW,
    compute_metrics,
    format_forecast_record,
    rolling_window_indices,
    run_residual_diagnostics,
    safe_ols_fit,
)

logger = logging.getLogger(__name__)

# Fast mode flag: set to True externally to use step=20 for quick validation
FAST_MODE: bool = False
FAST_ROLLING_STEP: int = 20

# Standard HAR feature columns
STD_HAR_FEATURES = ["RV_d", "RV_w", "RV_m"]

# Feature-engineered HAR feature columns
ENG_HAR_FEATURES = ["RV_d", "RV_w", "RV_m", "VIX_d", "VIX_w", "VIX_m", "KTS", "JMP"]


def fit_har_window(
    X_train_std: np.ndarray,
    y_train_std: np.ndarray,
) -> np.ndarray:
    """
    Fit a HAR-type OLS regression on standardized training data.

    Model: y = beta_0 + X @ beta + error

    Parameters
    ----------
    X_train_std : np.ndarray
        Standardized feature matrix (n_train, n_features).
    y_train_std : np.ndarray
        Standardized target vector (n_train,).

    Returns
    -------
    np.ndarray
        Coefficient vector [beta_0, beta_1, ..., beta_k] (n_features+1,).
    """
    X_with_const = np.column_stack([np.ones(len(X_train_std)), X_train_std])
    return safe_ols_fit(X_with_const, y_train_std)


def predict_har_window(
    X_test_std: np.ndarray,
    coeffs: np.ndarray,
) -> np.ndarray:
    """
    Generate predictions from a fitted HAR model.

    Parameters
    ----------
    X_test_std : np.ndarray
        Standardized test feature matrix (n_test, n_features).
    coeffs : np.ndarray
        Coefficient vector [beta_0, beta_1, ..., beta_k].

    Returns
    -------
    np.ndarray
        Predicted values in standardized space.
    """
    X_with_const = np.column_stack([np.ones(len(X_test_std)), X_test_std])
    return X_with_const @ coeffs


def run_har_rolling_forecast(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "RV",
    window: int = ROLLING_WINDOW,
    forecast_step: int = 5,
    model_name: str = "HAR",
    non_recursive: bool = True,
) -> pd.DataFrame:
    """
    Run rolling window HAR forecast over the full dataset.

    Non-recursive mode: uses target-aligned future predictor values x_{t+h}
    at the forecast date (intentional look-ahead per paper's baseline setup).

    Parameters
    ----------
    df : pd.DataFrame
        Modeling dataset with feature columns and target column.
    feature_cols : list[str]
        Feature column names to use.
    target_col : str
        Target column name (default 'RV').
    window : int
        Rolling estimation window size (default 441).
    forecast_step : int
        Step size between forecast origins (default 5 for non-recursive).
    model_name : str
        Model identifier for output records.
    non_recursive : bool
        If True, use target-aligned future predictors (paper's non-recursive setup).

    Returns
    -------
    pd.DataFrame
        Forecast records with columns: model, origin_date, target_date,
        horizon, actual_rv, predicted_rv, forecast_error.
    """
    X_all = df[feature_cols].values.astype(np.float64)
    y_all = df[target_col].values.astype(np.float64)
    dates = df.index

    n = len(df)
    records = []

    roll_step = FAST_ROLLING_STEP if FAST_MODE else 1
    indices = rolling_window_indices(n, window=window, step=roll_step)

    for train_start, train_end, forecast_idx in indices:
        if forecast_idx >= n:
            break

        X_train = X_all[train_start:train_end]
        y_train = y_all[train_start:train_end]

        # Standardize within training window
        X_train_std, y_train_std, _, x_mean, x_std, y_mean, y_std = standardize_within_window(
            X_train, y_train, X_train  # placeholder for X_test
        )

        # Fit model
        coeffs = fit_har_window(X_train_std, y_train_std)

        # Non-recursive: forecast at target date using target-aligned features
        # This intentionally uses future predictor values as per paper's setup
        if non_recursive:
            # Generate forecasts at 5-day increments from this origin
            for h in range(1, forecast_step + 1):
                target_idx = forecast_idx + h - 1
                if target_idx >= n:
                    break

                # Use target-aligned feature vector (non-recursive look-ahead)
                X_target = X_all[target_idx : target_idx + 1]
                X_target_std = (X_target - x_mean) / x_std

                y_pred_std = predict_har_window(X_target_std, coeffs)
                y_pred = inverse_transform_predictions(y_pred_std, y_mean, y_std)

                actual = y_all[target_idx]
                origin_date = dates[train_end - 1]
                target_date = dates[target_idx]

                records.append(
                    format_forecast_record(
                        model=model_name,
                        origin_date=origin_date,
                        target_date=target_date,
                        horizon=h,
                        actual_rv=float(actual),
                        predicted_rv=float(y_pred[0]),
                    )
                )
        else:
            # Single-step forecast at forecast_idx
            X_test = X_all[forecast_idx : forecast_idx + 1]
            X_test_std = (X_test - x_mean) / x_std

            y_pred_std = predict_har_window(X_test_std, coeffs)
            y_pred = inverse_transform_predictions(y_pred_std, y_mean, y_std)

            actual = y_all[forecast_idx]
            origin_date = dates[train_end - 1]
            target_date = dates[forecast_idx]

            records.append(
                format_forecast_record(
                    model=model_name,
                    origin_date=origin_date,
                    target_date=target_date,
                    horizon=1,
                    actual_rv=float(actual),
                    predicted_rv=float(y_pred[0]),
                )
            )

    return pd.DataFrame(records)


def run_full_sample_comparison(
    df_std: pd.DataFrame,
    df_eng: pd.DataFrame,
    window: int = ROLLING_WINDOW,
    forecast_step: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Run full-sample comparison between standard HAR and feature-engineered HAR.

    Experiment 1: Full-sample baseline test.

    Parameters
    ----------
    df_std : pd.DataFrame
        Standard HAR dataset (RV lags only).
    df_eng : pd.DataFrame
        Feature-engineered HAR dataset (RV + VIX + KTS + JMP).
    window : int
        Rolling estimation window size.
    forecast_step : int
        Forecast step size for non-recursive setup.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, dict]
        (forecasts_std, forecasts_eng, metrics_summary)
    """
    logger.info("Running standard HAR rolling forecast (full sample)...")
    forecasts_std = run_har_rolling_forecast(
        df_std,
        feature_cols=STD_HAR_FEATURES,
        model_name="HAR_standard",
        window=window,
        forecast_step=forecast_step,
        non_recursive=True,
    )

    logger.info("Running feature-engineered HAR rolling forecast (full sample)...")
    forecasts_eng = run_har_rolling_forecast(
        df_eng,
        feature_cols=ENG_HAR_FEATURES,
        model_name="HAR_engineered",
        window=window,
        forecast_step=forecast_step,
        non_recursive=True,
    )

    # Compute metrics
    metrics = {}
    for name, fc in [("HAR_standard", forecasts_std), ("HAR_engineered", forecasts_eng)]:
        if len(fc) == 0:
            logger.warning("No forecasts for %s", name)
            continue
        actual = fc["actual_rv"].values
        predicted = fc["predicted_rv"].values
        metrics[name] = compute_metrics(actual, predicted, scale_mse=True)

    return forecasts_std, forecasts_eng, metrics


def run_har_residual_diagnostics(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "RV",
    window: int = ROLLING_WINDOW,
) -> dict:
    """
    Run residual diagnostics on the HAR model using the first rolling window.

    Computes ADF tests on features, Omnibus/JB normality tests on residuals,
    Durbin-Watson statistic, and condition number.

    Parameters
    ----------
    df : pd.DataFrame
        Modeling dataset.
    feature_cols : list[str]
        Feature column names.
    target_col : str
        Target column name.
    window : int
        Training window size.

    Returns
    -------
    dict
        Diagnostic statistics.
    """
    X_all = df[feature_cols].values.astype(np.float64)
    y_all = df[target_col].values.astype(np.float64)

    # Use first full window
    X_train = X_all[:window]
    y_train = y_all[:window]

    X_train_std, y_train_std, _, x_mean, x_std, y_mean, y_std = standardize_within_window(
        X_train, y_train, X_train
    )

    coeffs = fit_har_window(X_train_std, y_train_std)
    X_with_const = np.column_stack([np.ones(len(X_train_std)), X_train_std])
    y_pred_std = X_with_const @ coeffs
    residuals = y_train_std - y_pred_std

    diagnostics = run_residual_diagnostics(
        residuals,
        feature_matrix=X_train_std,
        feature_names=feature_cols,
    )

    return diagnostics


def build_summary_table(metrics: dict) -> pd.DataFrame:
    """
    Build a summary comparison table from metrics dictionary.

    Analogous to the paper's Table 1 baseline comparison.

    Parameters
    ----------
    metrics : dict
        Dictionary mapping model names to metric dictionaries.

    Returns
    -------
    pd.DataFrame
        Summary table with models as rows and metrics as columns.
    """
    rows = []
    for model_name, m in metrics.items():
        row = {"Model": model_name}
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")
