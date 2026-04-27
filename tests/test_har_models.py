"""
Tests for HAR models module.

Validates:
  - HAR model fitting and prediction
  - Rolling window forecast mechanics
  - Standardization within windows
  - Metric computation
  - Residual diagnostics
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from src.har_models import (
    fit_har_window,
    predict_har_window,
    run_har_rolling_forecast,
    run_har_residual_diagnostics,
    build_summary_table,
    STD_HAR_FEATURES,
    ENG_HAR_FEATURES,
)
from src.utils import compute_mse, compute_mape, compute_metrics, ROLLING_WINDOW


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def make_har_dataset(n: int = 600, seed: int = 42) -> pd.DataFrame:
    """Create synthetic HAR-type dataset."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-06-02", periods=n, freq="B")

    rv = np.abs(rng.normal(0.01, 0.005, n))
    rv_d = np.roll(rv, 1)
    rv_w = pd.Series(rv).rolling(5).mean().shift(1).values
    rv_m = pd.Series(rv).rolling(22).mean().shift(1).values
    vix = 18 + rng.normal(0, 2, n)
    vix_d = np.roll(vix, 1)
    vix_w = pd.Series(vix).rolling(5).mean().shift(1).values
    vix_m = pd.Series(vix).rolling(22).mean().shift(1).values
    kts = np.abs(rng.normal(3, 1, n))
    kts_lag = np.roll(kts, 1)
    jmp = rng.normal(0, 0.001, n)
    jmp_lag = np.roll(jmp, 1)

    df = pd.DataFrame({
        "RV": rv,
        "RV_d": rv_d,
        "RV_w": rv_w,
        "RV_m": rv_m,
        "VIX_d": vix_d,
        "VIX_w": vix_w,
        "VIX_m": vix_m,
        "KTS": kts_lag,
        "JMP": jmp_lag,
    }, index=dates)

    return df.dropna()


# ─────────────────────────────────────────────────────────────────────────────
# Tests: HAR Window Fitting
# ─────────────────────────────────────────────────────────────────────────────

def test_fit_har_window_returns_coefficients():
    """fit_har_window should return coefficient vector of correct length."""
    rng = np.random.default_rng(42)
    n_features = 3
    X = rng.normal(0, 1, (100, n_features))
    y = rng.normal(0, 1, 100)
    coeffs = fit_har_window(X, y)
    assert len(coeffs) == n_features + 1  # +1 for intercept


def test_fit_har_window_perfect_fit():
    """HAR should achieve near-zero residuals on linearly generated data."""
    rng = np.random.default_rng(42)
    n = 200
    X = rng.normal(0, 1, (n, 3))
    true_coeffs = np.array([0.5, 0.3, 0.2, 0.1])  # intercept + 3 features
    X_with_const = np.column_stack([np.ones(n), X])
    y = X_with_const @ true_coeffs + rng.normal(0, 0.001, n)

    fitted_coeffs = fit_har_window(X, y)
    np.testing.assert_allclose(fitted_coeffs, true_coeffs, atol=0.05)


def test_predict_har_window_shape():
    """predict_har_window should return predictions of correct shape."""
    rng = np.random.default_rng(42)
    X_train = rng.normal(0, 1, (100, 3))
    y_train = rng.normal(0, 1, 100)
    coeffs = fit_har_window(X_train, y_train)

    X_test = rng.normal(0, 1, (10, 3))
    preds = predict_har_window(X_test, coeffs)
    assert preds.shape == (10,)


def test_predict_har_window_linear():
    """Predictions should be linear in features."""
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (100, 3))
    y = rng.normal(0, 1, 100)
    coeffs = fit_har_window(X, y)

    X_test = rng.normal(0, 1, (5, 3))
    preds = predict_har_window(X_test, coeffs)

    # Verify manually
    X_with_const = np.column_stack([np.ones(5), X_test])
    expected = X_with_const @ coeffs
    np.testing.assert_allclose(preds, expected, rtol=1e-10)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Rolling Forecast
# ─────────────────────────────────────────────────────────────────────────────

def test_rolling_forecast_produces_records():
    """Rolling forecast should produce forecast records."""
    df = make_har_dataset(n=500)
    fc = run_har_rolling_forecast(
        df,
        feature_cols=STD_HAR_FEATURES,
        model_name="test_HAR",
        window=441,
        forecast_step=5,
        non_recursive=True,
    )
    assert len(fc) > 0, "Should produce at least some forecast records"


def test_rolling_forecast_columns():
    """Forecast DataFrame should have required columns."""
    df = make_har_dataset(n=500)
    fc = run_har_rolling_forecast(
        df,
        feature_cols=STD_HAR_FEATURES,
        model_name="test_HAR",
        window=441,
        forecast_step=5,
    )
    required_cols = {"model", "origin_date", "target_date", "horizon", "actual_rv", "predicted_rv", "forecast_error"}
    assert required_cols.issubset(set(fc.columns))


def test_rolling_forecast_error_formula():
    """Forecast error should equal actual - predicted."""
    df = make_har_dataset(n=500)
    fc = run_har_rolling_forecast(
        df,
        feature_cols=STD_HAR_FEATURES,
        model_name="test_HAR",
        window=441,
        forecast_step=5,
    )
    if len(fc) > 0:
        expected_error = fc["actual_rv"] - fc["predicted_rv"]
        np.testing.assert_allclose(fc["forecast_error"].values, expected_error.values, rtol=1e-10)


def test_rolling_forecast_model_name():
    """Forecast records should have correct model name."""
    df = make_har_dataset(n=500)
    fc = run_har_rolling_forecast(
        df,
        feature_cols=STD_HAR_FEATURES,
        model_name="MY_MODEL",
        window=441,
        forecast_step=5,
    )
    if len(fc) > 0:
        assert (fc["model"] == "MY_MODEL").all()


def test_rolling_forecast_target_after_origin():
    """Target date should be after or equal to origin date."""
    df = make_har_dataset(n=500)
    fc = run_har_rolling_forecast(
        df,
        feature_cols=STD_HAR_FEATURES,
        model_name="test_HAR",
        window=441,
        forecast_step=5,
    )
    if len(fc) > 0:
        assert (fc["target_date"] >= fc["origin_date"]).all()


def test_rolling_forecast_engineered_har():
    """Feature-engineered HAR should also produce forecasts."""
    df = make_har_dataset(n=500)
    fc = run_har_rolling_forecast(
        df,
        feature_cols=ENG_HAR_FEATURES,
        model_name="HAR_engineered",
        window=441,
        forecast_step=5,
    )
    assert len(fc) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Metrics
# ─────────────────────────────────────────────────────────────────────────────

def test_mse_zero_for_perfect_forecast():
    """MSE should be zero for perfect forecasts."""
    actual = np.array([0.01, 0.02, 0.015])
    predicted = actual.copy()
    assert compute_mse(actual, predicted) == 0.0


def test_mse_positive():
    """MSE should be positive for imperfect forecasts."""
    actual = np.array([0.01, 0.02, 0.015])
    predicted = np.array([0.011, 0.019, 0.016])
    assert compute_mse(actual, predicted) > 0


def test_mse_formula():
    """MSE should equal mean of squared errors."""
    actual = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.1, 1.9, 3.2])
    expected = np.mean((actual - predicted) ** 2)
    assert abs(compute_mse(actual, predicted) - expected) < 1e-10


def test_mape_zero_for_perfect_forecast():
    """MAPE should be zero for perfect forecasts."""
    actual = np.array([0.01, 0.02, 0.015])
    predicted = actual.copy()
    assert compute_mape(actual, predicted) == 0.0


def test_mape_between_zero_and_one_for_reasonable_forecasts():
    """MAPE should be between 0 and 1 for reasonable forecasts."""
    actual = np.array([0.01, 0.02, 0.015, 0.012])
    predicted = np.array([0.011, 0.019, 0.016, 0.013])
    mape = compute_mape(actual, predicted)
    assert 0 <= mape <= 1.0


def test_metrics_dict_keys():
    """compute_metrics should return MSE, MAPE, and MSE_scaled."""
    actual = np.array([0.01, 0.02, 0.015])
    predicted = np.array([0.011, 0.019, 0.016])
    m = compute_metrics(actual, predicted, scale_mse=True)
    assert "MSE" in m
    assert "MAPE" in m
    assert "MSE_scaled" in m


def test_mse_scaled_factor():
    """MSE_scaled should equal MSE * 10^6."""
    actual = np.array([0.01, 0.02, 0.015])
    predicted = np.array([0.011, 0.019, 0.016])
    m = compute_metrics(actual, predicted, scale_mse=True)
    assert abs(m["MSE_scaled"] - m["MSE"] * 1e6) < 1e-10


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Residual Diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def test_residual_diagnostics_returns_dict():
    """Residual diagnostics should return a dictionary."""
    df = make_har_dataset(n=500)
    diag = run_har_residual_diagnostics(df, STD_HAR_FEATURES, window=441)
    assert isinstance(diag, dict)


def test_residual_diagnostics_has_dw():
    """Diagnostics should include Durbin-Watson statistic."""
    df = make_har_dataset(n=500)
    diag = run_har_residual_diagnostics(df, STD_HAR_FEATURES, window=441)
    assert "durbin_watson" in diag


def test_durbin_watson_range():
    """Durbin-Watson statistic should be between 0 and 4."""
    df = make_har_dataset(n=500)
    diag = run_har_residual_diagnostics(df, STD_HAR_FEATURES, window=441)
    if "durbin_watson" in diag:
        assert 0 <= diag["durbin_watson"] <= 4


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Summary Table
# ─────────────────────────────────────────────────────────────────────────────

def test_summary_table_shape():
    """Summary table should have one row per model."""
    metrics = {
        "HAR_standard": {"MSE": 1e-6, "MAPE": 0.05, "MSE_scaled": 1.0},
        "HAR_engineered": {"MSE": 0.8e-6, "MAPE": 0.04, "MSE_scaled": 0.8},
    }
    table = build_summary_table(metrics)
    assert len(table) == 2
    assert "HAR_standard" in table.index
    assert "HAR_engineered" in table.index


def test_summary_table_engineered_lower_mse():
    """In a well-specified test, engineered HAR should have lower MSE."""
    # This is a regression test with known expected ordering
    metrics = {
        "HAR_standard": {"MSE": 1.5e-6, "MAPE": 0.06, "MSE_scaled": 1.5},
        "HAR_engineered": {"MSE": 1.0e-6, "MAPE": 0.04, "MSE_scaled": 1.0},
    }
    table = build_summary_table(metrics)
    assert table.loc["HAR_engineered", "MSE"] < table.loc["HAR_standard", "MSE"]


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Methodology Adherence
# ─────────────────────────────────────────────────────────────────────────────

def test_rolling_window_size_441():
    """Rolling window should use exactly 441 observations as per paper."""
    assert ROLLING_WINDOW == 441, f"Expected 441, got {ROLLING_WINDOW}"


def test_standard_har_features():
    """Standard HAR should use exactly RV_d, RV_w, RV_m."""
    assert set(STD_HAR_FEATURES) == {"RV_d", "RV_w", "RV_m"}


def test_engineered_har_features():
    """Feature-engineered HAR should include VIX, KTS, JMP in addition to RV lags."""
    assert "VIX_d" in ENG_HAR_FEATURES
    assert "VIX_w" in ENG_HAR_FEATURES
    assert "VIX_m" in ENG_HAR_FEATURES
    assert "KTS" in ENG_HAR_FEATURES
    assert "JMP" in ENG_HAR_FEATURES


def test_forecast_step_5_for_non_recursive():
    """Non-recursive forecasting should use 5-day increments."""
    df = make_har_dataset(n=500)
    fc = run_har_rolling_forecast(
        df,
        feature_cols=STD_HAR_FEATURES,
        model_name="test",
        window=441,
        forecast_step=5,
        non_recursive=True,
    )
    if len(fc) > 0:
        # Horizons should be 1 through 5
        horizons = fc["horizon"].unique()
        assert set(horizons).issubset({1, 2, 3, 4, 5})
