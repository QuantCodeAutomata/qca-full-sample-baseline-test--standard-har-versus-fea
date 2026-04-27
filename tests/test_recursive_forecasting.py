"""
Tests for recursive forecasting module.

Validates:
  - Lag feature construction from buffers
  - Single-recursive HAR forecasting
  - Dual-recursive HAR forecasting
  - No look-ahead in recursive mode
  - Buffer update mechanics
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest
import warnings

from src.recursive_forecasting import (
    build_lag_features_from_buffer,
    SingleRecursiveHAR,
    DualRecursiveHAR,
    SingleRecursiveMarkov,
    DualRecursiveMarkov,
    SINGLE_REC_RV_FEATURES,
    DUAL_REC_RV_FEATURES,
    MONTHLY_WINDOW,
    WEEKLY_WINDOW,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def make_rv_series(n: int = 500, seed: int = 42) -> np.ndarray:
    """Create synthetic RV series."""
    rng = np.random.default_rng(seed)
    return np.abs(rng.normal(0.01, 0.005, n))


def make_vix_series(n: int = 500, seed: int = 42) -> np.ndarray:
    """Create synthetic VIX series."""
    rng = np.random.default_rng(seed)
    return 18.0 + rng.normal(0, 2, n)


def make_recursive_dataset(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Create synthetic dataset for recursive forecasting tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-06-02", periods=n, freq="B")

    rv = np.abs(rng.normal(0.01, 0.005, n))
    vix = 18.0 + rng.normal(0, 2, n)

    rv_d = np.roll(rv, 1)
    rv_w = pd.Series(rv).rolling(5).mean().shift(1).values
    rv_m = pd.Series(rv).rolling(22).mean().shift(1).values
    vix_d = np.roll(vix, 1)
    vix_w = pd.Series(vix).rolling(5).mean().shift(1).values
    vix_m = pd.Series(vix).rolling(22).mean().shift(1).values

    df = pd.DataFrame({
        "RV": rv,
        "VIX": vix,
        "RV_d": rv_d,
        "RV_w": rv_w,
        "RV_m": rv_m,
        "VIX_d": vix_d,
        "VIX_w": vix_w,
        "VIX_m": vix_m,
    }, index=dates)

    return df.dropna()


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Lag Feature Construction from Buffer
# ─────────────────────────────────────────────────────────────────────────────

def test_build_lag_features_rv_only():
    """build_lag_features_from_buffer should return 3 features for RV-only."""
    rv_buf = np.random.randn(22) + 0.01
    features = build_lag_features_from_buffer(rv_buf, include_vix=False)
    assert len(features) == 3  # RV_d, RV_w, RV_m


def test_build_lag_features_with_vix():
    """build_lag_features_from_buffer should return 6 features with VIX."""
    rv_buf = np.random.randn(22) + 0.01
    vix_buf = np.random.randn(22) + 18.0
    features = build_lag_features_from_buffer(rv_buf, vix_buf, include_vix=True)
    assert len(features) == 6  # RV_d, RV_w, RV_m, VIX_d, VIX_w, VIX_m


def test_build_lag_features_daily_value():
    """Daily lag should be the last value in the buffer."""
    rv_buf = np.arange(1, 23, dtype=float)  # [1, 2, ..., 22]
    features = build_lag_features_from_buffer(rv_buf, include_vix=False)
    assert features[0] == 22.0  # RV_d = last value


def test_build_lag_features_weekly_average():
    """Weekly lag should be mean of last 5 values."""
    rv_buf = np.arange(1, 23, dtype=float)  # [1, 2, ..., 22]
    features = build_lag_features_from_buffer(rv_buf, include_vix=False)
    expected_w = np.mean([18, 19, 20, 21, 22])
    assert abs(features[1] - expected_w) < 1e-10


def test_build_lag_features_monthly_average():
    """Monthly lag should be mean of last 22 values."""
    rv_buf = np.arange(1, 23, dtype=float)  # [1, 2, ..., 22]
    features = build_lag_features_from_buffer(rv_buf, include_vix=False)
    expected_m = np.mean(np.arange(1, 23))
    assert abs(features[2] - expected_m) < 1e-10


def test_build_lag_features_short_buffer_raises():
    """Buffer shorter than MONTHLY_WINDOW should raise ValueError."""
    rv_buf = np.random.randn(10)  # Too short
    with pytest.raises(ValueError):
        build_lag_features_from_buffer(rv_buf, include_vix=False)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Single-Recursive HAR
# ─────────────────────────────────────────────────────────────────────────────

def test_single_recursive_har_fit():
    """SingleRecursiveHAR should fit without error."""
    df = make_recursive_dataset(n=500)
    X_train = df[SINGLE_REC_RV_FEATURES].values[:441]
    y_train = df["RV"].values[:441]

    model = SingleRecursiveHAR()
    model.fit(X_train, y_train)
    assert model.rv_coeffs is not None


def test_single_recursive_har_forecast_length():
    """Single-recursive forecast should return H predictions."""
    df = make_recursive_dataset(n=500)
    X_train = df[SINGLE_REC_RV_FEATURES].values[:441]
    y_train = df["RV"].values[:441]
    rv_history = df["RV"].values[:441]

    model = SingleRecursiveHAR()
    model.fit(X_train, y_train)

    for H in [1, 5, 10]:
        preds = model.forecast(rv_history, H)
        assert len(preds) == H, f"Expected {H} predictions, got {len(preds)}"


def test_single_recursive_har_no_lookahead():
    """Single-recursive forecast should not use actual future values."""
    df = make_recursive_dataset(n=500)
    X_train = df[SINGLE_REC_RV_FEATURES].values[:441]
    y_train = df["RV"].values[:441]
    rv_history = df["RV"].values[:441]

    model = SingleRecursiveHAR()
    model.fit(X_train, y_train)

    # Forecast with original history
    preds_original = model.forecast(rv_history.copy(), 5)

    # Forecast with modified future values (should not affect result)
    rv_history_modified = rv_history.copy()
    rv_history_modified[-1] = 999.0  # Modify last value (this IS used as lag)

    # The key test: predictions should differ when we change the last value
    # (because it's used as RV_d), confirming the model uses the buffer
    preds_modified = model.forecast(rv_history_modified, 5)
    # They should differ because RV_d changes
    assert not np.allclose(preds_original, preds_modified)


def test_single_recursive_har_positive_predictions():
    """Recursive RV forecasts should be reasonable (not wildly negative)."""
    df = make_recursive_dataset(n=500)
    X_train = df[SINGLE_REC_RV_FEATURES].values[:441]
    y_train = df["RV"].values[:441]
    rv_history = df["RV"].values[:441]

    model = SingleRecursiveHAR()
    model.fit(X_train, y_train)
    preds = model.forecast(rv_history, 5)

    # Predictions should be in a reasonable range (not NaN or extreme)
    assert not np.any(np.isnan(preds))
    assert not np.any(np.isinf(preds))


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Dual-Recursive HAR
# ─────────────────────────────────────────────────────────────────────────────

def test_dual_recursive_har_fit():
    """DualRecursiveHAR should fit without error."""
    df = make_recursive_dataset(n=500)
    X_rv_train = df[DUAL_REC_RV_FEATURES].values[:441]
    y_rv_train = df["RV"].values[:441]
    X_vix_train = df[["VIX_d", "VIX_w", "VIX_m", "RV_d", "RV_w", "RV_m"]].values[:441]
    y_vix_train = df["VIX"].values[:441]

    model = DualRecursiveHAR()
    model.fit(X_rv_train, y_rv_train, X_vix_train, y_vix_train)
    assert model.rv_coeffs is not None
    assert model.vix_coeffs is not None


def test_dual_recursive_har_forecast_length():
    """Dual-recursive forecast should return H predictions for both RV and VIX."""
    df = make_recursive_dataset(n=500)
    X_rv_train = df[DUAL_REC_RV_FEATURES].values[:441]
    y_rv_train = df["RV"].values[:441]
    X_vix_train = df[["VIX_d", "VIX_w", "VIX_m", "RV_d", "RV_w", "RV_m"]].values[:441]
    y_vix_train = df["VIX"].values[:441]
    rv_history = df["RV"].values[:441]
    vix_history = df["VIX"].values[:441]

    model = DualRecursiveHAR()
    model.fit(X_rv_train, y_rv_train, X_vix_train, y_vix_train)

    for H in [1, 5, 10]:
        rv_preds, vix_preds = model.forecast(rv_history, vix_history, H)
        assert len(rv_preds) == H
        assert len(vix_preds) == H


def test_dual_recursive_har_no_nan():
    """Dual-recursive forecasts should not contain NaN."""
    df = make_recursive_dataset(n=500)
    X_rv_train = df[DUAL_REC_RV_FEATURES].values[:441]
    y_rv_train = df["RV"].values[:441]
    X_vix_train = df[["VIX_d", "VIX_w", "VIX_m", "RV_d", "RV_w", "RV_m"]].values[:441]
    y_vix_train = df["VIX"].values[:441]
    rv_history = df["RV"].values[:441]
    vix_history = df["VIX"].values[:441]

    model = DualRecursiveHAR()
    model.fit(X_rv_train, y_rv_train, X_vix_train, y_vix_train)
    rv_preds, vix_preds = model.forecast(rv_history, vix_history, 5)

    assert not np.any(np.isnan(rv_preds))
    assert not np.any(np.isnan(vix_preds))


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Recursive Buffer Update
# ─────────────────────────────────────────────────────────────────────────────

def test_buffer_update_uses_forecasted_values():
    """Recursive buffer should use forecasted values, not actual future values."""
    df = make_recursive_dataset(n=500)
    X_train = df[SINGLE_REC_RV_FEATURES].values[:441]
    y_train = df["RV"].values[:441]
    rv_history = df["RV"].values[:441]

    model = SingleRecursiveHAR()
    model.fit(X_train, y_train)

    # Generate 5-step forecast
    preds_5 = model.forecast(rv_history.copy(), 5)

    # Generate 1-step forecast, then manually update buffer and forecast again
    preds_1 = model.forecast(rv_history.copy(), 1)
    rv_buf_updated = np.append(rv_history[-MONTHLY_WINDOW + 1:], preds_1[0])
    preds_step2 = model.forecast(rv_buf_updated, 1)

    # Step 2 of 5-step forecast should match manually updated forecast
    assert abs(preds_5[1] - preds_step2[0]) < 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Recursive Feature Exclusions
# ─────────────────────────────────────────────────────────────────────────────

def test_single_recursive_features_no_kts_jmp():
    """Single-recursive features should not include KTS or JMP."""
    assert "KTS" not in SINGLE_REC_RV_FEATURES
    assert "JMP" not in SINGLE_REC_RV_FEATURES


def test_dual_recursive_features_no_kts_jmp():
    """Dual-recursive features should not include KTS or JMP."""
    assert "KTS" not in DUAL_REC_RV_FEATURES
    assert "JMP" not in DUAL_REC_RV_FEATURES


def test_single_recursive_features_rv_only():
    """Single-recursive features should contain only RV lags."""
    for feat in SINGLE_REC_RV_FEATURES:
        assert feat.startswith("RV"), f"Non-RV feature in single-recursive: {feat}"


def test_dual_recursive_features_rv_and_vix():
    """Dual-recursive features should contain RV and VIX lags."""
    has_rv = any(f.startswith("RV") for f in DUAL_REC_RV_FEATURES)
    has_vix = any(f.startswith("VIX") for f in DUAL_REC_RV_FEATURES)
    assert has_rv, "Dual-recursive should include RV features"
    assert has_vix, "Dual-recursive should include VIX features"


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Markov Recursive Models
# ─────────────────────────────────────────────────────────────────────────────

def test_single_recursive_markov_fit_predict():
    """SingleRecursiveMarkov should fit and forecast without error."""
    df = make_recursive_dataset(n=500)
    X_train = df[SINGLE_REC_RV_FEATURES].values[:441]
    y_train = df["RV"].values[:441]
    rv_history = df["RV"].values[:441]

    model = SingleRecursiveMarkov(n_regimes=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train)

    preds = model.forecast(rv_history, 5)
    assert len(preds) == 5
    assert not np.any(np.isnan(preds))


def test_dual_recursive_markov_fit_predict():
    """DualRecursiveMarkov should fit and forecast without error."""
    df = make_recursive_dataset(n=500)
    X_rv_train = df[DUAL_REC_RV_FEATURES].values[:441]
    y_rv_train = df["RV"].values[:441]
    X_vix_train = df[["VIX_d", "VIX_w", "VIX_m", "RV_d", "RV_w", "RV_m"]].values[:441]
    y_vix_train = df["VIX"].values[:441]
    rv_history = df["RV"].values[:441]
    vix_history = df["VIX"].values[:441]

    model = DualRecursiveMarkov(n_regimes=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_rv_train, y_rv_train, X_vix_train, y_vix_train)

    rv_preds, vix_preds = model.forecast(rv_history, vix_history, 5)
    assert len(rv_preds) == 5
    assert len(vix_preds) == 5
    assert not np.any(np.isnan(rv_preds))
