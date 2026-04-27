"""
Tests for feature engineering module.

Validates:
  - RV computation correctness
  - KTS formula implementation
  - BV computation
  - JMP = RV - BV
  - Lag feature construction (no look-ahead)
  - Standardization and inverse transform
  - Edge cases
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    compute_intraday_log_returns,
    compute_daily_rv,
    compute_realized_kurtosis,
    compute_bipower_variation,
    compute_jump_variation,
    build_feature_matrix,
    build_modeling_dataset,
    standardize_within_window,
    inverse_transform_predictions,
    N_FULL_DAY,
    WEEKLY_WINDOW,
    MONTHLY_WINDOW,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def make_synthetic_spx(n_days: int = 30, n_bars: int = 78, seed: int = 42) -> pd.DataFrame:
    """Create synthetic SPX 5-minute data for testing."""
    rng = np.random.default_rng(seed)
    records = []
    price = 2000.0
    trading_days = pd.bdate_range("2020-01-02", periods=n_days, freq="B")

    for day in trading_days:
        times = pd.date_range(
            f"{day.date()} 09:30",
            periods=n_bars,
            freq="5min",
            tz="US/Eastern",
        )
        for t in times:
            ret = rng.normal(0, 0.001)
            price *= np.exp(ret)
            records.append({"timestamp": t, "close": price, "volume": 1000})

    return pd.DataFrame(records).set_index("timestamp")


def make_synthetic_vix(n_days: int = 30, seed: int = 42) -> pd.Series:
    """Create synthetic VIX daily series."""
    rng = np.random.default_rng(seed)
    trading_days = pd.bdate_range("2020-01-02", periods=n_days, freq="B")
    vix_vals = 18.0 + rng.normal(0, 2, n_days)
    vix_vals = np.maximum(vix_vals, 5.0)
    return pd.Series(vix_vals, index=trading_days.normalize(), name="vix")


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Intraday Log Returns
# ─────────────────────────────────────────────────────────────────────────────

def test_log_returns_shape():
    """Log returns should have same shape as input."""
    spx = make_synthetic_spx(n_days=5, n_bars=78)
    df = compute_intraday_log_returns(spx)
    assert len(df) == len(spx)
    assert "log_return" in df.columns


def test_log_returns_first_bar_nan():
    """First bar of each day should have NaN log return."""
    spx = make_synthetic_spx(n_days=3, n_bars=78)
    df = compute_intraday_log_returns(spx)
    # Check first bar of each day is NaN using numpy roll to avoid DatetimeIndex.shift
    dates_arr = df.index.normalize().values
    first_bars = dates_arr != np.roll(dates_arr, 1)
    first_bars[0] = True
    assert df.loc[first_bars, "log_return"].isna().all()


def test_log_returns_formula():
    """Verify log return formula: r = ln(P_t / P_{t-1})."""
    spx = make_synthetic_spx(n_days=2, n_bars=5)
    df = compute_intraday_log_returns(spx)
    # Check a non-first-bar return
    non_nan = df["log_return"].dropna()
    if len(non_nan) > 0:
        idx = non_nan.index[0]
        pos = df.index.get_loc(idx)
        expected = np.log(df["close"].iloc[pos] / df["close"].iloc[pos - 1])
        assert abs(non_nan.iloc[0] - expected) < 1e-10


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Daily Realized Volatility
# ─────────────────────────────────────────────────────────────────────────────

def test_rv_positive():
    """RV should be non-negative."""
    spx = make_synthetic_spx(n_days=10, n_bars=78)
    rv = compute_daily_rv(spx)
    assert (rv >= 0).all(), "RV should be non-negative"


def test_rv_length():
    """RV should have one value per trading day."""
    n_days = 10
    spx = make_synthetic_spx(n_days=n_days, n_bars=78)
    rv = compute_daily_rv(spx)
    assert len(rv) == n_days


def test_rv_formula_known_input():
    """Test RV formula with known input: all returns = 0.01."""
    # Create synthetic data with known returns
    rng = np.random.default_rng(0)
    records = []
    price = 100.0
    day = pd.Timestamp("2020-01-02")
    times = pd.date_range(f"{day.date()} 09:30", periods=79, freq="5min", tz="US/Eastern")
    # First bar: no return; subsequent 78 bars: return = 0.01
    for i, t in enumerate(times):
        if i > 0:
            price *= np.exp(0.01)
        records.append({"timestamp": t, "close": price, "volume": 1000})

    spx = pd.DataFrame(records).set_index("timestamp")
    rv = compute_daily_rv(spx)

    # Expected: sqrt((78/78) * 78 * 0.01^2) = sqrt(78 * 0.0001) = sqrt(0.0078)
    expected = np.sqrt(N_FULL_DAY * 0.01 ** 2)
    assert abs(rv.iloc[0] - expected) < 1e-6, f"Expected {expected}, got {rv.iloc[0]}"


def test_rv_scaling_with_partial_day():
    """RV should scale up for partial days (fewer than N_FULL_DAY bars)."""
    records = []
    price = 100.0
    day = pd.Timestamp("2020-01-02")
    n_bars = 39  # Half day
    times = pd.date_range(f"{day.date()} 09:30", periods=n_bars + 1, freq="5min", tz="US/Eastern")
    for i, t in enumerate(times):
        if i > 0:
            price *= np.exp(0.01)
        records.append({"timestamp": t, "close": price, "volume": 1000})

    spx = pd.DataFrame(records).set_index("timestamp")
    rv = compute_daily_rv(spx)

    # With n=39 returns and N=78: RV = sqrt((78/39) * 39 * 0.01^2) = sqrt(78 * 0.0001)
    expected = np.sqrt((N_FULL_DAY / n_bars) * n_bars * 0.01 ** 2)
    assert abs(rv.iloc[0] - expected) < 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Realized Kurtosis
# ─────────────────────────────────────────────────────────────────────────────

def test_kts_positive():
    """KTS should be positive for non-zero returns."""
    spx = make_synthetic_spx(n_days=5, n_bars=78)
    kts = compute_realized_kurtosis(spx)
    assert (kts.dropna() > 0).all(), "KTS should be positive"


def test_kts_formula():
    """Test KTS formula: N * sum(r^4) / (sum(r^2))^2."""
    records = []
    price = 100.0
    day = pd.Timestamp("2020-01-02")
    times = pd.date_range(f"{day.date()} 09:30", periods=79, freq="5min", tz="US/Eastern")
    r_vals = [0.01] * 78  # All returns equal 0.01

    for i, t in enumerate(times):
        if i > 0:
            price *= np.exp(r_vals[i - 1])
        records.append({"timestamp": t, "close": price, "volume": 1000})

    spx = pd.DataFrame(records).set_index("timestamp")
    kts = compute_realized_kurtosis(spx)

    r = np.array(r_vals)
    expected = N_FULL_DAY * np.sum(r ** 4) / (np.sum(r ** 2)) ** 2
    assert abs(kts.iloc[0] - expected) < 1e-6, f"Expected {expected}, got {kts.iloc[0]}"


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Bipower Variation
# ─────────────────────────────────────────────────────────────────────────────

def test_bv_positive():
    """BV should be non-negative."""
    spx = make_synthetic_spx(n_days=5, n_bars=78)
    bv = compute_bipower_variation(spx)
    assert (bv.dropna() >= 0).all(), "BV should be non-negative"


def test_bv_formula():
    """Test BV formula: (pi/2) * sum(|r_i| * |r_{i-1}|)."""
    records = []
    price = 100.0
    day = pd.Timestamp("2020-01-02")
    times = pd.date_range(f"{day.date()} 09:30", periods=79, freq="5min", tz="US/Eastern")
    r_vals = [0.01] * 78

    for i, t in enumerate(times):
        if i > 0:
            price *= np.exp(r_vals[i - 1])
        records.append({"timestamp": t, "close": price, "volume": 1000})

    spx = pd.DataFrame(records).set_index("timestamp")
    bv = compute_bipower_variation(spx)

    r = np.array(r_vals)
    expected = (np.pi / 2) * np.sum(np.abs(r[1:]) * np.abs(r[:-1]))
    assert abs(bv.iloc[0] - expected) < 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Jump Variation
# ─────────────────────────────────────────────────────────────────────────────

def test_jmp_formula():
    """JMP = RV - BV."""
    spx = make_synthetic_spx(n_days=10, n_bars=78)
    rv = compute_daily_rv(spx)
    bv = compute_bipower_variation(spx)
    jmp = compute_jump_variation(rv, bv)

    common_idx = rv.index.intersection(bv.index)
    np.testing.assert_allclose(
        jmp.loc[common_idx].values,
        (rv.loc[common_idx] - bv.loc[common_idx]).values,
        rtol=1e-10,
    )


def test_jmp_can_be_negative():
    """JMP can be negative due to dimensional mismatch (documented ambiguity)."""
    spx = make_synthetic_spx(n_days=10, n_bars=78)
    rv = compute_daily_rv(spx)
    bv = compute_bipower_variation(spx)
    jmp = compute_jump_variation(rv, bv)
    # Just verify it's computed without error; negative values are expected
    assert len(jmp) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Feature Matrix Construction
# ─────────────────────────────────────────────────────────────────────────────

def test_feature_matrix_no_lookahead():
    """Feature matrix should use lagged values (no look-ahead)."""
    spx = make_synthetic_spx(n_days=50, n_bars=78)
    vix = make_synthetic_vix(n_days=50)
    rv = compute_daily_rv(spx)
    kts = compute_realized_kurtosis(spx)
    bv = compute_bipower_variation(spx)
    jmp = compute_jump_variation(rv, bv)

    # Align VIX to RV dates
    vix_aligned = vix.reindex(rv.index).interpolate()

    feat = build_feature_matrix(rv, vix_aligned, kts, jmp, include_vix_kts_jmp=False)

    # RV_d at date t should equal RV at date t-1
    for i in range(1, min(5, len(rv))):
        date_t = rv.index[i]
        date_t1 = rv.index[i - 1]
        if not np.isnan(feat.loc[date_t, "RV_d"]):
            assert abs(feat.loc[date_t, "RV_d"] - rv.loc[date_t1]) < 1e-10, \
                f"RV_d at {date_t} should equal RV at {date_t1}"


def test_feature_matrix_weekly_average():
    """RV_w should be the 5-day average of RV ending at t-1."""
    spx = make_synthetic_spx(n_days=50, n_bars=78)
    vix = make_synthetic_vix(n_days=50)
    rv = compute_daily_rv(spx)
    kts = compute_realized_kurtosis(spx)
    bv = compute_bipower_variation(spx)
    jmp = compute_jump_variation(rv, bv)
    vix_aligned = vix.reindex(rv.index).interpolate()

    feat = build_feature_matrix(rv, vix_aligned, kts, jmp, include_vix_kts_jmp=False)

    # Check RV_w at index 10 = mean of RV[5:10]
    if len(rv) > 10:
        date_t = rv.index[10]
        expected_w = rv.iloc[5:10].mean()
        if not np.isnan(feat.loc[date_t, "RV_w"]):
            assert abs(feat.loc[date_t, "RV_w"] - expected_w) < 1e-10


def test_feature_matrix_columns_standard():
    """Standard HAR feature matrix should have exactly RV_d, RV_w, RV_m."""
    spx = make_synthetic_spx(n_days=50, n_bars=78)
    vix = make_synthetic_vix(n_days=50)
    rv = compute_daily_rv(spx)
    kts = compute_realized_kurtosis(spx)
    bv = compute_bipower_variation(spx)
    jmp = compute_jump_variation(rv, bv)
    vix_aligned = vix.reindex(rv.index).interpolate()

    feat = build_feature_matrix(rv, vix_aligned, kts, jmp, include_vix_kts_jmp=False)
    assert set(feat.columns) == {"RV_d", "RV_w", "RV_m"}


def test_feature_matrix_columns_engineered():
    """Feature-engineered matrix should have RV + VIX + KTS + JMP columns."""
    spx = make_synthetic_spx(n_days=50, n_bars=78)
    vix = make_synthetic_vix(n_days=50)
    rv = compute_daily_rv(spx)
    kts = compute_realized_kurtosis(spx)
    bv = compute_bipower_variation(spx)
    jmp = compute_jump_variation(rv, bv)
    vix_aligned = vix.reindex(rv.index).interpolate()

    feat = build_feature_matrix(rv, vix_aligned, kts, jmp, include_vix_kts_jmp=True)
    expected_cols = {"RV_d", "RV_w", "RV_m", "VIX_d", "VIX_w", "VIX_m", "KTS", "JMP"}
    assert set(feat.columns) == expected_cols


def test_modeling_dataset_no_nan():
    """Modeling dataset should have no NaN values after dropna."""
    spx = make_synthetic_spx(n_days=60, n_bars=78)
    vix = make_synthetic_vix(n_days=60)
    rv = compute_daily_rv(spx)
    kts = compute_realized_kurtosis(spx)
    bv = compute_bipower_variation(spx)
    jmp = compute_jump_variation(rv, bv)
    vix_aligned = vix.reindex(rv.index).interpolate()

    df_std, df_eng = build_modeling_dataset(rv, vix_aligned, kts, jmp)
    assert not df_std.isna().any().any(), "Standard HAR dataset should have no NaN"
    assert not df_eng.isna().any().any(), "Engineered HAR dataset should have no NaN"


def test_modeling_dataset_first_date():
    """First usable date should be approximately 22+ trading days after start."""
    spx = make_synthetic_spx(n_days=60, n_bars=78)
    vix = make_synthetic_vix(n_days=60)
    rv = compute_daily_rv(spx)
    kts = compute_realized_kurtosis(spx)
    bv = compute_bipower_variation(spx)
    jmp = compute_jump_variation(rv, bv)
    vix_aligned = vix.reindex(rv.index).interpolate()

    df_std, df_eng = build_modeling_dataset(rv, vix_aligned, kts, jmp)

    # First date should be at least 22 trading days after the first RV date
    if len(df_std) > 0:
        first_rv_date = rv.index[0]
        first_model_date = df_std.index[0]
        days_diff = (df_std.index >= first_rv_date).sum()
        # Should have dropped at least MONTHLY_WINDOW rows
        assert len(rv) - len(df_std) >= MONTHLY_WINDOW, \
            f"Expected at least {MONTHLY_WINDOW} rows dropped, got {len(rv) - len(df_std)}"


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Standardization
# ─────────────────────────────────────────────────────────────────────────────

def test_standardize_zero_mean():
    """Standardized training data should have zero mean."""
    rng = np.random.default_rng(42)
    X = rng.normal(5, 2, (100, 3))
    y = rng.normal(10, 3, 100)
    X_std, y_std, _, _, _, _, _ = standardize_within_window(X, y, X)
    np.testing.assert_allclose(X_std.mean(axis=0), 0, atol=1e-10)
    assert abs(y_std.mean()) < 1e-10


def test_standardize_unit_std():
    """Standardized training data should have unit standard deviation."""
    rng = np.random.default_rng(42)
    X = rng.normal(5, 2, (100, 3))
    y = rng.normal(10, 3, 100)
    X_std, y_std, _, _, _, _, _ = standardize_within_window(X, y, X)
    np.testing.assert_allclose(X_std.std(axis=0, ddof=1), 1, atol=1e-10)
    assert abs(y_std.std(ddof=1) - 1) < 1e-10


def test_inverse_transform_roundtrip():
    """Inverse transform should recover original values."""
    rng = np.random.default_rng(42)
    y = rng.normal(0.01, 0.005, 100)
    y_mean = y.mean()
    y_std = y.std(ddof=1)
    y_standardized = (y - y_mean) / y_std
    y_recovered = inverse_transform_predictions(y_standardized, y_mean, y_std)
    np.testing.assert_allclose(y_recovered, y, rtol=1e-10)


def test_standardize_uses_training_stats_only():
    """Test features should be standardized using training statistics only."""
    rng = np.random.default_rng(42)
    X_train = rng.normal(5, 2, (100, 3))
    y_train = rng.normal(10, 3, 100)
    X_test = rng.normal(100, 50, (10, 3))  # Very different distribution

    _, _, X_test_std, x_mean, x_std, _, _ = standardize_within_window(X_train, y_train, X_test)

    # Verify test standardization uses training stats
    expected = (X_test - x_mean) / x_std
    np.testing.assert_allclose(X_test_std, expected, rtol=1e-10)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Edge Cases
# ─────────────────────────────────────────────────────────────────────────────

def test_rv_single_day():
    """RV should work with a single trading day."""
    records = []
    price = 100.0
    day = pd.Timestamp("2020-01-02")
    times = pd.date_range(f"{day.date()} 09:30", periods=79, freq="5min", tz="US/Eastern")
    for i, t in enumerate(times):
        if i > 0:
            price *= np.exp(0.001)
        records.append({"timestamp": t, "close": price, "volume": 1000})

    spx = pd.DataFrame(records).set_index("timestamp")
    rv = compute_daily_rv(spx)
    assert len(rv) == 1
    assert rv.iloc[0] > 0


def test_rv_constant_prices():
    """RV should be zero for constant prices."""
    records = []
    price = 100.0
    day = pd.Timestamp("2020-01-02")
    times = pd.date_range(f"{day.date()} 09:30", periods=79, freq="5min", tz="US/Eastern")
    for t in times:
        records.append({"timestamp": t, "close": price, "volume": 1000})

    spx = pd.DataFrame(records).set_index("timestamp")
    rv = compute_daily_rv(spx)
    assert rv.iloc[0] == 0.0


def test_standardize_constant_feature():
    """Standardization should handle constant features (zero std) without error."""
    X = np.ones((100, 3))
    y = np.random.randn(100)
    X_std, y_std, _, x_mean, x_std, y_mean, y_std_val = standardize_within_window(X, y, X)
    # Should not raise; constant features get std=1 (no division by zero)
    assert not np.any(np.isnan(X_std))


def test_feature_matrix_monthly_lag_requires_22_days():
    """Monthly lag (RV_m) should be NaN for first 22 days."""
    spx = make_synthetic_spx(n_days=30, n_bars=78)
    vix = make_synthetic_vix(n_days=30)
    rv = compute_daily_rv(spx)
    kts = compute_realized_kurtosis(spx)
    bv = compute_bipower_variation(spx)
    jmp = compute_jump_variation(rv, bv)
    vix_aligned = vix.reindex(rv.index).interpolate()

    feat = build_feature_matrix(rv, vix_aligned, kts, jmp, include_vix_kts_jmp=False)
    # First MONTHLY_WINDOW + 1 rows should have NaN in RV_m (rolling + shift)
    assert feat["RV_m"].iloc[:MONTHLY_WINDOW].isna().all(), \
        "First 22 rows of RV_m should be NaN"
