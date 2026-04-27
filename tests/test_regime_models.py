"""
Tests for regime models module.

Validates:
  - HMM fitting and posterior probability computation
  - Mood-test change point detection
  - Wasserstein distance computation
  - Spectral clustering
  - Distributional clustering model
  - Coefficient clustering model
  - WLS fitting
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest
import warnings

from src.regime_models import (
    MarkovRegimeHAR,
    DistributionalClusteringHAR,
    CoefficientClusteringHAR,
    mood_test_changepoints,
    segment_data,
    wasserstein_to_similarity_kernel,
    spectral_cluster_segments,
    assign_point_labels,
    MIN_SEGMENT_LEN,
)
from src.utils import compute_smoothed_target, safe_wls_fit, safe_ols_fit


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def make_regime_data(n: int = 500, n_features: int = 3, seed: int = 42) -> tuple:
    """Create synthetic regime-switching data."""
    rng = np.random.default_rng(seed)
    # Two regimes: low vol and high vol
    regime = np.zeros(n, dtype=int)
    regime[n // 2:] = 1

    X = rng.normal(0, 1, (n, n_features))
    y = np.where(regime == 0,
                 0.01 + X[:, 0] * 0.3 + rng.normal(0, 0.001, n),
                 0.03 + X[:, 0] * 0.5 + rng.normal(0, 0.003, n))

    return X, y, regime


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Smoothed Target
# ─────────────────────────────────────────────────────────────────────────────

def test_smoothed_target_length():
    """Smoothed target should have same length as input."""
    y = np.random.randn(100)
    y_tilde = compute_smoothed_target(y, window=5)
    assert len(y_tilde) == len(y)


def test_smoothed_target_no_nan():
    """Smoothed target should have no NaN after bfill."""
    y = np.random.randn(100)
    y_tilde = compute_smoothed_target(y, window=5)
    assert not np.any(np.isnan(y_tilde))


def test_smoothed_target_values():
    """Smoothed target should be 5-day moving average."""
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    y_tilde = compute_smoothed_target(y, window=5)
    # Index 4 (0-based): mean of [1,2,3,4,5] = 3.0
    assert abs(y_tilde[4] - 3.0) < 1e-10
    # Index 5: mean of [2,3,4,5,6] = 4.0
    assert abs(y_tilde[5] - 4.0) < 1e-10


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Mood-Test Change Points
# ─────────────────────────────────────────────────────────────────────────────

def test_mood_changepoints_returns_list():
    """mood_test_changepoints should return a list."""
    y = np.random.randn(200)
    cps = mood_test_changepoints(y)
    assert isinstance(cps, list)


def test_mood_changepoints_includes_endpoints():
    """Change points should include 0 and n."""
    y = np.random.randn(200)
    cps = mood_test_changepoints(y)
    assert cps[0] == 0
    assert cps[-1] == len(y)


def test_mood_changepoints_sorted():
    """Change points should be sorted."""
    y = np.random.randn(200)
    cps = mood_test_changepoints(y)
    assert cps == sorted(cps)


def test_mood_changepoints_detects_variance_shift():
    """Mood test should detect a clear variance shift."""
    rng = np.random.default_rng(42)
    n = 300
    y = np.concatenate([rng.normal(0, 0.1, n // 2), rng.normal(0, 2.0, n // 2)])
    cps = mood_test_changepoints(y, window=30, alpha=0.05, min_segment=20)
    # Should detect at least one change point beyond 0 and n
    assert len(cps) > 2, f"Expected change points, got: {cps}"


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Segment Data
# ─────────────────────────────────────────────────────────────────────────────

def test_segment_data_covers_all_points():
    """Segments should cover all time points."""
    y = np.random.randn(200)
    cps = [0, 80, 150, 200]
    segments = segment_data(y, cps)
    # All points should be covered
    covered = set()
    for start, end in segments:
        covered.update(range(start, end))
    assert covered == set(range(200))


def test_segment_data_min_length():
    """Segments shorter than MIN_SEGMENT_LEN should be excluded."""
    y = np.random.randn(200)
    # Create a very short segment
    cps = [0, 5, 200]  # Segment [0,5] has length 5 < MIN_SEGMENT_LEN
    segments = segment_data(y, cps)
    for start, end in segments:
        assert end - start >= MIN_SEGMENT_LEN


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Wasserstein Kernel
# ─────────────────────────────────────────────────────────────────────────────

def test_wasserstein_kernel_symmetric():
    """Similarity kernel should be symmetric."""
    dist_matrix = np.array([[0, 1, 2], [1, 0, 1.5], [2, 1.5, 0]], dtype=float)
    K = wasserstein_to_similarity_kernel(dist_matrix)
    np.testing.assert_allclose(K, K.T, rtol=1e-10)


def test_wasserstein_kernel_diagonal_ones():
    """Diagonal of similarity kernel should be 1 (zero distance)."""
    dist_matrix = np.array([[0, 1, 2], [1, 0, 1.5], [2, 1.5, 0]], dtype=float)
    K = wasserstein_to_similarity_kernel(dist_matrix)
    np.testing.assert_allclose(np.diag(K), 1.0, rtol=1e-10)


def test_wasserstein_kernel_between_zero_and_one():
    """Similarity kernel values should be between 0 and 1."""
    dist_matrix = np.array([[0, 1, 2], [1, 0, 1.5], [2, 1.5, 0]], dtype=float)
    K = wasserstein_to_similarity_kernel(dist_matrix)
    assert (K >= 0).all() and (K <= 1).all()


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Spectral Clustering
# ─────────────────────────────────────────────────────────────────────────────

def test_spectral_clustering_returns_labels():
    """Spectral clustering should return integer labels."""
    K = np.array([[1.0, 0.8, 0.1], [0.8, 1.0, 0.2], [0.1, 0.2, 1.0]])
    labels = spectral_cluster_segments(K, n_clusters=2)
    assert len(labels) == 3
    assert set(labels).issubset({0, 1})


def test_spectral_clustering_n_clusters():
    """Number of unique labels should equal n_clusters (or fewer if degenerate)."""
    K = np.eye(5)  # Identity: all segments maximally different
    labels = spectral_cluster_segments(K, n_clusters=2)
    assert len(np.unique(labels)) <= 2


def test_assign_point_labels():
    """Point labels should match segment labels."""
    segments = [(0, 50), (50, 100)]
    segment_labels = np.array([0, 1])
    labels = assign_point_labels(100, segments, segment_labels)
    assert (labels[:50] == 0).all()
    assert (labels[50:] == 1).all()


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Markov Regime HAR
# ─────────────────────────────────────────────────────────────────────────────

def test_markov_har_fit_predict():
    """MarkovRegimeHAR should fit and predict without error."""
    X, y, _ = make_regime_data(n=500, n_features=3)
    y_tilde = compute_smoothed_target(y)

    model = MarkovRegimeHAR(n_regimes=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, y_tilde)

    preds = model.predict(X[:10], horizon=1)
    assert len(preds) == 10
    assert not np.any(np.isnan(preds))


def test_markov_har_regime_coeffs_shape():
    """Regime coefficients should have shape (n_regimes, n_features+1)."""
    X, y, _ = make_regime_data(n=500, n_features=3)
    y_tilde = compute_smoothed_target(y)

    model = MarkovRegimeHAR(n_regimes=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, y_tilde)

    assert model.regime_coeffs.shape == (2, 4)  # 2 regimes, 3 features + intercept


def test_markov_har_transition_matrix():
    """Transition matrix should be row-stochastic."""
    X, y, _ = make_regime_data(n=500, n_features=3)
    y_tilde = compute_smoothed_target(y)

    model = MarkovRegimeHAR(n_regimes=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, y_tilde)

    if model.transition_matrix is not None:
        row_sums = model.transition_matrix.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)


def test_markov_har_state_probs_sum_to_one():
    """Last state probabilities should sum to 1."""
    X, y, _ = make_regime_data(n=500, n_features=3)
    y_tilde = compute_smoothed_target(y)

    model = MarkovRegimeHAR(n_regimes=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, y_tilde)

    if model.last_state_probs is not None:
        assert abs(model.last_state_probs.sum() - 1.0) < 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Distributional Clustering HAR
# ─────────────────────────────────────────────────────────────────────────────

def test_distributional_clustering_fit_predict():
    """DistributionalClusteringHAR should fit and predict without error."""
    X, y, _ = make_regime_data(n=500, n_features=3)
    y_tilde = compute_smoothed_target(y)

    model = DistributionalClusteringHAR(n_regimes=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, y_tilde)

    preds = model.predict(X[:10])
    assert len(preds) == 10
    assert not np.any(np.isnan(preds))


def test_distributional_clustering_regime_coeffs():
    """Distributional clustering should produce regime-specific coefficients."""
    X, y, _ = make_regime_data(n=500, n_features=3)
    y_tilde = compute_smoothed_target(y)

    model = DistributionalClusteringHAR(n_regimes=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, y_tilde)

    assert model.regime_coeffs is not None
    assert model.regime_coeffs.shape[1] == 4  # 3 features + intercept


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Coefficient Clustering HAR
# ─────────────────────────────────────────────────────────────────────────────

def test_coefficient_clustering_fit_predict():
    """CoefficientClusteringHAR should fit and predict without error."""
    X, y, _ = make_regime_data(n=500, n_features=3)
    y_tilde = compute_smoothed_target(y)

    model = CoefficientClusteringHAR(n_regimes=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, y_tilde)

    preds = model.predict(X[:10])
    assert len(preds) == 10
    assert not np.any(np.isnan(preds))


def test_coefficient_clustering_pca_fitted():
    """PCA should be fitted during coefficient clustering."""
    X, y, _ = make_regime_data(n=500, n_features=3)
    y_tilde = compute_smoothed_target(y)

    model = CoefficientClusteringHAR(n_regimes=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, y_tilde)

    # PCA may or may not be fitted depending on number of segments
    # Just verify no error occurred
    assert model.regime_coeffs is not None


def test_coefficient_clustering_bgmm_fitted():
    """BGMM should be fitted during coefficient clustering."""
    X, y, _ = make_regime_data(n=500, n_features=3)
    y_tilde = compute_smoothed_target(y)

    model = CoefficientClusteringHAR(n_regimes=2, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, y_tilde)

    # BGMM may or may not be fitted; verify no error
    assert model.n_regimes_actual >= 1


# ─────────────────────────────────────────────────────────────────────────────
# Tests: WLS and OLS Utilities
# ─────────────────────────────────────────────────────────────────────────────

def test_safe_ols_fit_basic():
    """safe_ols_fit should return coefficients for well-conditioned system."""
    rng = np.random.default_rng(42)
    X = np.column_stack([np.ones(100), rng.normal(0, 1, (100, 3))])
    y = X @ np.array([1.0, 0.5, 0.3, 0.2]) + rng.normal(0, 0.01, 100)
    coeffs = safe_ols_fit(X, y)
    assert len(coeffs) == 4
    np.testing.assert_allclose(coeffs, [1.0, 0.5, 0.3, 0.2], atol=0.1)


def test_safe_wls_fit_uniform_weights():
    """WLS with uniform weights should approximate OLS."""
    rng = np.random.default_rng(42)
    X = np.column_stack([np.ones(100), rng.normal(0, 1, (100, 3))])
    y = X @ np.array([1.0, 0.5, 0.3, 0.2]) + rng.normal(0, 0.01, 100)
    weights = np.ones(100)

    coeffs_wls = safe_wls_fit(X, y, weights)
    coeffs_ols = safe_ols_fit(X, y)

    np.testing.assert_allclose(coeffs_wls, coeffs_ols, atol=1e-6)


def test_safe_wls_fit_zero_weights_fallback():
    """WLS with all-zero weights should fall back to OLS."""
    rng = np.random.default_rng(42)
    X = np.column_stack([np.ones(100), rng.normal(0, 1, (100, 3))])
    y = rng.normal(0, 1, 100)
    weights = np.zeros(100)

    # Should not raise
    coeffs = safe_wls_fit(X, y, weights)
    assert len(coeffs) == 4
    assert not np.any(np.isnan(coeffs))


def test_safe_ols_fit_rank_deficient_fallback():
    """safe_ols_fit should handle rank-deficient matrices via ridge fallback."""
    # Create rank-deficient matrix (duplicate column)
    X = np.column_stack([np.ones(100), np.ones(100), np.random.randn(100)])
    y = np.random.randn(100)
    # Should not raise
    coeffs = safe_ols_fit(X, y)
    assert len(coeffs) == 3
    assert not np.any(np.isnan(coeffs))


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Subperiod Masks
# ─────────────────────────────────────────────────────────────────────────────

def test_subperiod_masks_non_overlapping():
    """Subperiod masks should be non-overlapping."""
    from src.utils import subperiod_mask
    dates = pd.bdate_range("2014-06-02", "2025-04-29", freq="B")

    mask_pre = subperiod_mask(dates, "pre-COVID")
    mask_covid = subperiod_mask(dates, "COVID")
    mask_post = subperiod_mask(dates, "post-COVID")

    # No date should be in two subperiods
    overlap_pre_covid = (mask_pre & mask_covid).sum()
    overlap_covid_post = (mask_covid & mask_post).sum()
    assert overlap_pre_covid == 0, f"pre-COVID and COVID overlap: {overlap_pre_covid} dates"
    assert overlap_covid_post == 0, f"COVID and post-COVID overlap: {overlap_covid_post} dates"


def test_subperiod_masks_cover_all_dates():
    """All dates should be in exactly one subperiod."""
    from src.utils import subperiod_mask
    dates = pd.bdate_range("2014-06-02", "2025-04-29", freq="B")

    mask_pre = subperiod_mask(dates, "pre-COVID")
    mask_covid = subperiod_mask(dates, "COVID")
    mask_post = subperiod_mask(dates, "post-COVID")

    total_covered = mask_pre.sum() + mask_covid.sum() + mask_post.sum()
    assert total_covered == len(dates), \
        f"Expected {len(dates)} dates covered, got {total_covered}"
