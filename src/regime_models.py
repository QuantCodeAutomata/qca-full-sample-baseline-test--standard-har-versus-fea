"""
Regime-switching model implementations for realized volatility forecasting.

Implements three regime-aware model families:
  1. Markov soft-regime HAR (HMM posterior probabilities)
  2. Distributional clustering regime model (Mood-test + Wasserstein + spectral)
  3. Coefficient-based soft clustering regime model (local regressions + PCA + BGMM)

Using hmmlearn.hmm.GaussianHMM — Context7 confirmed.
Custom WLS, Mood-test segmentation, Wasserstein clustering — Context7 found no
library equivalent for the paper's specific regime-switching HAR setup.

AMBIGUITY LOG:
  1. Benchmark identity: using feature-engineered one-regime HAR as benchmark in
     regime tables (documented choice; original HAR also available).
  2. Mood-test: rolling window=50, significance threshold=0.05, min segment=20.
  3. Spectral clustering: kernel bandwidth via median heuristic; normalized Laplacian.
  4. Wasserstein: computed via POT library (Python Optimal Transport).
  5. PCA: retain components explaining 95% variance or min(n_segments-1, n_coeffs).
  6. Ridge fallback: alpha=1.0.
  7. XGBoost: randomized search over paper's grid.
"""

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from hmmlearn import hmm
from scipy.stats import mood
from sklearn.decomposition import PCA
from sklearn.mixture import BayesianGaussianMixture
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import RandomizedSearchCV

from src.feature_engineering import standardize_within_window, inverse_transform_predictions
from src.utils import (
    ROLLING_WINDOW,
    compute_metrics,
    compute_smoothed_target,
    format_forecast_record,
    rolling_window_indices,
    safe_ols_fit,
    safe_wls_fit,
)

logger = logging.getLogger(__name__)

# Fast mode flag: set to True externally to use step=20 and reduced XGBoost search
FAST_MODE: bool = False
FAST_ROLLING_STEP: int = 20
FAST_XGB_ITER: int = 5

# Regime model feature sets (per paper)
# Distributional clustering: daily/weekly/monthly RV and VIX averages + JMP
DIST_CLUSTER_FEATURES = ["RV_d", "RV_w", "RV_m", "VIX_d", "VIX_w", "VIX_m", "JMP"]
# Coefficient clustering: daily/weekly/monthly RV and VIX averages + KTS
COEFF_CLUSTER_FEATURES = ["RV_d", "RV_w", "RV_m", "VIX_d", "VIX_w", "VIX_m", "KTS"]
# Full feature set for Markov model
MARKOV_FEATURES = ["RV_d", "RV_w", "RV_m", "VIX_d", "VIX_w", "VIX_m", "KTS", "JMP"]

# Mood-test parameters (AMBIGUITY: not specified in paper)
MOOD_WINDOW = 50       # Rolling window for Mood's test
MOOD_ALPHA = 0.05      # Significance threshold
MIN_SEGMENT_LEN = 20   # Minimum segment length

# XGBoost hyperparameter search space (from paper appendix)
XGB_PARAM_GRID = {
    "n_estimators": [50, 100, 200, 300],
    "max_depth": [3, 5, 7, 10],
    "learning_rate": list(np.linspace(0.01, 0.30, 10)),
    "subsample": list(np.linspace(0.6, 1.0, 5)),
    "colsample_bytree": list(np.linspace(0.6, 1.0, 5)),
    "gamma": [0, 0.1, 0.2, 0.3],
    "reg_alpha": [0, 0.01, 0.1, 1],
    "reg_lambda": [1, 1.5, 2, 3],
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. Markov Soft-Regime HAR (HMM)
# ─────────────────────────────────────────────────────────────────────────────

class MarkovRegimeHAR:
    """
    Markov soft-regime HAR model using Gaussian HMM posterior probabilities.

    Regime inference uses smoothed RV (y_tilde) only.
    Regression uses the full engineered feature set.

    Using hmmlearn.hmm.GaussianHMM — Context7 confirmed.
    """

    def __init__(self, n_regimes: int = 2, n_iter: int = 100, random_state: int = 42):
        self.n_regimes = n_regimes
        self.n_iter = n_iter
        self.random_state = random_state
        self.hmm_model: Optional[hmm.GaussianHMM] = None
        self.regime_coeffs: Optional[np.ndarray] = None  # (n_regimes, n_features+1)
        self.transition_matrix: Optional[np.ndarray] = None
        self.last_state_probs: Optional[np.ndarray] = None

    def fit(
        self,
        X_train_std: np.ndarray,
        y_train_std: np.ndarray,
        y_tilde: np.ndarray,
    ) -> "MarkovRegimeHAR":
        """
        Fit HMM on smoothed target, then fit regime-specific WLS regressions.

        Parameters
        ----------
        X_train_std : np.ndarray
            Standardized feature matrix (n_train, n_features).
        y_train_std : np.ndarray
            Standardized target vector (n_train,).
        y_tilde : np.ndarray
            5-day moving average of standardized y for HMM input (n_train,).
        """
        n = len(y_tilde)

        # Fit Gaussian HMM on y_tilde
        obs = y_tilde.reshape(-1, 1)
        best_hmm = None
        best_score = -np.inf

        for seed in [self.random_state, self.random_state + 1, self.random_state + 2]:
            try:
                model = hmm.GaussianHMM(
                    n_components=self.n_regimes,
                    covariance_type="diag",
                    n_iter=self.n_iter,
                    random_state=seed,
                    tol=1e-4,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(obs)
                score = model.score(obs)
                if score > best_score:
                    best_score = score
                    best_hmm = model
            except Exception as e:
                logger.debug("HMM fit failed (seed=%d): %s", seed, e)

        if best_hmm is None:
            logger.warning("All HMM fits failed; using uniform regime probabilities.")
            self.hmm_model = None
            gamma = np.ones((n, self.n_regimes)) / self.n_regimes
        else:
            self.hmm_model = best_hmm
            self.transition_matrix = best_hmm.transmat_
            # Posterior state probabilities (n_train, n_regimes)
            _, gamma = best_hmm.score_samples(obs)

        # Store last state distribution for recursive propagation
        self.last_state_probs = gamma[-1].copy()

        # Fit regime-specific WLS regressions
        X_with_const = np.column_stack([np.ones(len(X_train_std)), X_train_std])
        self.regime_coeffs = np.zeros((self.n_regimes, X_with_const.shape[1]))

        for k in range(self.n_regimes):
            weights = gamma[:, k]
            self.regime_coeffs[k] = safe_wls_fit(X_with_const, y_train_std, weights)

        return self

    def predict(
        self,
        X_test_std: np.ndarray,
        horizon: int = 1,
    ) -> np.ndarray:
        """
        Generate soft-regime predictions by propagating state distribution.

        Parameters
        ----------
        X_test_std : np.ndarray
            Standardized test feature matrix (n_test, n_features).
        horizon : int
            Forecast horizon for state propagation.

        Returns
        -------
        np.ndarray
            Predicted values in standardized space.
        """
        if self.regime_coeffs is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        # Propagate state distribution through transition matrix
        if self.transition_matrix is not None and self.last_state_probs is not None:
            state_probs = self.last_state_probs.copy()
            for _ in range(horizon):
                state_probs = state_probs @ self.transition_matrix
        else:
            state_probs = np.ones(self.n_regimes) / self.n_regimes

        X_with_const = np.column_stack([np.ones(len(X_test_std)), X_test_std])
        # Weighted mixture of regime-specific predictions
        preds = np.zeros(len(X_test_std))
        for k in range(self.n_regimes):
            preds += state_probs[k] * (X_with_const @ self.regime_coeffs[k])

        return preds


# ─────────────────────────────────────────────────────────────────────────────
# 2. Distributional Clustering Regime Model
# ─────────────────────────────────────────────────────────────────────────────

def mood_test_changepoints(
    y_tilde: np.ndarray,
    window: int = MOOD_WINDOW,
    alpha: float = MOOD_ALPHA,
    min_segment: int = MIN_SEGMENT_LEN,
) -> list[int]:
    """
    Identify change points using Mood's test for variance shifts.

    AMBIGUITY: Rolling window width=50, significance threshold=0.05,
    minimum segment length=20 are implementation choices not specified in paper.

    Parameters
    ----------
    y_tilde : np.ndarray
        Smoothed standardized target series.
    window : int
        Rolling window for Mood's test.
    alpha : float
        Significance threshold for change point detection.
    min_segment : int
        Minimum segment length to avoid over-segmentation.

    Returns
    -------
    list[int]
        List of change point indices (exclusive end of each segment).
    """
    n = len(y_tilde)
    changepoints = [0]
    last_cp = 0

    for i in range(window, n - window):
        if i - last_cp < min_segment:
            continue
        seg1 = y_tilde[last_cp:i]
        seg2 = y_tilde[i:i + window]
        if len(seg1) < 2 or len(seg2) < 2:
            continue
        try:
            _, pval = mood(seg1, seg2)
            if pval < alpha:
                changepoints.append(i)
                last_cp = i
        except Exception:
            continue

    changepoints.append(n)
    return changepoints


def segment_data(
    y_tilde: np.ndarray,
    changepoints: list[int],
) -> list[tuple[int, int]]:
    """
    Convert change point indices to (start, end) segment tuples.

    Parameters
    ----------
    y_tilde : np.ndarray
        Smoothed target series (used only for length validation).
    changepoints : list[int]
        Sorted list of change point indices including 0 and n.

    Returns
    -------
    list[tuple[int, int]]
        List of (start, end) index pairs (end is exclusive).
    """
    segments = []
    for i in range(len(changepoints) - 1):
        start = changepoints[i]
        end = changepoints[i + 1]
        if end - start >= MIN_SEGMENT_LEN:
            segments.append((start, end))
    return segments


def compute_wasserstein_distance_matrix(
    segments: list[tuple[int, int]],
    X: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """
    Compute pairwise squared 2-Wasserstein distances between segment distributions.

    Uses POT (Python Optimal Transport) for stable computation.
    AMBIGUITY: Uniform weights over observations within each segment.

    Parameters
    ----------
    segments : list[tuple[int, int]]
        List of (start, end) segment index pairs.
    X : np.ndarray
        Feature matrix (n_samples, n_features).
    y : np.ndarray
        Target vector (n_samples,).

    Returns
    -------
    np.ndarray
        Pairwise squared Wasserstein distance matrix (n_segments, n_segments).
    """
    try:
        import ot
    except ImportError:
        logger.warning("POT not available; using Euclidean centroid distances as fallback.")
        return _euclidean_centroid_distances(segments, X, y)

    n_seg = len(segments)
    dist_matrix = np.zeros((n_seg, n_seg))

    # Build segment feature+target matrices
    seg_data = []
    for start, end in segments:
        Xy = np.column_stack([X[start:end], y[start:end]])
        seg_data.append(Xy.astype(np.float64))

    for i in range(n_seg):
        for j in range(i + 1, n_seg):
            a = np.ones(len(seg_data[i])) / len(seg_data[i])
            b = np.ones(len(seg_data[j])) / len(seg_data[j])
            M = ot.dist(seg_data[i], seg_data[j], metric="sqeuclidean")
            try:
                w2_sq = ot.emd2(a, b, M)
            except Exception:
                w2_sq = np.sum((seg_data[i].mean(0) - seg_data[j].mean(0)) ** 2)
            dist_matrix[i, j] = w2_sq
            dist_matrix[j, i] = w2_sq

    return dist_matrix


def _euclidean_centroid_distances(
    segments: list[tuple[int, int]],
    X: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Fallback: pairwise squared Euclidean distances between segment centroids."""
    n_seg = len(segments)
    centroids = []
    for start, end in segments:
        Xy = np.column_stack([X[start:end], y[start:end]])
        centroids.append(Xy.mean(0))
    centroids = np.array(centroids)
    dist_matrix = np.zeros((n_seg, n_seg))
    for i in range(n_seg):
        for j in range(i + 1, n_seg):
            d = np.sum((centroids[i] - centroids[j]) ** 2)
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d
    return dist_matrix


def wasserstein_to_similarity_kernel(
    dist_matrix: np.ndarray,
    sigma: Optional[float] = None,
) -> np.ndarray:
    """
    Convert Wasserstein distance matrix to similarity kernel.

    K_ij = exp(-W_ij^2 / (2 * sigma^2))

    AMBIGUITY: Kernel bandwidth sigma is not specified in paper.
    Uses median heuristic: sigma = median of non-zero distances.

    Parameters
    ----------
    dist_matrix : np.ndarray
        Pairwise squared Wasserstein distance matrix.
    sigma : float, optional
        Kernel bandwidth. If None, uses median heuristic.

    Returns
    -------
    np.ndarray
        Similarity kernel matrix.
    """
    if sigma is None:
        nonzero = dist_matrix[dist_matrix > 0]
        sigma = float(np.median(nonzero)) if len(nonzero) > 0 else 1.0
        sigma = max(sigma, 1e-10)

    K = np.exp(-dist_matrix / (2 * sigma ** 2))
    return K


def spectral_cluster_segments(
    K: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> np.ndarray:
    """
    Apply spectral clustering to similarity kernel matrix.

    AMBIGUITY: Normalized Laplacian used; label assignment via k-means on eigenvectors.

    Parameters
    ----------
    K : np.ndarray
        Similarity kernel matrix (n_segments, n_segments).
    n_clusters : int
        Number of clusters (regimes).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Cluster labels for each segment (n_segments,).
    """
    n_seg = K.shape[0]
    if n_seg <= n_clusters:
        # Not enough segments; assign all to regime 0
        return np.zeros(n_seg, dtype=int)

    try:
        sc = SpectralClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            random_state=random_state,
            assign_labels="kmeans",
        )
        labels = sc.fit_predict(K)
    except Exception as e:
        logger.warning("Spectral clustering failed: %s. Using k-means fallback.", e)
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        labels = km.fit_predict(K)

    return labels


def assign_point_labels(
    n: int,
    segments: list[tuple[int, int]],
    segment_labels: np.ndarray,
) -> np.ndarray:
    """
    Assign each time point the label of its segment.

    Parameters
    ----------
    n : int
        Total number of time points.
    segments : list[tuple[int, int]]
        Segment (start, end) pairs.
    segment_labels : np.ndarray
        Cluster label for each segment.

    Returns
    -------
    np.ndarray
        Point-level regime labels (n,).
    """
    labels = np.zeros(n, dtype=int)
    for (start, end), label in zip(segments, segment_labels):
        labels[start:end] = label
    return labels


def train_xgb_classifier(
    X_train: np.ndarray,
    labels: np.ndarray,
    n_iter: int = 20,
    random_state: int = 42,
) -> "XGBClassifier":
    """
    Train XGBoost classifier to map feature vectors to regime labels.

    Uses randomized search over the paper's hyperparameter grid.
    AMBIGUITY: Full grid search is too expensive; randomized search used.

    Parameters
    ----------
    X_train : np.ndarray
        Feature matrix (n_samples, n_features).
    labels : np.ndarray
        Regime labels (n_samples,).
    n_iter : int
        Number of randomized search iterations.
    random_state : int
        Random seed.

    Returns
    -------
    XGBClassifier
        Fitted XGBoost classifier.
    """
    n_classes = len(np.unique(labels))
    if n_classes < 2:
        logger.warning("Only one class in labels; XGBoost classifier will be trivial.")

    base_clf = XGBClassifier(
        objective="multi:softprob" if n_classes > 2 else "binary:logistic",
        num_class=n_classes if n_classes > 2 else None,
        eval_metric="mlogloss" if n_classes > 2 else "logloss",
        use_label_encoder=False,
        random_state=random_state,
        verbosity=0,
    )

    # Encode labels to 0-indexed integers
    le = LabelEncoder()
    labels_enc = le.fit_transform(labels)

    # In fast mode, skip randomized search and use default params
    effective_n_iter = FAST_XGB_ITER if FAST_MODE else n_iter

    try:
        search = RandomizedSearchCV(
            base_clf,
            XGB_PARAM_GRID,
            n_iter=effective_n_iter,
            cv=3,
            scoring="accuracy",
            random_state=random_state,
            n_jobs=1,
            error_score="raise",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_train, labels_enc)
        clf = search.best_estimator_
    except Exception as e:
        logger.warning("XGBoost randomized search failed: %s. Using default params.", e)
        clf = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state,
            verbosity=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X_train, labels_enc)

    clf._label_encoder = le
    return clf


class DistributionalClusteringHAR:
    """
    Distributional clustering regime model for realized volatility forecasting.

    Pipeline:
    1. Mood-test segmentation on y_tilde
    2. Wasserstein distance matrix between segments
    3. Spectral clustering to assign regime labels
    4. OLS regression per regime
    5. XGBoost classifier for out-of-sample regime assignment

    Feature set: RV_d, RV_w, RV_m, VIX_d, VIX_w, VIX_m, JMP
    (KTS excluded per paper's distributional clustering specification)
    """

    def __init__(self, n_regimes: int = 2, random_state: int = 42):
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.regime_coeffs: Optional[np.ndarray] = None
        self.xgb_clf: Optional[XGBClassifier] = None
        self.n_regimes_actual: int = n_regimes

    def fit(
        self,
        X_train_std: np.ndarray,
        y_train_std: np.ndarray,
        y_tilde: np.ndarray,
    ) -> "DistributionalClusteringHAR":
        """
        Fit distributional clustering model on training window.

        Parameters
        ----------
        X_train_std : np.ndarray
            Standardized feature matrix (n_train, n_features).
        y_train_std : np.ndarray
            Standardized target vector (n_train,).
        y_tilde : np.ndarray
            Smoothed standardized target for Mood-test segmentation.
        """
        n = len(y_train_std)

        # Step 1: Mood-test segmentation
        changepoints = mood_test_changepoints(y_tilde)
        segments = segment_data(y_tilde, changepoints)

        if len(segments) < 2:
            # Fallback: split into two equal halves
            segments = [(0, n // 2), (n // 2, n)]

        # Step 2: Wasserstein distance matrix
        dist_matrix = compute_wasserstein_distance_matrix(segments, X_train_std, y_train_std)

        # Step 3: Similarity kernel and spectral clustering
        K = wasserstein_to_similarity_kernel(dist_matrix)
        n_clusters = min(self.n_regimes, len(segments))
        segment_labels = spectral_cluster_segments(K, n_clusters, self.random_state)
        self.n_regimes_actual = len(np.unique(segment_labels))

        # Step 4: Assign point-level labels
        point_labels = assign_point_labels(n, segments, segment_labels)

        # Step 5: Fit OLS per regime
        X_with_const = np.column_stack([np.ones(n), X_train_std])
        self.regime_coeffs = np.zeros((self.n_regimes_actual, X_with_const.shape[1]))

        for k in range(self.n_regimes_actual):
            mask = point_labels == k
            if mask.sum() < 5:
                logger.debug("Regime %d has too few samples; using global OLS.", k)
                self.regime_coeffs[k] = safe_ols_fit(X_with_const, y_train_std)
            else:
                self.regime_coeffs[k] = safe_ols_fit(X_with_const[mask], y_train_std[mask])

        # Step 6: Train XGBoost classifier on segment mean features
        seg_features = []
        seg_labels_for_clf = []
        for (start, end), label in zip(segments, segment_labels):
            seg_features.append(X_train_std[start:end].mean(0))
            seg_labels_for_clf.append(label)

        seg_features = np.array(seg_features)
        seg_labels_arr = np.array(seg_labels_for_clf)

        if len(np.unique(seg_labels_arr)) >= 2:
            self.xgb_clf = train_xgb_classifier(
                seg_features, seg_labels_arr, random_state=self.random_state
            )
        else:
            self.xgb_clf = None

        return self

    def predict(self, X_test_std: np.ndarray) -> np.ndarray:
        """
        Predict using hard regime assignment from XGBoost classifier.

        Parameters
        ----------
        X_test_std : np.ndarray
            Standardized test feature matrix (n_test, n_features).

        Returns
        -------
        np.ndarray
            Predicted values in standardized space.
        """
        if self.regime_coeffs is None:
            raise RuntimeError("Model not fitted.")

        X_with_const = np.column_stack([np.ones(len(X_test_std)), X_test_std])
        preds = np.zeros(len(X_test_std))

        if self.xgb_clf is not None:
            try:
                regime_labels = self.xgb_clf.predict(X_test_std)
                for i, k in enumerate(regime_labels):
                    k_idx = min(int(k), self.n_regimes_actual - 1)
                    preds[i] = X_with_const[i] @ self.regime_coeffs[k_idx]
            except Exception as e:
                logger.warning("XGBoost prediction failed: %s. Using regime 0.", e)
                preds = X_with_const @ self.regime_coeffs[0]
        else:
            preds = X_with_const @ self.regime_coeffs[0]

        return preds


# ─────────────────────────────────────────────────────────────────────────────
# 3. Coefficient-Based Soft Clustering Regime Model
# ─────────────────────────────────────────────────────────────────────────────

class CoefficientClusteringHAR:
    """
    Coefficient-based soft clustering regime model.

    Pipeline:
    1. Mood-test segmentation on y_tilde
    2. Local OLS/ridge regression per segment → coefficient vectors
    3. PCA on coefficient vectors
    4. Bayesian Gaussian Mixture Model on PCA-reduced coefficients
    5. Soft membership probabilities inherited to all points in segment
    6. Regime-specific WLS regressions
    7. XGBoost classifier for out-of-sample soft regime probabilities

    Feature set: RV_d, RV_w, RV_m, VIX_d, VIX_w, VIX_m, KTS
    (JMP excluded per paper's coefficient clustering specification)

    AMBIGUITY: PCA retains components explaining 95% variance or
    min(n_segments-1, n_coefficients).
    """

    def __init__(self, n_regimes: int = 2, random_state: int = 42):
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.regime_coeffs: Optional[np.ndarray] = None
        self.xgb_clf: Optional[XGBClassifier] = None
        self.n_regimes_actual: int = n_regimes
        self.pca: Optional[PCA] = None
        self.bgmm: Optional[BayesianGaussianMixture] = None

    def fit(
        self,
        X_train_std: np.ndarray,
        y_train_std: np.ndarray,
        y_tilde: np.ndarray,
    ) -> "CoefficientClusteringHAR":
        """
        Fit coefficient-based soft clustering model on training window.

        Parameters
        ----------
        X_train_std : np.ndarray
            Standardized feature matrix (n_train, n_features).
        y_train_std : np.ndarray
            Standardized target vector (n_train,).
        y_tilde : np.ndarray
            Smoothed standardized target for Mood-test segmentation.
        """
        n = len(y_train_std)

        # Step 1: Mood-test segmentation
        changepoints = mood_test_changepoints(y_tilde)
        segments = segment_data(y_tilde, changepoints)

        if len(segments) < 2:
            segments = [(0, n // 2), (n // 2, n)]

        # Step 2: Local OLS/ridge per segment → coefficient vectors
        X_with_const = np.column_stack([np.ones(n), X_train_std])
        seg_coeffs = []
        for start, end in segments:
            X_seg = X_with_const[start:end]
            y_seg = y_train_std[start:end]
            if len(y_seg) < X_seg.shape[1]:
                # Too few samples; use global OLS
                c = safe_ols_fit(X_with_const, y_train_std)
            else:
                c = safe_ols_fit(X_seg, y_seg)
            seg_coeffs.append(c)

        seg_coeffs_arr = np.array(seg_coeffs)  # (n_segments, n_features+1)

        # Step 3: PCA on coefficient vectors
        # AMBIGUITY: retain 95% variance or min(n_segments-1, n_coefficients)
        n_seg = len(segments)
        n_coeff = seg_coeffs_arr.shape[1]
        max_components = min(n_seg - 1, n_coeff, n_seg)
        max_components = max(max_components, 1)

        if n_seg > 1 and max_components >= 1:
            pca = PCA(n_components=max_components, random_state=self.random_state)
            try:
                pca.fit(seg_coeffs_arr)
                # Retain components explaining 95% variance
                cumvar = np.cumsum(pca.explained_variance_ratio_)
                n_retain = int(np.searchsorted(cumvar, 0.95)) + 1
                n_retain = min(n_retain, max_components)
                self.pca = PCA(n_components=n_retain, random_state=self.random_state)
                coeff_pca = self.pca.fit_transform(seg_coeffs_arr)
            except Exception as e:
                logger.warning("PCA failed: %s. Using raw coefficients.", e)
                self.pca = None
                coeff_pca = seg_coeffs_arr
        else:
            self.pca = None
            coeff_pca = seg_coeffs_arr

        # Step 4: Bayesian Gaussian Mixture Model on PCA-reduced coefficients
        n_components = min(self.n_regimes, n_seg)
        try:
            bgmm = BayesianGaussianMixture(
                n_components=n_components,
                covariance_type="full",
                random_state=self.random_state,
                max_iter=200,
                n_init=3,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bgmm.fit(coeff_pca)
            self.bgmm = bgmm
            # Segment-level soft membership probabilities (n_segments, n_regimes)
            seg_soft_probs = bgmm.predict_proba(coeff_pca)
            self.n_regimes_actual = seg_soft_probs.shape[1]
        except Exception as e:
            logger.warning("BGMM failed: %s. Using uniform probabilities.", e)
            self.bgmm = None
            seg_soft_probs = np.ones((n_seg, self.n_regimes)) / self.n_regimes
            self.n_regimes_actual = self.n_regimes

        # Step 5: Inherit segment soft memberships to all points
        point_soft_probs = np.zeros((n, self.n_regimes_actual))
        for i, (start, end) in enumerate(segments):
            point_soft_probs[start:end] = seg_soft_probs[i]

        # Step 6: Regime-specific WLS regressions
        self.regime_coeffs = np.zeros((self.n_regimes_actual, X_with_const.shape[1]))
        for k in range(self.n_regimes_actual):
            weights = point_soft_probs[:, k]
            self.regime_coeffs[k] = safe_wls_fit(X_with_const, y_train_std, weights)

        # Step 7: Train XGBoost classifier on segment mean features
        seg_features = []
        for start, end in segments:
            seg_features.append(X_train_std[start:end].mean(0))
        seg_features = np.array(seg_features)

        # Use hard labels from BGMM for XGBoost training
        seg_hard_labels = seg_soft_probs.argmax(axis=1)

        if len(np.unique(seg_hard_labels)) >= 2:
            self.xgb_clf = train_xgb_classifier(
                seg_features, seg_hard_labels, random_state=self.random_state
            )
        else:
            self.xgb_clf = None

        # Store segment soft probs for XGBoost probability prediction
        self._seg_soft_probs = seg_soft_probs
        self._seg_features = seg_features

        return self

    def predict(self, X_test_std: np.ndarray) -> np.ndarray:
        """
        Predict using soft regime probabilities from XGBoost classifier.

        yhat = sum_k p_k * x' beta^(k)

        Parameters
        ----------
        X_test_std : np.ndarray
            Standardized test feature matrix (n_test, n_features).

        Returns
        -------
        np.ndarray
            Predicted values in standardized space.
        """
        if self.regime_coeffs is None:
            raise RuntimeError("Model not fitted.")

        X_with_const = np.column_stack([np.ones(len(X_test_std)), X_test_std])
        preds = np.zeros(len(X_test_std))

        if self.xgb_clf is not None:
            try:
                # Get soft regime probabilities
                proba = self.xgb_clf.predict_proba(X_test_std)
                # Ensure shape matches n_regimes_actual
                if proba.shape[1] < self.n_regimes_actual:
                    pad = np.zeros((len(X_test_std), self.n_regimes_actual - proba.shape[1]))
                    proba = np.hstack([proba, pad])
                for k in range(self.n_regimes_actual):
                    preds += proba[:, k] * (X_with_const @ self.regime_coeffs[k])
            except Exception as e:
                logger.warning("XGBoost soft prediction failed: %s. Using regime 0.", e)
                preds = X_with_const @ self.regime_coeffs[0]
        else:
            preds = X_with_const @ self.regime_coeffs[0]

        return preds


# ─────────────────────────────────────────────────────────────────────────────
# Rolling Forecast Runner for Regime Models
# ─────────────────────────────────────────────────────────────────────────────

def run_regime_rolling_forecast(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_class,
    model_kwargs: dict,
    model_name: str,
    target_col: str = "RV",
    window: int = ROLLING_WINDOW,
    forecast_step: int = 5,
    subperiod: Optional[str] = None,
    non_recursive: bool = True,
) -> pd.DataFrame:
    """
    Run rolling window forecast for a regime-aware model.

    Parameters
    ----------
    df : pd.DataFrame
        Modeling dataset with feature columns and target column.
    feature_cols : list[str]
        Feature column names.
    model_class : class
        Regime model class (MarkovRegimeHAR, DistributionalClusteringHAR,
        or CoefficientClusteringHAR).
    model_kwargs : dict
        Keyword arguments for model instantiation.
    model_name : str
        Model identifier for output records.
    target_col : str
        Target column name.
    window : int
        Rolling estimation window size.
    forecast_step : int
        Step size between forecast origins.
    subperiod : str, optional
        Subperiod label for output records.
    non_recursive : bool
        If True, use target-aligned future predictors.

    Returns
    -------
    pd.DataFrame
        Forecast records.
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
            X_train, y_train, X_train
        )

        # Compute smoothed target for HMM/Mood-test
        y_tilde = compute_smoothed_target(y_train_std, window=5)

        # Fit model
        try:
            model = model_class(**model_kwargs)
            if isinstance(model, MarkovRegimeHAR):
                model.fit(X_train_std, y_train_std, y_tilde)
            else:
                model.fit(X_train_std, y_train_std, y_tilde)
        except Exception as e:
            logger.warning("Model fit failed at origin %s: %s", dates[train_end - 1], e)
            continue

        # Generate forecasts
        if non_recursive:
            for h in range(1, forecast_step + 1):
                target_idx = forecast_idx + h - 1
                if target_idx >= n:
                    break

                X_target = X_all[target_idx : target_idx + 1]
                X_target_std = (X_target - x_mean) / x_std

                try:
                    if isinstance(model, MarkovRegimeHAR):
                        y_pred_std = model.predict(X_target_std, horizon=h)
                    else:
                        y_pred_std = model.predict(X_target_std)
                    y_pred = inverse_transform_predictions(y_pred_std, y_mean, y_std)
                except Exception as e:
                    logger.debug("Prediction failed: %s", e)
                    continue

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
                        subperiod=subperiod,
                    )
                )
        else:
            X_test = X_all[forecast_idx : forecast_idx + 1]
            X_test_std = (X_test - x_mean) / x_std

            try:
                if isinstance(model, MarkovRegimeHAR):
                    y_pred_std = model.predict(X_test_std, horizon=1)
                else:
                    y_pred_std = model.predict(X_test_std)
                y_pred = inverse_transform_predictions(y_pred_std, y_mean, y_std)
            except Exception as e:
                logger.debug("Prediction failed: %s", e)
                continue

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
                    subperiod=subperiod,
                )
            )

    return pd.DataFrame(records)
