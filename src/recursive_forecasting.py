"""
Recursive forecasting module for realized volatility.

Implements single-recursive (RV only) and dual-recursive (RV + VIX jointly)
forecasting structures across all model families.

STRICT ANTI-LOOK-AHEAD RULES:
  - Only forecast-generated future RV/VIX values may enter future lagged features
  - KTS and JMP are excluded from recursive predictors (not forecasted)
  - Actual future RV/VIX must never leak into recursive features

AMBIGUITY: VIX forecasting equation is not specified in paper.
Implemented as symmetric HAR-style: VIX_t = f(VIX_d, VIX_w, VIX_m, RV_d, RV_w, RV_m)
"""

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd

from src.feature_engineering import standardize_within_window, inverse_transform_predictions
from src.har_models import fit_har_window, predict_har_window
from src.regime_models import (
    MarkovRegimeHAR,
    DistributionalClusteringHAR,
    CoefficientClusteringHAR,
    MARKOV_FEATURES,
)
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

# Fast mode flag: set to True externally to use step=20 for quick validation
FAST_MODE: bool = False
FAST_ROLLING_STEP: int = 20

# Recursive feature sets (KTS and JMP excluded — not forecasted)
# Single-recursive: RV lags only
SINGLE_REC_RV_FEATURES = ["RV_d", "RV_w", "RV_m"]
# Dual-recursive: RV + VIX lags
DUAL_REC_RV_FEATURES = ["RV_d", "RV_w", "RV_m", "VIX_d", "VIX_w", "VIX_m"]
# VIX forecasting equation (symmetric HAR-style)
DUAL_REC_VIX_FEATURES = ["VIX_d", "VIX_w", "VIX_m", "RV_d", "RV_w", "RV_m"]

WEEKLY_WINDOW = 5
MONTHLY_WINDOW = 22


def build_lag_features_from_buffer(
    rv_buffer: np.ndarray,
    vix_buffer: Optional[np.ndarray] = None,
    include_vix: bool = False,
) -> np.ndarray:
    """
    Build daily/weekly/monthly lag features from rolling history buffers.

    Parameters
    ----------
    rv_buffer : np.ndarray
        RV history buffer (at least 22 values for monthly lag).
    vix_buffer : np.ndarray, optional
        VIX history buffer (at least 22 values for monthly lag).
    include_vix : bool
        If True, include VIX lag features.

    Returns
    -------
    np.ndarray
        Feature vector [RV_d, RV_w, RV_m, (VIX_d, VIX_w, VIX_m)].
    """
    if len(rv_buffer) < MONTHLY_WINDOW:
        raise ValueError(f"RV buffer too short: {len(rv_buffer)} < {MONTHLY_WINDOW}")

    rv_d = rv_buffer[-1]
    rv_w = rv_buffer[-WEEKLY_WINDOW:].mean()
    rv_m = rv_buffer[-MONTHLY_WINDOW:].mean()

    features = [rv_d, rv_w, rv_m]

    if include_vix and vix_buffer is not None:
        if len(vix_buffer) < MONTHLY_WINDOW:
            raise ValueError(f"VIX buffer too short: {len(vix_buffer)} < {MONTHLY_WINDOW}")
        vix_d = vix_buffer[-1]
        vix_w = vix_buffer[-WEEKLY_WINDOW:].mean()
        vix_m = vix_buffer[-MONTHLY_WINDOW:].mean()
        features.extend([vix_d, vix_w, vix_m])

    return np.array(features, dtype=np.float64)


class SingleRecursiveHAR:
    """
    Single-recursive HAR model: forecasts RV step-by-step using only RV lags.

    Strict no-look-ahead: only actual historical + previously forecasted RV
    values enter the lag buffers.
    """

    def __init__(self):
        self.rv_coeffs: Optional[np.ndarray] = None
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> "SingleRecursiveHAR":
        """Fit single-recursive HAR on training window."""
        X_train_std, y_train_std, _, x_mean, x_std, y_mean, y_std = standardize_within_window(
            X_train, y_train, X_train
        )
        self.x_mean = x_mean
        self.x_std = x_std
        self.y_mean = y_mean
        self.y_std = y_std
        self.rv_coeffs = fit_har_window(X_train_std, y_train_std)
        return self

    def forecast(
        self,
        rv_history: np.ndarray,
        horizon: int,
    ) -> np.ndarray:
        """
        Generate H-step recursive RV forecasts.

        Parameters
        ----------
        rv_history : np.ndarray
            Historical RV values (at least 22 values).
        horizon : int
            Forecast horizon.

        Returns
        -------
        np.ndarray
            Forecasted RV values for steps 1..H.
        """
        rv_buf = list(rv_history[-MONTHLY_WINDOW:])
        forecasts = []

        for h in range(horizon):
            x = build_lag_features_from_buffer(np.array(rv_buf), include_vix=False)
            x_std = (x - self.x_mean) / self.x_std
            y_pred_std = predict_har_window(x_std.reshape(1, -1), self.rv_coeffs)
            y_pred = inverse_transform_predictions(y_pred_std, self.y_mean, self.y_std)
            forecasts.append(float(y_pred[0]))
            rv_buf.append(float(y_pred[0]))
            if len(rv_buf) > MONTHLY_WINDOW:
                rv_buf = rv_buf[-MONTHLY_WINDOW:]

        return np.array(forecasts)


class DualRecursiveHAR:
    """
    Dual-recursive HAR model: jointly forecasts RV and VIX step-by-step.

    VIX forecasting equation (AMBIGUITY — not specified in paper):
    VIX_t = f(VIX_d, VIX_w, VIX_m, RV_d, RV_w, RV_m)
    Implemented as symmetric HAR-style specification.
    """

    def __init__(self):
        self.rv_coeffs: Optional[np.ndarray] = None
        self.vix_coeffs: Optional[np.ndarray] = None
        self.rv_x_mean: Optional[np.ndarray] = None
        self.rv_x_std: Optional[np.ndarray] = None
        self.rv_y_mean: float = 0.0
        self.rv_y_std: float = 1.0
        self.vix_x_mean: Optional[np.ndarray] = None
        self.vix_x_std: Optional[np.ndarray] = None
        self.vix_y_mean: float = 0.0
        self.vix_y_std: float = 1.0

    def fit(
        self,
        X_rv_train: np.ndarray,
        y_rv_train: np.ndarray,
        X_vix_train: np.ndarray,
        y_vix_train: np.ndarray,
    ) -> "DualRecursiveHAR":
        """
        Fit dual-recursive HAR: separate equations for RV and VIX.

        Parameters
        ----------
        X_rv_train : np.ndarray
            RV equation features (n_train, 6): [RV_d, RV_w, RV_m, VIX_d, VIX_w, VIX_m]
        y_rv_train : np.ndarray
            RV target (n_train,).
        X_vix_train : np.ndarray
            VIX equation features (n_train, 6): [VIX_d, VIX_w, VIX_m, RV_d, RV_w, RV_m]
        y_vix_train : np.ndarray
            VIX target (n_train,).
        """
        # RV equation
        X_rv_std, y_rv_std, _, xm, xs, ym, ys = standardize_within_window(
            X_rv_train, y_rv_train, X_rv_train
        )
        self.rv_x_mean, self.rv_x_std = xm, xs
        self.rv_y_mean, self.rv_y_std = ym, ys
        self.rv_coeffs = fit_har_window(X_rv_std, y_rv_std)

        # VIX equation
        X_vix_std, y_vix_std, _, xm, xs, ym, ys = standardize_within_window(
            X_vix_train, y_vix_train, X_vix_train
        )
        self.vix_x_mean, self.vix_x_std = xm, xs
        self.vix_y_mean, self.vix_y_std = ym, ys
        self.vix_coeffs = fit_har_window(X_vix_std, y_vix_std)

        return self

    def forecast(
        self,
        rv_history: np.ndarray,
        vix_history: np.ndarray,
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate H-step dual-recursive RV and VIX forecasts.

        Parameters
        ----------
        rv_history : np.ndarray
            Historical RV values (at least 22 values).
        vix_history : np.ndarray
            Historical VIX values (at least 22 values).
        horizon : int
            Forecast horizon.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (rv_forecasts, vix_forecasts) for steps 1..H.
        """
        rv_buf = list(rv_history[-MONTHLY_WINDOW:])
        vix_buf = list(vix_history[-MONTHLY_WINDOW:])
        rv_forecasts = []
        vix_forecasts = []

        for h in range(horizon):
            # Step 1: Forecast VIX using VIX and RV lags
            x_vix = build_lag_features_from_buffer(
                np.array(rv_buf), np.array(vix_buf), include_vix=True
            )
            # VIX equation: [VIX_d, VIX_w, VIX_m, RV_d, RV_w, RV_m]
            x_vix_reordered = np.array([
                x_vix[3], x_vix[4], x_vix[5],  # VIX_d, VIX_w, VIX_m
                x_vix[0], x_vix[1], x_vix[2],  # RV_d, RV_w, RV_m
            ])
            x_vix_std = (x_vix_reordered - self.vix_x_mean) / self.vix_x_std
            vix_pred_std = predict_har_window(x_vix_std.reshape(1, -1), self.vix_coeffs)
            vix_pred = inverse_transform_predictions(vix_pred_std, self.vix_y_mean, self.vix_y_std)

            # Step 2: Forecast RV using RV and predicted VIX lags
            x_rv = build_lag_features_from_buffer(
                np.array(rv_buf), np.array(vix_buf), include_vix=True
            )
            x_rv_std = (x_rv - self.rv_x_mean) / self.rv_x_std
            rv_pred_std = predict_har_window(x_rv_std.reshape(1, -1), self.rv_coeffs)
            rv_pred = inverse_transform_predictions(rv_pred_std, self.rv_y_mean, self.rv_y_std)

            rv_forecasts.append(float(rv_pred[0]))
            vix_forecasts.append(float(vix_pred[0]))

            # Update buffers with forecasted values
            rv_buf.append(float(rv_pred[0]))
            vix_buf.append(float(vix_pred[0]))
            if len(rv_buf) > MONTHLY_WINDOW:
                rv_buf = rv_buf[-MONTHLY_WINDOW:]
            if len(vix_buf) > MONTHLY_WINDOW:
                vix_buf = vix_buf[-MONTHLY_WINDOW:]

        return np.array(rv_forecasts), np.array(vix_forecasts)


class SingleRecursiveMarkov:
    """Single-recursive Markov regime-switching HAR (RV lags only)."""

    def __init__(self, n_regimes: int = 2, random_state: int = 42):
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.model: Optional[MarkovRegimeHAR] = None
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "SingleRecursiveMarkov":
        X_std, y_std, _, xm, xs, ym, ys = standardize_within_window(X_train, y_train, X_train)
        self.x_mean, self.x_std = xm, xs
        self.y_mean, self.y_std = ym, ys
        y_tilde = compute_smoothed_target(y_std)
        self.model = MarkovRegimeHAR(n_regimes=self.n_regimes, random_state=self.random_state)
        self.model.fit(X_std, y_std, y_tilde)
        return self

    def forecast(self, rv_history: np.ndarray, horizon: int) -> np.ndarray:
        rv_buf = list(rv_history[-MONTHLY_WINDOW:])
        forecasts = []
        for h in range(horizon):
            x = build_lag_features_from_buffer(np.array(rv_buf), include_vix=False)
            x_std = (x - self.x_mean) / self.x_std
            y_pred_std = self.model.predict(x_std.reshape(1, -1), horizon=h + 1)
            y_pred = inverse_transform_predictions(y_pred_std, self.y_mean, self.y_std)
            forecasts.append(float(y_pred[0]))
            rv_buf.append(float(y_pred[0]))
            if len(rv_buf) > MONTHLY_WINDOW:
                rv_buf = rv_buf[-MONTHLY_WINDOW:]
        return np.array(forecasts)


class DualRecursiveMarkov:
    """Dual-recursive Markov regime-switching HAR (RV + VIX)."""

    def __init__(self, n_regimes: int = 2, random_state: int = 42):
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.rv_model: Optional[MarkovRegimeHAR] = None
        self.vix_model: Optional[MarkovRegimeHAR] = None
        self.rv_x_mean: Optional[np.ndarray] = None
        self.rv_x_std: Optional[np.ndarray] = None
        self.rv_y_mean: float = 0.0
        self.rv_y_std: float = 1.0
        self.vix_x_mean: Optional[np.ndarray] = None
        self.vix_x_std: Optional[np.ndarray] = None
        self.vix_y_mean: float = 0.0
        self.vix_y_std: float = 1.0

    def fit(
        self,
        X_rv_train: np.ndarray,
        y_rv_train: np.ndarray,
        X_vix_train: np.ndarray,
        y_vix_train: np.ndarray,
    ) -> "DualRecursiveMarkov":
        # RV model
        X_rv_std, y_rv_std, _, xm, xs, ym, ys = standardize_within_window(
            X_rv_train, y_rv_train, X_rv_train
        )
        self.rv_x_mean, self.rv_x_std = xm, xs
        self.rv_y_mean, self.rv_y_std = ym, ys
        y_tilde_rv = compute_smoothed_target(y_rv_std)
        self.rv_model = MarkovRegimeHAR(n_regimes=self.n_regimes, random_state=self.random_state)
        self.rv_model.fit(X_rv_std, y_rv_std, y_tilde_rv)

        # VIX model
        X_vix_std, y_vix_std, _, xm, xs, ym, ys = standardize_within_window(
            X_vix_train, y_vix_train, X_vix_train
        )
        self.vix_x_mean, self.vix_x_std = xm, xs
        self.vix_y_mean, self.vix_y_std = ym, ys
        y_tilde_vix = compute_smoothed_target(y_vix_std)
        self.vix_model = MarkovRegimeHAR(n_regimes=self.n_regimes, random_state=self.random_state)
        self.vix_model.fit(X_vix_std, y_vix_std, y_tilde_vix)

        return self

    def forecast(
        self,
        rv_history: np.ndarray,
        vix_history: np.ndarray,
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        rv_buf = list(rv_history[-MONTHLY_WINDOW:])
        vix_buf = list(vix_history[-MONTHLY_WINDOW:])
        rv_forecasts = []
        vix_forecasts = []

        for h in range(horizon):
            x_full = build_lag_features_from_buffer(
                np.array(rv_buf), np.array(vix_buf), include_vix=True
            )
            # VIX: [VIX_d, VIX_w, VIX_m, RV_d, RV_w, RV_m]
            x_vix = np.array([x_full[3], x_full[4], x_full[5], x_full[0], x_full[1], x_full[2]])
            x_vix_std = (x_vix - self.vix_x_mean) / self.vix_x_std
            vix_pred_std = self.vix_model.predict(x_vix_std.reshape(1, -1), horizon=h + 1)
            vix_pred = inverse_transform_predictions(vix_pred_std, self.vix_y_mean, self.vix_y_std)

            # RV: [RV_d, RV_w, RV_m, VIX_d, VIX_w, VIX_m]
            x_rv_std = (x_full - self.rv_x_mean) / self.rv_x_std
            rv_pred_std = self.rv_model.predict(x_rv_std.reshape(1, -1), horizon=h + 1)
            rv_pred = inverse_transform_predictions(rv_pred_std, self.rv_y_mean, self.rv_y_std)

            rv_forecasts.append(float(rv_pred[0]))
            vix_forecasts.append(float(vix_pred[0]))

            rv_buf.append(float(rv_pred[0]))
            vix_buf.append(float(vix_pred[0]))
            if len(rv_buf) > MONTHLY_WINDOW:
                rv_buf = rv_buf[-MONTHLY_WINDOW:]
            if len(vix_buf) > MONTHLY_WINDOW:
                vix_buf = vix_buf[-MONTHLY_WINDOW:]

        return np.array(rv_forecasts), np.array(vix_forecasts)


def run_recursive_rolling_forecast(
    df: pd.DataFrame,
    rv_col: str = "RV",
    vix_col: str = "VIX",
    model_family: str = "HAR",
    recursive_structure: str = "single",
    horizon: int = 5,
    window: int = ROLLING_WINDOW,
    subperiod: Optional[str] = None,
    n_regimes: int = 2,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Run rolling recursive forecast for a given model family and structure.

    Parameters
    ----------
    df : pd.DataFrame
        Modeling dataset with RV and VIX columns plus lag features.
    rv_col : str
        RV column name.
    vix_col : str
        VIX column name (used for dual-recursive).
    model_family : str
        One of 'HAR', 'Markov', 'Distributional', 'Coefficient'.
    recursive_structure : str
        'single' or 'dual'.
    horizon : int
        Forecast horizon (5 or 10).
    window : int
        Rolling estimation window size.
    subperiod : str, optional
        Subperiod label.
    n_regimes : int
        Number of regimes for regime-aware models.
    random_state : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Forecast records with horizon-level detail.
    """
    # Build arrays
    rv_all = df[rv_col].values.astype(np.float64)
    vix_all = df[vix_col].values.astype(np.float64) if vix_col in df.columns else None
    dates = df.index
    n = len(df)

    # Single-recursive feature columns (RV lags only)
    single_feat_cols = [c for c in SINGLE_REC_RV_FEATURES if c in df.columns]
    # Dual-recursive feature columns (RV + VIX lags)
    dual_feat_cols = [c for c in DUAL_REC_RV_FEATURES if c in df.columns]

    records = []
    roll_step = FAST_ROLLING_STEP if FAST_MODE else 1
    indices = rolling_window_indices(n, window=window, step=roll_step)

    for train_start, train_end, forecast_idx in indices:
        if forecast_idx + horizon - 1 >= n:
            break

        # Training data
        rv_train = rv_all[train_start:train_end]
        rv_history = rv_train  # Full training window as history buffer

        if recursive_structure == "dual" and vix_all is not None:
            vix_train = vix_all[train_start:train_end]
            vix_history = vix_train
        else:
            vix_train = None
            vix_history = None

        origin_date = dates[train_end - 1]

        try:
            if model_family == "HAR":
                if recursive_structure == "single":
                    X_train = df[single_feat_cols].values[train_start:train_end].astype(np.float64)
                    model = SingleRecursiveHAR()
                    model.fit(X_train, rv_train)
                    rv_preds = model.forecast(rv_history, horizon)
                else:
                    X_rv_train = df[dual_feat_cols].values[train_start:train_end].astype(np.float64)
                    X_vix_train = _build_vix_features(df, train_start, train_end)
                    model = DualRecursiveHAR()
                    model.fit(X_rv_train, rv_train, X_vix_train, vix_train)
                    rv_preds, _ = model.forecast(rv_history, vix_history, horizon)

            elif model_family == "Markov":
                if recursive_structure == "single":
                    X_train = df[single_feat_cols].values[train_start:train_end].astype(np.float64)
                    model = SingleRecursiveMarkov(n_regimes=n_regimes, random_state=random_state)
                    model.fit(X_train, rv_train)
                    rv_preds = model.forecast(rv_history, horizon)
                else:
                    X_rv_train = df[dual_feat_cols].values[train_start:train_end].astype(np.float64)
                    X_vix_train = _build_vix_features(df, train_start, train_end)
                    model = DualRecursiveMarkov(n_regimes=n_regimes, random_state=random_state)
                    model.fit(X_rv_train, rv_train, X_vix_train, vix_train)
                    rv_preds, _ = model.forecast(rv_history, vix_history, horizon)

            elif model_family in ("Distributional", "Coefficient"):
                # For clustering models, use single-step recursive with regime re-use
                feat_cols = single_feat_cols if recursive_structure == "single" else dual_feat_cols
                X_train = df[feat_cols].values[train_start:train_end].astype(np.float64)
                rv_preds = _run_clustering_recursive(
                    df, feat_cols, train_start, train_end, rv_all, vix_all,
                    model_family, recursive_structure, horizon, n_regimes, random_state
                )
            else:
                raise ValueError(f"Unknown model family: {model_family}")

        except Exception as e:
            logger.warning(
                "Recursive forecast failed at origin %s (model=%s, structure=%s): %s",
                origin_date, model_family, recursive_structure, e
            )
            continue

        # Record forecasts
        for h_idx, rv_pred in enumerate(rv_preds):
            target_idx = forecast_idx + h_idx
            if target_idx >= n:
                break
            target_date = dates[target_idx]
            actual_rv = rv_all[target_idx]

            records.append(
                format_forecast_record(
                    model=f"{model_family}_{recursive_structure}",
                    origin_date=origin_date,
                    target_date=target_date,
                    horizon=h_idx + 1,
                    actual_rv=float(actual_rv),
                    predicted_rv=float(rv_pred),
                    subperiod=subperiod,
                    recursive_structure=recursive_structure,
                )
            )

    return pd.DataFrame(records)


def _build_vix_features(
    df: pd.DataFrame,
    train_start: int,
    train_end: int,
) -> np.ndarray:
    """Build VIX equation feature matrix [VIX_d, VIX_w, VIX_m, RV_d, RV_w, RV_m]."""
    vix_cols = ["VIX_d", "VIX_w", "VIX_m"]
    rv_cols = ["RV_d", "RV_w", "RV_m"]
    available_vix = [c for c in vix_cols if c in df.columns]
    available_rv = [c for c in rv_cols if c in df.columns]
    all_cols = available_vix + available_rv
    return df[all_cols].values[train_start:train_end].astype(np.float64)


def _run_clustering_recursive(
    df: pd.DataFrame,
    feat_cols: list[str],
    train_start: int,
    train_end: int,
    rv_all: np.ndarray,
    vix_all: Optional[np.ndarray],
    model_family: str,
    recursive_structure: str,
    horizon: int,
    n_regimes: int,
    random_state: int,
) -> np.ndarray:
    """
    Run recursive forecasting for clustering-based regime models.

    Fits the model once on the training window, then generates recursive
    forecasts by updating lag buffers at each step.
    """
    X_train = df[feat_cols].values[train_start:train_end].astype(np.float64)
    y_train = rv_all[train_start:train_end]

    X_train_std, y_train_std, _, x_mean, x_std, y_mean, y_std = standardize_within_window(
        X_train, y_train, X_train
    )
    y_tilde = compute_smoothed_target(y_train_std)

    if model_family == "Distributional":
        model = DistributionalClusteringHAR(n_regimes=n_regimes, random_state=random_state)
    else:
        model = CoefficientClusteringHAR(n_regimes=n_regimes, random_state=random_state)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train_std, y_train_std, y_tilde)

    # Recursive forecasting
    rv_buf = list(rv_all[train_start:train_end][-MONTHLY_WINDOW:])
    vix_buf = list(vix_all[train_start:train_end][-MONTHLY_WINDOW:]) if (
        vix_all is not None and recursive_structure == "dual"
    ) else None

    include_vix = recursive_structure == "dual" and vix_buf is not None
    rv_preds = []

    for h in range(horizon):
        try:
            x = build_lag_features_from_buffer(
                np.array(rv_buf),
                np.array(vix_buf) if vix_buf else None,
                include_vix=include_vix,
            )
            # Pad or trim to match training feature dimension
            n_feat = X_train.shape[1]
            if len(x) < n_feat:
                x = np.pad(x, (0, n_feat - len(x)))
            elif len(x) > n_feat:
                x = x[:n_feat]

            x_std = (x - x_mean) / x_std
            y_pred_std = model.predict(x_std.reshape(1, -1))
            y_pred = inverse_transform_predictions(y_pred_std, y_mean, y_std)
            rv_preds.append(float(y_pred[0]))

            rv_buf.append(float(y_pred[0]))
            if len(rv_buf) > MONTHLY_WINDOW:
                rv_buf = rv_buf[-MONTHLY_WINDOW:]

            if vix_buf is not None:
                # Simple VIX forecast: last value (naive)
                vix_buf.append(vix_buf[-1])
                if len(vix_buf) > MONTHLY_WINDOW:
                    vix_buf = vix_buf[-MONTHLY_WINDOW:]

        except Exception as e:
            logger.debug("Clustering recursive step %d failed: %s", h, e)
            rv_preds.append(rv_buf[-1] if rv_buf else float(y_train.mean()))

    return np.array(rv_preds)
