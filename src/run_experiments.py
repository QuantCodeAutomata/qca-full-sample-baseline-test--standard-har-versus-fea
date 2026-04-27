"""
Main experiment runner for HAR realized volatility forecasting experiments.

Runs all three experiments and saves results to results/ directory.

Usage:
    python src/run_experiments.py [--synthetic] [--exp {1,2,3,all}]
"""

import argparse
import logging
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_ingestion import load_or_generate_synthetic_data
from src.feature_engineering import build_full_daily_features, build_modeling_dataset
from src.har_models import (
    run_full_sample_comparison,
    run_har_residual_diagnostics,
    build_summary_table,
    STD_HAR_FEATURES,
    ENG_HAR_FEATURES,
)
from src.regime_models import (
    MarkovRegimeHAR,
    DistributionalClusteringHAR,
    CoefficientClusteringHAR,
    run_regime_rolling_forecast,
    DIST_CLUSTER_FEATURES,
    COEFF_CLUSTER_FEATURES,
    MARKOV_FEATURES,
)
from src.recursive_forecasting import run_recursive_rolling_forecast
from src.utils import (
    ROLLING_WINDOW,
    compute_metrics,
    subperiod_mask,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR = Path(__file__).parent.parent / "data"

# Subperiod configurations
SUBPERIODS = {
    "pre-COVID": {
        "non_recursive_horizon": 5,
        "har_regimes": 1,
        "markov_regimes": 3,
        "dist_regimes": 2,
        "coeff_regimes": 2,
    },
    "COVID": {
        "non_recursive_horizon": 10,
        "har_regimes": 1,
        "markov_regimes": 2,
        "dist_regimes": 2,
        "coeff_regimes": 2,
    },
    "post-COVID": {
        "non_recursive_horizon": 5,
        "har_regimes": 1,
        "markov_regimes": 2,
        "dist_regimes": 2,
        "coeff_regimes": 2,
    },
}


def setup_results_dir() -> None:
    """Create results directory if it doesn't exist."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_data(use_synthetic: bool = False) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Load and preprocess all data."""
    logger.info("Loading data (synthetic=%s)...", use_synthetic)

    spx_df, vix_raw = load_or_generate_synthetic_data(
        from_date="2014-05-01",
        to_date="2025-05-27",
        spx_cache=str(DATA_DIR / "spx_5min.csv"),
        vix_cache=str(DATA_DIR / "vix_daily.csv"),
        use_synthetic=use_synthetic,
    )

    logger.info("Computing daily features...")
    rv, vix, kts, bv, jmp = build_full_daily_features(spx_df, vix_raw)

    logger.info(
        "Data loaded: %d trading days, RV range [%.4f, %.4f]",
        len(rv), rv.min(), rv.max()
    )
    logger.info("First RV date: %s, Last RV date: %s", rv.index[0], rv.index[-1])

    return rv, vix, kts, bv, jmp


def run_experiment_1(
    df_std: pd.DataFrame,
    df_eng: pd.DataFrame,
) -> dict:
    """
    Experiment 1: Full-sample baseline test.

    Standard HAR vs Feature-Engineered HAR over full sample.
    """
    logger.info("=" * 60)
    logger.info("EXPERIMENT 1: Full-Sample Baseline Test")
    logger.info("=" * 60)

    forecasts_std, forecasts_eng, metrics = run_full_sample_comparison(
        df_std, df_eng, window=ROLLING_WINDOW, forecast_step=5
    )

    # Save forecast files
    if len(forecasts_std) > 0:
        forecasts_std.to_csv(RESULTS_DIR / "exp1_forecasts_standard_har.csv", index=False)
        logger.info("Saved standard HAR forecasts: %d records", len(forecasts_std))

    if len(forecasts_eng) > 0:
        forecasts_eng.to_csv(RESULTS_DIR / "exp1_forecasts_engineered_har.csv", index=False)
        logger.info("Saved engineered HAR forecasts: %d records", len(forecasts_eng))

    # Summary table
    summary = build_summary_table(metrics)
    summary.to_csv(RESULTS_DIR / "exp1_summary_table.csv")
    logger.info("\nExperiment 1 Summary Table:\n%s", summary.to_string())

    # Residual diagnostics on standard HAR
    try:
        diag = run_har_residual_diagnostics(df_std, STD_HAR_FEATURES)
        logger.info("Standard HAR diagnostics: %s", diag)
        pd.Series(diag).to_csv(RESULTS_DIR / "exp1_har_diagnostics.csv", header=True)
    except Exception as e:
        logger.warning("Diagnostics failed: %s", e)

    # Plot forecast comparison
    _plot_exp1_forecasts(forecasts_std, forecasts_eng)

    return metrics


def _plot_exp1_forecasts(
    forecasts_std: pd.DataFrame,
    forecasts_eng: pd.DataFrame,
) -> None:
    """Plot actual vs predicted RV for both models."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    for ax, fc, title in [
        (axes[0], forecasts_std, "Standard HAR"),
        (axes[1], forecasts_eng, "Feature-Engineered HAR"),
    ]:
        if len(fc) == 0:
            ax.set_title(f"{title} — No forecasts")
            continue
        fc_h1 = fc[fc["horizon"] == 1].copy()
        if len(fc_h1) == 0:
            fc_h1 = fc.copy()
        fc_h1 = fc_h1.sort_values("target_date")
        ax.plot(fc_h1["target_date"], fc_h1["actual_rv"], label="Actual RV", alpha=0.7, linewidth=0.8)
        ax.plot(fc_h1["target_date"], fc_h1["predicted_rv"], label="Predicted RV", alpha=0.7, linewidth=0.8)
        ax.set_title(title)
        ax.set_ylabel("Realized Volatility")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date")
    plt.suptitle("Experiment 1: Full-Sample HAR Forecast Comparison", fontsize=12)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp1_forecast_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved Exp1 forecast comparison plot.")


def run_experiment_2(
    df_std: pd.DataFrame,
    df_eng: pd.DataFrame,
    rv: pd.Series,
    vix: pd.Series,
    kts: pd.Series,
    jmp: pd.Series,
) -> dict:
    """
    Experiment 2: Non-recursive regime-switching comparison by subperiod.
    """
    logger.info("=" * 60)
    logger.info("EXPERIMENT 2: Non-Recursive Regime-Switching Comparison")
    logger.info("=" * 60)

    all_metrics = {}
    all_forecasts = []

    for subperiod, config in SUBPERIODS.items():
        logger.info("--- Subperiod: %s ---", subperiod)

        # Get subperiod mask
        mask = subperiod_mask(df_eng.index, subperiod)
        df_sub_eng = df_eng[mask.values]
        df_sub_std = df_std[mask.values if mask.index.equals(df_std.index) else
                            subperiod_mask(df_std.index, subperiod).values]

        if len(df_sub_eng) < ROLLING_WINDOW + 10:
            logger.warning("Subperiod %s too short (%d obs); skipping.", subperiod, len(df_sub_eng))
            continue

        horizon = config["non_recursive_horizon"]
        subperiod_metrics = {}

        # 1. HAR benchmark (feature-engineered single-regime)
        # AMBIGUITY: Using feature-engineered HAR as benchmark in regime tables
        logger.info("  Fitting HAR benchmark...")
        from src.har_models import run_har_rolling_forecast
        fc_har = run_har_rolling_forecast(
            df_sub_eng,
            feature_cols=ENG_HAR_FEATURES,
            model_name="HAR_benchmark",
            window=ROLLING_WINDOW,
            forecast_step=horizon,
            non_recursive=True,
        )
        fc_har["subperiod"] = subperiod
        if len(fc_har) > 0:
            subperiod_metrics["HAR_benchmark"] = compute_metrics(
                fc_har["actual_rv"].values, fc_har["predicted_rv"].values
            )

        # 2. Markov soft-regime HAR
        logger.info("  Fitting Markov regime model...")
        n_markov = config["markov_regimes"]
        # Build Markov feature dataset
        df_markov = _build_subperiod_df(rv, vix, kts, jmp, subperiod, MARKOV_FEATURES)
        if df_markov is not None and len(df_markov) >= ROLLING_WINDOW + 10:
            fc_markov = run_regime_rolling_forecast(
                df_markov,
                feature_cols=MARKOV_FEATURES,
                model_class=MarkovRegimeHAR,
                model_kwargs={"n_regimes": n_markov, "random_state": 42},
                model_name="Markov",
                window=ROLLING_WINDOW,
                forecast_step=horizon,
                subperiod=subperiod,
                non_recursive=True,
            )
            if len(fc_markov) > 0:
                subperiod_metrics["Markov"] = compute_metrics(
                    fc_markov["actual_rv"].values, fc_markov["predicted_rv"].values
                )
                all_forecasts.append(fc_markov)

        # 3. Distributional clustering
        logger.info("  Fitting distributional clustering model...")
        n_dist = config["dist_regimes"]
        df_dist = _build_subperiod_df(rv, vix, kts, jmp, subperiod, DIST_CLUSTER_FEATURES)
        if df_dist is not None and len(df_dist) >= ROLLING_WINDOW + 10:
            fc_dist = run_regime_rolling_forecast(
                df_dist,
                feature_cols=DIST_CLUSTER_FEATURES,
                model_class=DistributionalClusteringHAR,
                model_kwargs={"n_regimes": n_dist, "random_state": 42},
                model_name="Distributional",
                window=ROLLING_WINDOW,
                forecast_step=horizon,
                subperiod=subperiod,
                non_recursive=True,
            )
            if len(fc_dist) > 0:
                subperiod_metrics["Distributional"] = compute_metrics(
                    fc_dist["actual_rv"].values, fc_dist["predicted_rv"].values
                )
                all_forecasts.append(fc_dist)

        # 4. Coefficient-based soft clustering
        logger.info("  Fitting coefficient clustering model...")
        n_coeff = config["coeff_regimes"]
        df_coeff = _build_subperiod_df(rv, vix, kts, jmp, subperiod, COEFF_CLUSTER_FEATURES)
        if df_coeff is not None and len(df_coeff) >= ROLLING_WINDOW + 10:
            fc_coeff = run_regime_rolling_forecast(
                df_coeff,
                feature_cols=COEFF_CLUSTER_FEATURES,
                model_class=CoefficientClusteringHAR,
                model_kwargs={"n_regimes": n_coeff, "random_state": 42},
                model_name="Coefficient",
                window=ROLLING_WINDOW,
                forecast_step=horizon,
                subperiod=subperiod,
                non_recursive=True,
            )
            if len(fc_coeff) > 0:
                subperiod_metrics["Coefficient"] = compute_metrics(
                    fc_coeff["actual_rv"].values, fc_coeff["predicted_rv"].values
                )
                all_forecasts.append(fc_coeff)

        all_metrics[subperiod] = subperiod_metrics
        fc_har.to_csv(RESULTS_DIR / f"exp2_forecasts_har_{subperiod.replace('-', '_')}.csv", index=False)

        # Print subperiod summary
        logger.info("  Subperiod %s metrics:", subperiod)
        for model, m in subperiod_metrics.items():
            logger.info("    %s: MSE=%.6e, MAPE=%.4f", model, m["MSE"], m["MAPE"])

    # Save all regime forecasts
    if all_forecasts:
        pd.concat(all_forecasts, ignore_index=True).to_csv(
            RESULTS_DIR / "exp2_forecasts_regime_models.csv", index=False
        )

    # Build and save summary tables
    _save_exp2_summary(all_metrics)
    _plot_exp2_metrics(all_metrics)

    return all_metrics


def _build_subperiod_df(
    rv: pd.Series,
    vix: pd.Series,
    kts: pd.Series,
    jmp: pd.Series,
    subperiod: str,
    feature_cols: list[str],
) -> pd.DataFrame | None:
    """Build feature DataFrame for a specific subperiod and feature set."""
    from src.feature_engineering import build_feature_matrix

    # Determine which features to include
    include_vix = any(c.startswith("VIX") for c in feature_cols)
    include_kts = "KTS" in feature_cols
    include_jmp = "JMP" in feature_cols

    # Build full feature matrix
    feat_df = build_feature_matrix(rv, vix, kts, jmp, include_vix_kts_jmp=True)
    feat_df["RV"] = rv

    # Select only needed columns
    needed = [c for c in feature_cols if c in feat_df.columns] + ["RV"]
    feat_df = feat_df[needed].dropna()

    # Apply subperiod mask
    mask = subperiod_mask(feat_df.index, subperiod)
    df_sub = feat_df[mask.values]

    if len(df_sub) < 50:
        return None

    return df_sub


def _save_exp2_summary(all_metrics: dict) -> None:
    """Save Experiment 2 summary tables."""
    rows = []
    for subperiod, sp_metrics in all_metrics.items():
        for model, m in sp_metrics.items():
            rows.append({
                "Subperiod": subperiod,
                "Model": model,
                "MSE": m["MSE"],
                "MSE_scaled": m.get("MSE_scaled", m["MSE"] * 1e6),
                "MAPE": m["MAPE"],
            })
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(RESULTS_DIR / "exp2_summary_table.csv", index=False)
        logger.info("\nExperiment 2 Summary:\n%s", df.to_string())


def _plot_exp2_metrics(all_metrics: dict) -> None:
    """Plot Experiment 2 MSE comparison across subperiods and models."""
    rows = []
    for subperiod, sp_metrics in all_metrics.items():
        for model, m in sp_metrics.items():
            rows.append({"Subperiod": subperiod, "Model": model, "MSE_scaled": m.get("MSE_scaled", m["MSE"] * 1e6)})

    if not rows:
        return

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(12, 5))
    subperiods = list(all_metrics.keys())
    models = df["Model"].unique()
    x = np.arange(len(subperiods))
    width = 0.8 / max(len(models), 1)

    for i, model in enumerate(models):
        vals = [df[(df["Subperiod"] == sp) & (df["Model"] == model)]["MSE_scaled"].values
                for sp in subperiods]
        vals = [v[0] if len(v) > 0 else 0 for v in vals]
        ax.bar(x + i * width, vals, width, label=model, alpha=0.8)

    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(subperiods)
    ax.set_ylabel("MSE × 10⁶")
    ax.set_title("Experiment 2: Non-Recursive Regime Model Comparison by Subperiod")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp2_mse_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved Exp2 MSE comparison plot.")


def run_experiment_3(
    df_eng: pd.DataFrame,
    rv: pd.Series,
    vix: pd.Series,
) -> dict:
    """
    Experiment 3: Recursive forecasting comparison.

    Single-recursive vs dual-recursive across model families and subperiods.
    """
    logger.info("=" * 60)
    logger.info("EXPERIMENT 3: Recursive Forecasting Comparison")
    logger.info("=" * 60)

    all_metrics = {}
    all_forecasts = []

    model_families = ["HAR", "Markov", "Distributional", "Coefficient"]
    recursive_structures = ["single", "dual"]
    horizons = [5, 10]

    for subperiod in SUBPERIODS.keys():
        logger.info("--- Subperiod: %s ---", subperiod)
        mask = subperiod_mask(df_eng.index, subperiod)
        df_sub = df_eng[mask.values]

        if len(df_sub) < ROLLING_WINDOW + 15:
            logger.warning("Subperiod %s too short; skipping.", subperiod)
            continue

        subperiod_metrics = {}

        for horizon in horizons:
            for structure in recursive_structures:
                for family in model_families:
                    key = f"{family}_{structure}_H{horizon}"
                    logger.info("  Running %s...", key)

                    try:
                        fc = run_recursive_rolling_forecast(
                            df_sub,
                            rv_col="RV",
                            vix_col="VIX_d",  # Use daily VIX as proxy
                            model_family=family,
                            recursive_structure=structure,
                            horizon=horizon,
                            window=ROLLING_WINDOW,
                            subperiod=subperiod,
                            n_regimes=2,
                            random_state=42,
                        )

                        if len(fc) > 0:
                            # Score at target horizon
                            fc_h = fc[fc["horizon"] == horizon]
                            if len(fc_h) > 0:
                                m = compute_metrics(
                                    fc_h["actual_rv"].values,
                                    fc_h["predicted_rv"].values,
                                )
                                subperiod_metrics[key] = m
                                all_forecasts.append(fc)
                                logger.info(
                                    "    %s: MSE=%.6e, MAPE=%.4f",
                                    key, m["MSE"], m["MAPE"]
                                )
                    except Exception as e:
                        logger.warning("  %s failed: %s", key, e)

        all_metrics[subperiod] = subperiod_metrics

    # Save results
    if all_forecasts:
        pd.concat(all_forecasts, ignore_index=True).to_csv(
            RESULTS_DIR / "exp3_forecasts_recursive.csv", index=False
        )

    _save_exp3_summary(all_metrics)
    _plot_exp3_metrics(all_metrics)

    return all_metrics


def _save_exp3_summary(all_metrics: dict) -> None:
    """Save Experiment 3 summary tables."""
    rows = []
    for subperiod, sp_metrics in all_metrics.items():
        for key, m in sp_metrics.items():
            parts = key.split("_")
            rows.append({
                "Subperiod": subperiod,
                "Model": parts[0],
                "Structure": parts[1],
                "Horizon": parts[2],
                "MSE": m["MSE"],
                "MSE_scaled": m.get("MSE_scaled", m["MSE"] * 1e6),
                "MAPE": m["MAPE"],
            })
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(RESULTS_DIR / "exp3_summary_table.csv", index=False)
        logger.info("\nExperiment 3 Summary:\n%s", df.to_string())


def _plot_exp3_metrics(all_metrics: dict) -> None:
    """Plot Experiment 3 single vs dual recursive comparison."""
    rows = []
    for subperiod, sp_metrics in all_metrics.items():
        for key, m in sp_metrics.items():
            parts = key.split("_")
            rows.append({
                "Subperiod": subperiod,
                "Model": parts[0],
                "Structure": parts[1],
                "Horizon": parts[2],
                "MSE_scaled": m.get("MSE_scaled", m["MSE"] * 1e6),
            })

    if not rows:
        return

    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, len(all_metrics), figsize=(6 * len(all_metrics), 5), sharey=False)
    if len(all_metrics) == 1:
        axes = [axes]

    for ax, (subperiod, sp_metrics) in zip(axes, all_metrics.items()):
        df_sp = df[df["Subperiod"] == subperiod]
        if len(df_sp) == 0:
            continue
        pivot = df_sp.pivot_table(
            index="Model", columns=["Structure", "Horizon"], values="MSE_scaled", aggfunc="mean"
        )
        pivot.plot(kind="bar", ax=ax, alpha=0.8)
        ax.set_title(f"{subperiod}")
        ax.set_ylabel("MSE × 10⁶")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.3, axis="y")
        ax.legend(fontsize=7)

    plt.suptitle("Experiment 3: Recursive Forecasting Comparison", fontsize=12)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp3_recursive_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved Exp3 recursive comparison plot.")


def save_results_md(
    exp1_metrics: dict,
    exp2_metrics: dict,
    exp3_metrics: dict,
) -> None:
    """Save comprehensive results summary to RESULTS.md."""
    lines = [
        "# Experiment Results: HAR Realized Volatility Forecasting",
        "",
        "## Experiment 1: Full-Sample Baseline Test",
        "",
        "### Standard HAR vs Feature-Engineered HAR",
        "",
        "| Model | MSE | MSE × 10⁶ | MAPE |",
        "|-------|-----|-----------|------|",
    ]

    for model, m in exp1_metrics.items():
        lines.append(
            f"| {model} | {m['MSE']:.6e} | {m.get('MSE_scaled', m['MSE']*1e6):.4f} | {m['MAPE']:.4f} |"
        )

    lines += [
        "",
        "**Interpretation**: Feature-engineered HAR should show lower MSE/MAPE than standard HAR,",
        "validating the paper's claim that VIX, realized kurtosis, and jump variation improve forecasts.",
        "",
        "---",
        "",
        "## Experiment 2: Non-Recursive Regime-Switching Comparison",
        "",
    ]

    for subperiod, sp_metrics in exp2_metrics.items():
        lines += [
            f"### Subperiod: {subperiod}",
            "",
            "| Model | MSE | MSE × 10⁶ | MAPE |",
            "|-------|-----|-----------|------|",
        ]
        for model, m in sp_metrics.items():
            lines.append(
                f"| {model} | {m['MSE']:.6e} | {m.get('MSE_scaled', m['MSE']*1e6):.4f} | {m['MAPE']:.4f} |"
            )
        lines.append("")

    lines += [
        "**Interpretation**: Regime-aware models should generally outperform single-regime HAR.",
        "Coefficient-based clustering expected to be strongest overall non-recursive winner.",
        "",
        "---",
        "",
        "## Experiment 3: Recursive Forecasting Comparison",
        "",
    ]

    for subperiod, sp_metrics in exp3_metrics.items():
        lines += [
            f"### Subperiod: {subperiod}",
            "",
            "| Model | Structure | Horizon | MSE | MSE × 10⁶ | MAPE |",
            "|-------|-----------|---------|-----|-----------|------|",
        ]
        for key, m in sp_metrics.items():
            parts = key.split("_")
            model = parts[0] if len(parts) > 0 else key
            structure = parts[1] if len(parts) > 1 else ""
            horizon = parts[2] if len(parts) > 2 else ""
            lines.append(
                f"| {model} | {structure} | {horizon} | {m['MSE']:.6e} | "
                f"{m.get('MSE_scaled', m['MSE']*1e6):.4f} | {m['MAPE']:.4f} |"
            )
        lines.append("")

    lines += [
        "**Interpretation**: Dual-recursive should directionally improve upon single-recursive.",
        "Distributional clustering may be relatively stronger during COVID-period recursive forecasts.",
        "",
        "---",
        "",
        "## Known Ambiguities",
        "",
        "1. **KTS formula**: Reconstructed as `KTS_t = N * sum(r^4) / (sum(r^2))^2` (OCR-corrupted appendix)",
        "2. **JMP dimensional mismatch**: RV is volatility-scaled, BV is variance-scaled; JMP = RV - BV mixes units",
        "3. **Benchmark identity**: Feature-engineered one-regime HAR used as benchmark in regime tables",
        "4. **Mood-test parameters**: window=50, alpha=0.05, min_segment=20 (implementation choices)",
        "5. **Spectral clustering bandwidth**: Median heuristic used for kernel bandwidth σ",
        "6. **PCA dimensionality**: Retain components explaining 95% variance",
        "7. **Ridge fallback penalty**: α=1.0 (deterministic default)",
        "8. **VIX forecasting equation**: Symmetric HAR-style with lagged VIX and RV",
        "9. **Subperiod boundaries**: Left-closed/right-open for pre-COVID and COVID; closed for post-COVID",
        "",
    ]

    with open(RESULTS_DIR / "RESULTS.md", "w") as f:
        f.write("\n".join(lines))

    logger.info("Saved RESULTS.md")


def main():
    parser = argparse.ArgumentParser(description="Run HAR volatility forecasting experiments")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data (no API required)")
    parser.add_argument("--exp", default="all", choices=["1", "2", "3", "all"], help="Which experiment to run")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast mode: use larger rolling step (20 days) and reduced XGBoost search for quick validation",
    )
    args = parser.parse_args()

    setup_results_dir()
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    # Inject fast-mode step size into regime and recursive modules
    if args.fast:
        import src.regime_models as _rm
        import src.har_models as _hm
        import src.recursive_forecasting as _rf
        _rm.FAST_MODE = True
        _hm.FAST_MODE = True
        _rf.FAST_MODE = True
        logger.info("FAST MODE enabled: rolling step=20, reduced XGBoost search")

    # Load data
    rv, vix, kts, bv, jmp = load_data(use_synthetic=args.synthetic)

    # Build modeling datasets
    logger.info("Building modeling datasets...")
    df_std, df_eng = build_modeling_dataset(rv, vix, kts, jmp)

    # Add VIX column to df_eng for recursive forecasting
    df_eng["VIX"] = vix.reindex(df_eng.index)

    logger.info("Standard HAR dataset: %d observations", len(df_std))
    logger.info("Feature-engineered HAR dataset: %d observations", len(df_eng))
    logger.info("First date: %s, Last date: %s", df_eng.index[0].date(), df_eng.index[-1].date())

    exp1_metrics = {}
    exp2_metrics = {}
    exp3_metrics = {}

    if args.exp in ("1", "all"):
        exp1_metrics = run_experiment_1(df_std, df_eng)

    if args.exp in ("2", "all"):
        exp2_metrics = run_experiment_2(df_std, df_eng, rv, vix, kts, jmp)

    if args.exp in ("3", "all"):
        exp3_metrics = run_experiment_3(df_eng, rv, vix)

    # Save comprehensive results
    save_results_md(exp1_metrics, exp2_metrics, exp3_metrics)

    logger.info("All experiments completed. Results saved to %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
