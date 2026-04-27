# HAR Realized Volatility Forecasting: Full-Sample Baseline & Regime-Switching Experiments

This repository implements three experiments from a paper on regime-aware realized volatility forecasting for the S&P 500.

## Experiments

### Exp 1 – Full-Sample Baseline: Standard HAR vs Feature-Engineered HAR
Compares a standard HAR model (RV lags only) against a feature-engineered HAR model (RV lags + VIX + realized kurtosis + jump variation) over the full sample using rolling 441-day windows and non-recursive forecasting.

### Exp 2 – Non-Recursive Regime-Switching Comparison by Subperiod
Compares four model families across three market subperiods (pre-COVID, COVID, post-COVID):
- Single-regime HAR benchmark
- Markov soft-regime HAR (HMM posterior probabilities)
- Distributional clustering regime model (Mood-test + Wasserstein + spectral clustering)
- Coefficient-based soft clustering regime model (local regressions + PCA + BGMM)

### Exp 3 – Recursive Forecasting: Single-Recursive vs Dual-Recursive
Tests single-recursive (RV only) vs dual-recursive (RV + VIX jointly) forecasting across all model families and subperiods.

## Repository Structure

```
src/
  data_ingestion.py       # SPX 5-min + VIX daily data via Massive API
  feature_engineering.py  # RV, KTS, BV, JMP, lag construction
  har_models.py           # Standard HAR and feature-engineered HAR
  regime_models.py        # HMM, distributional clustering, coefficient clustering
  recursive_forecasting.py # Single and dual recursive forecasting
  utils.py                # Shared utilities (rolling windows, scoring, etc.)
tests/
  test_feature_engineering.py
  test_har_models.py
  test_regime_models.py
  test_recursive_forecasting.py
results/
  RESULTS.md              # Summary metrics and findings
  *.png                   # Plots
  *.csv                   # Forecast files
```

## Setup

```bash
pip install -r requirements.txt
```

## Running Experiments

```bash
python src/run_experiments.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Data

- SPX 5-minute intraday closing prices: 2014-05-01 to 2025-05-27
- Daily VIX closing values: same date range
- Retrieved via Massive API (requires `MASSIVE_TOKEN` environment variable)

## Known Ambiguities (documented per paper)

1. **KTS formula**: Reconstructed from OCR-corrupted appendix as `KTS_t = N * sum(r^4) / (sum(r^2))^2`
2. **JMP dimensional mismatch**: RV is volatility-scaled but BV appears variance-like; difference is computed as-is
3. **Benchmark identity**: Whether "HAR" in regime tables means original or feature-engineered HAR is ambiguous; both are run
4. **Mood-test parameters**: Window width, significance threshold, and minimum segment length are implementation choices
5. **Spectral clustering bandwidth**: Kernel bandwidth σ is not specified; chosen via median heuristic
6. **PCA dimensionality**: Retained to explain 95% variance or min(n_segments-1, n_coefficients)
7. **Ridge fallback penalty**: α=1.0 used when OLS is rank-deficient
8. **VIX forecasting equation**: Symmetric HAR-style specification using lagged VIX and RV
