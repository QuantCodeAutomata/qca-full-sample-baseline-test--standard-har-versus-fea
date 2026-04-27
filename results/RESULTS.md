# Experiment Results: HAR Realized Volatility Forecasting

## Experiment 1: Full-Sample Baseline Test

### Standard HAR vs Feature-Engineered HAR

| Model | MSE | MSE × 10⁶ | MAPE |
|-------|-----|-----------|------|
| HAR_standard | 4.674926e-07 | 0.4675 | 0.0630 |
| HAR_engineered | 4.698369e-07 | 0.4698 | 0.0634 |

**Interpretation**: Feature-engineered HAR should show lower MSE/MAPE than standard HAR,
validating the paper's claim that VIX, realized kurtosis, and jump variation improve forecasts.

---

## Experiment 2: Non-Recursive Regime-Switching Comparison

### Subperiod: pre-COVID

| Model | MSE | MSE × 10⁶ | MAPE |
|-------|-----|-----------|------|
| HAR_benchmark | 4.568355e-07 | 0.4568 | 0.0607 |
| Markov | 5.526639e-07 | 0.5527 | 0.0643 |
| Distributional | 4.420902e-07 | 0.4421 | 0.0608 |
| Coefficient | 4.689668e-07 | 0.4690 | 0.0608 |

### Subperiod: COVID

| Model | MSE | MSE × 10⁶ | MAPE |
|-------|-----|-----------|------|
| HAR_benchmark | 5.666435e-07 | 0.5666 | 0.0686 |
| Markov | 6.652481e-07 | 0.6652 | 0.0716 |
| Distributional | 5.909538e-07 | 0.5910 | 0.0706 |
| Coefficient | 5.949220e-07 | 0.5949 | 0.0697 |

### Subperiod: post-COVID

| Model | MSE | MSE × 10⁶ | MAPE |
|-------|-----|-----------|------|
| HAR_benchmark | 5.687495e-07 | 0.5687 | 0.0682 |
| Markov | 5.660237e-07 | 0.5660 | 0.0674 |
| Distributional | 5.881751e-07 | 0.5882 | 0.0691 |
| Coefficient | 5.752439e-07 | 0.5752 | 0.0683 |

**Interpretation**: Regime-aware models should generally outperform single-regime HAR.
Coefficient-based clustering expected to be strongest overall non-recursive winner.

---

## Experiment 3: Recursive Forecasting Comparison

### Subperiod: pre-COVID

| Model | Structure | Horizon | MSE | MSE × 10⁶ | MAPE |
|-------|-----------|---------|-----|-----------|------|
| HAR | single | H5 | 4.243219e-07 | 0.4243 | 0.0652 |
| Markov | single | H5 | 4.198945e-07 | 0.4199 | 0.0642 |
| Distributional | single | H5 | 5.767119e-07 | 0.5767 | 0.0732 |
| Coefficient | single | H5 | 4.583989e-07 | 0.4584 | 0.0682 |
| HAR | dual | H5 | 4.252166e-07 | 0.4252 | 0.0645 |
| Markov | dual | H5 | 4.325707e-07 | 0.4326 | 0.0642 |
| Distributional | dual | H5 | 5.466897e-07 | 0.5467 | 0.0650 |
| Coefficient | dual | H5 | 8.906135e-07 | 0.8906 | 0.0817 |
| HAR | single | H10 | 5.197485e-07 | 0.5197 | 0.0680 |
| Markov | single | H10 | 5.146468e-07 | 0.5146 | 0.0681 |
| Distributional | single | H10 | 7.037871e-07 | 0.7038 | 0.0736 |
| Coefficient | single | H10 | 1.462584e-06 | 1.4626 | 0.0881 |
| HAR | dual | H10 | 5.201648e-07 | 0.5202 | 0.0680 |
| Markov | dual | H10 | 5.115150e-07 | 0.5115 | 0.0683 |
| Distributional | dual | H10 | 1.167920e-06 | 1.1679 | 0.0900 |
| Coefficient | dual | H10 | 2.160059e-06 | 2.1601 | 0.1162 |

### Subperiod: COVID

| Model | Structure | Horizon | MSE | MSE × 10⁶ | MAPE |
|-------|-----------|---------|-----|-----------|------|
| HAR | single | H5 | 7.566909e-07 | 0.7567 | 0.0897 |
| Markov | single | H5 | 6.998971e-07 | 0.6999 | 0.0850 |
| Distributional | single | H5 | 7.708463e-07 | 0.7708 | 0.0962 |
| Coefficient | single | H5 | 8.153742e-07 | 0.8154 | 0.0910 |
| HAR | dual | H5 | 7.484559e-07 | 0.7485 | 0.0892 |
| Markov | dual | H5 | 7.011185e-07 | 0.7011 | 0.0849 |
| Distributional | dual | H5 | 8.662486e-07 | 0.8662 | 0.0975 |
| Coefficient | dual | H5 | 8.378213e-07 | 0.8378 | 0.0946 |
| HAR | single | H10 | 3.280852e-07 | 0.3281 | 0.0545 |
| Markov | single | H10 | 3.196531e-07 | 0.3197 | 0.0549 |
| Distributional | single | H10 | 3.094573e-07 | 0.3095 | 0.0531 |
| Coefficient | single | H10 | 3.125043e-07 | 0.3125 | 0.0541 |
| HAR | dual | H10 | 3.058152e-07 | 0.3058 | 0.0539 |
| Markov | dual | H10 | 3.080275e-07 | 0.3080 | 0.0540 |
| Distributional | dual | H10 | 5.188650e-07 | 0.5189 | 0.0711 |
| Coefficient | dual | H10 | 5.433826e-07 | 0.5434 | 0.0760 |

### Subperiod: post-COVID

| Model | Structure | Horizon | MSE | MSE × 10⁶ | MAPE |
|-------|-----------|---------|-----|-----------|------|
| HAR | single | H5 | 5.040337e-07 | 0.5040 | 0.0675 |
| Markov | single | H5 | 5.137288e-07 | 0.5137 | 0.0699 |
| Distributional | single | H5 | 5.522629e-07 | 0.5523 | 0.0716 |
| Coefficient | single | H5 | 4.738125e-07 | 0.4738 | 0.0652 |
| HAR | dual | H5 | 5.169823e-07 | 0.5170 | 0.0687 |
| Markov | dual | H5 | 5.149002e-07 | 0.5149 | 0.0702 |
| Distributional | dual | H5 | 3.113618e-06 | 3.1136 | 0.1230 |
| Coefficient | dual | H5 | 2.784686e-05 | 27.8469 | 0.1920 |
| HAR | single | H10 | 3.308927e-07 | 0.3309 | 0.0546 |
| Markov | single | H10 | 3.284836e-07 | 0.3285 | 0.0544 |
| Distributional | single | H10 | 3.588959e-07 | 0.3589 | 0.0553 |
| Coefficient | single | H10 | 3.313144e-07 | 0.3313 | 0.0544 |
| HAR | dual | H10 | 3.449109e-07 | 0.3449 | 0.0562 |
| Markov | dual | H10 | 3.347672e-07 | 0.3348 | 0.0551 |
| Distributional | dual | H10 | 4.644654e-07 | 0.4645 | 0.0637 |
| Coefficient | dual | H10 | 3.578246e-07 | 0.3578 | 0.0568 |

**Interpretation**: Dual-recursive should directionally improve upon single-recursive.
Distributional clustering may be relatively stronger during COVID-period recursive forecasts.

---

## Known Ambiguities

1. **KTS formula**: Reconstructed as `KTS_t = N * sum(r^4) / (sum(r^2))^2` (OCR-corrupted appendix)
2. **JMP dimensional mismatch**: RV is volatility-scaled, BV is variance-scaled; JMP = RV - BV mixes units
3. **Benchmark identity**: Feature-engineered one-regime HAR used as benchmark in regime tables
4. **Mood-test parameters**: window=50, alpha=0.05, min_segment=20 (implementation choices)
5. **Spectral clustering bandwidth**: Median heuristic used for kernel bandwidth σ
6. **PCA dimensionality**: Retain components explaining 95% variance
7. **Ridge fallback penalty**: α=1.0 (deterministic default)
8. **VIX forecasting equation**: Symmetric HAR-style with lagged VIX and RV
9. **Subperiod boundaries**: Left-closed/right-open for pre-COVID and COVID; closed for post-COVID
