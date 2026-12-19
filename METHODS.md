# Reconstructing a titration curve

[Geoderma article](https://doi.org/10.1016/j.geoderma.2025.117645) · [Training and evaluation](study.py) · [Interpretation](interpret.py)

The study followed 418 soils through repeated additions of calcium hydroxide. Each row is a cumulative dose with a measured pH. Subtract initial water pH to obtain the target gain. Add initial pH back after prediction. Keep all rows for one soil together throughout validation.

## Inputs

Use one average MIR absorbance spectrum per soil, indexed by soil ID, with numeric wavenumbers as columns. The study averaged four scans and interpolated to 650–3,950 cm⁻¹ in 1.5 cm⁻¹ steps. Each reading needs `soil_id`, `initial_ph`, `volume_ml` and `ph`. Use cumulative volumes of 0.022 M Ca(OH)₂ for a 30 g sample.

Equation 1 uses 0.1936 Mg CaCO₃ ha⁻¹ per mL. The following sentence prints 0.1963. The study script uses the equation. With a 20 cm layer and bulk density 1.32 g cm⁻³, the soil mass is 2,640,000 kg/ha. Using the rounded molar mass 100 g/mol gives 0.022 × 0.001 × 100 × 2,640,000 / 30 / 1,000 = 0.1936. The shorter [demonstration](titration.py) keeps volume in mL.

| Signature | Input beyond cumulative dose | Algorithms |
| --- | --- | --- |
| Chemical | `initial_ph`, `organic_matter` (%), `calcium_m3` and `aluminum_m3` (Mehlich-3, mg/kg) | RF, XGBoost |
| Spectral | MIR with standard normal variate correction (SNV) | PLSR, Cubist |
| Hybrid | Initial pH and the first Savitzky–Golay derivative of MIR followed by SNV | PLSR, Cubist |

The code uses the reported leading Cubist transformations as fixed choices on both spectral branches. The [preprocessing comparison](https://github.com/JouichatH/soil-spectral-preprocessing) covers the nine treatments. Fit chemical means and scales on each training partition. Never include a soil ID among predictors.

## Learners and model selection

- Random forest averages trees fitted to bootstrap samples with random feature subsets. Tune tree count, depth, feature fraction and minimum split and leaf sizes.
- XGBoost adds trees to correct residual error. Tune tree count, depth, child weight, learning rate, row and column sampling, split penalty, L1 and L2 penalties and maximum leaves.
- Partial least squares regression (PLSR) learns linear combinations of spectral predictors associated with pH gain. Select 2–50 components, capped by training dimensions.
- Cubist fits rule sets with local linear regressions. Select the number of committees and the nearest-neighbor correction.

The code reserves 20% of whole soils for Evaluation A. A Bayesian search compares mean RMSE on five grouped folds of the remaining soils. The paper allowed up to 100 iterations or convergence. The public implementation uses Optuna TPE with explicit, illustrative search bounds and a fixed trial budget. The original optimizer history and exact partitions are unavailable here.

Refit each selected model on development soils for Evaluation A. For Evaluation B, retain the selected settings and make ten grouped out-of-fold predictions across all soils. This gives every soil a predicted curve, but the development soils participated in selection. Report the independent holdout separately. Both outputs are gains. Metrics pool rows and include RMSE, R², measured interquartile range divided by RMSE, slope, intercept and mean prediction minus observation.

```python
from study import study
from interpret import curve_summary

settings, scores, results = study(scans, readings, "hybrid", "Cubist", trials=100)
summary = curve_summary(results)
```

`python study.py` uses 40 public spectra, simulated chemistry and pH, every hundredth resampled band and a one-trial check. The function defaults to all bands. For the study's full evaluation, use your own measurements. The study dataset and trained estimators remain confidential.

## Curve diagnostics and interpretation

Fit A(1 − exp(−kD)) to observed and predicted gains separately for each soil. A is the limiting gain and k controls approach to that limit. The fits summarize the curves. The machine learning models learn from readings directly. Curve RMSE uses the original readings. Divide by the maximum observed gain and multiply by 100 for normalized RMSE. Keep undefined ratios and failed parameter fits missing.

Install `python -m pip install -r requirements-analysis.txt` for the following analyses.

- Supply `clay` (%) per soil to `error_trends(summary)`. A generalized additive model fits smooth dose and clay terms and their interaction. The public example uses each soil's highest cumulative dose. It contrasts fitted error at the 95th and 5th percentiles with the other covariate fixed at its median. Inspect `model.statistics_` for explained deviance and effective degrees of freedom.
- To explain a **fixed** configuration, use the Evaluation B callback below. TreeSHAP explains chemical model predictions across folds. Partition SHAP uses up to 50 test rows from one fold, sampled across the dose distribution. Ward clustering groups centered, unit-length training band profiles, then attaches the non-spectral variables separately. A training background defines the baseline prediction. Rank global contributions by mean absolute attribution and retain signed contributions for individual predictions. These are model associations.

```python
from interpret import explain_fold

explanations = []
def collect(fold, model, train, test):
    result = explain_fold(fold, model, train, test)
    if result is not None:
        explanations.append(result)

settings, scores, results = study(scans, readings, "hybrid", "Cubist", explain=collect)
```

The callback is invoked only after parameter selection. SHAP calculations for thousands of channels can take substantial time. The sampling rule, software versions and fitted examples here need not recover the original SHAP values.
