# Seismic-Analysis

This repository now includes an end-to-end workflow for developing ground motion prediction equations (GMPEs) for spectral acceleration using:

1. ANN with mixed-effects residual decomposition
2. Bayesian Neural Network (BNN)

## Script

- `gmpe_nn_analysis.py`

## Expected Dataset-04 CSV columns

- Input predictors: `Mw`, `Rjb`, `Vs30`
- Grouping/event term: `event_id`
- Output targets (for each period): `SA_T<period>`
  - Default periods are `0.2` and `1.0`, so expected columns are `SA_T0.2` and `SA_T1.0`

## Run

```bash
python gmpe_nn_analysis.py --data /path/to/Dataset-04.csv --outdir outputs --periods 0.2 1.0
```

## Outputs generated

The script produces all requested figures/tables for both ANN and BNN:

1. M-R distribution and histograms of inputs/outputs
2. ANN and BNN hyperparameter tuning plots + CSVs
3. Target vs predicted regression plots with correlation coefficient
4. Inter-event and intra-event residual distributions
5. SA sensitivity plots with respect to Mw, Rjb, Vs30
6. Predicted SA at two periods with respect to Rjb
7. Sigma tables of inter, intra, and total standard deviations

## Interpretation guide

When you run the script on Dataset-04, interpret outputs as follows:

- **M-R and histograms:** check that magnitude-distance coverage is balanced and outputs are not dominated by a narrow SA band.
- **Hyperparameter tuning:** lower validation loss indicates better generalization; overly large networks may overfit.
- **Regression plots:** tighter clustering around 1:1 line with high `r` indicates strong predictive skill.
- **Residuals:**
  - Inter-event residuals represent event-to-event bias.
  - Intra-event residuals represent record-level scatter around event means.
- **Sensitivity curves:** physically consistent trends are expected (typically SA increases with Mw, decreases with Rjb, and varies with Vs30 depending on period/site response).
- **Rjb two-period curves:** short period SA usually attenuates faster with distance than longer periods.
- **Sigma tables:**
  - `sigma_inter` quantifies between-event aleatory variability.
  - `sigma_intra` quantifies within-event variability.
  - `sigma_total = sqrt(sigma_inter^2 + sigma_intra^2)` summarizes total aleatory scatter.

If you want, I can also add a notebook that produces publication-ready multi-panel figures and a text report automatically.
