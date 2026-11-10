# Results (first pass)

Code: [`src/models/train.py`](../src/models/train.py). Run with `.venv/Scripts/python src/models/train.py`.
It writes `results/metrics.csv`, `results/loveland_ridge_coefficients.csv` and prediction-vs-actual plots.

All numbers are **out-of-fold** predictions from cross-validation. Every row is predicted by a model that never saw it during training.

## Key data limitation

The climate indices (ONI, PDO, PNA, AO, NAO) are **global**, so every resort has the same values in a given season.

| Subset | Rows | Distinct climate vectors |
|---|---|---|
| Multi-resort (2021-22 to 2023-24, 87 resorts) | 260 | 3 |
| Loveland (1979-80 to 2025-26) | 47 | 47 |

As a result, the multi-resort data has almost no information about climate. Loveland is the only subset where we can really test whether the climate indices predict the season.

## Experiment A: multi-resort

Models: mean predictor (the floor to beat), Linear Regression, Ridge, sklearn MLP (32-16), PyTorch MLP (32-16, dropout, weight decay).
Each model is trained with geo features only, and with geo + climate features.

**Leave-one-season-out (can we forecast an unseen year?)**

| Model | Snowfall R2 (geo / geo+climate) | Season length R2 (geo / geo+climate) |
|---|---|---|
| Mean | -0.05 / -0.05 | -0.01 / -0.01 |
| Linear | 0.37 / 0.37 | 0.46 / 0.45 |
| Ridge | 0.38 / 0.38 | 0.46 / 0.45 |
| MLP (sklearn) | 0.49 / -0.33 | 0.69 / -0.02 |
| MLP (PyTorch) | **0.52** / 0.47 | **0.77** / -0.33 |

- The neural networks clearly beat the linear models when using **geo features**. Snowfall and season length depend non-linearly on location and elevation.
- **Adding climate features hurts.** With only 3 training seasons, the network memorizes 2 climate vectors and then extrapolates badly to the third.

**Grouped 5-fold by resort (can we predict an unseen resort?)**

- Best result: PyTorch MLP, geo+climate, snowfall R2 **0.68** (MAE 64 in). The sklearn MLP gets season length R2 0.55.
- In this split, climate improves things only because every season is also in the training data. Climate acts as a "which year is it" label, which is not a real forecast.
- The PyTorch MLP had one unstable fold on season length with geo+climate (R2 -3.17). This needs early stopping and tuning.

## Experiment B: Loveland, climate only (the core hypothesis)

Leave-one-season-out over 47 seasons:

| Model | Snowfall R2 | Snowfall MAE | Length R2 | Length MAE |
|---|---|---|---|---|
| Mean | -0.04 | 72 in | -0.04 | 9.3 d |
| Ridge | -0.10 | 73 in | -0.08 | 9.6 d |
| MLP (PyTorch) | -0.46 | 85 in | -0.52 | 10.7 d |

**No model beats predicting the average season.** Correlations with snowfall are weak: PDO r = +0.31, AO r = -0.21, and ONI r ≈ 0.
With n = 47, a weak signal like this doesn't survive cross-validation. This is a legitimate (negative) finding: Mar-Oct averages of these indices are poor single-resort predictors.

## Next steps

1. **Get more seasons per resort.** NRCS SNOTEL (in datasets.md) goes back to the 1980s at many sites. This is the single biggest improvement available.
2. **Better climate features.** Use monthly values instead of Mar-Oct averages (especially Aug-Oct ONI and the trend), plus interactions with latitude/longitude. ENSO affects the Pacific Northwest and the Southwest in opposite directions, and a global average can't capture that.
3. **Predict anomalies** (a resort's snowfall minus its own historical average) instead of raw totals. This separates "which resort" from "which year".
4. **Neural network work:** early stopping, hyperparameter search, a multi-output network that predicts both targets jointly, and possibly a sequence model (LSTM/1D-CNN) over the monthly index series.
5. **Data cleaning:** a few small Midwest resorts report 0 in of snowfall. These are probably missing values rather than true zeros.
