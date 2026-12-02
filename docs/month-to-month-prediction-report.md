# PowderCast: Month-to-Month (In-Season) Snowpack Forecasting

*Follow-up to [REPORT.md](REPORT.md), December 2026. Every number here comes from `results/inseason/inseason_log.md`, which `src/models/inseason_experiment.py` writes on each run.*

## Summary

[REPORT.md](REPORT.md) found that nothing beats "expect a normal year" when the forecast is made **before** the season starts. This follow-up asks the question NRCS water-supply forecasters ask: **once the season has started, how well can we forecast the rest of it from the snow already on the ground?**

We built a new dataset of **143,898 forecast snapshots**. Each one is a SNOTEL station × a season × a forecast date: **Nov 1, Dec 1, Jan 1, Feb 1, Mar 1 and Apr 1**. From each snapshot we forecast three things: **April 1 snowpack** (the standard NRCS target), **peak snowpack**, and the **melt-out date**, which marks the end of the snow season. The time split and test seasons are exactly the same as in the first report, so the results are directly comparable.

**Main findings**

1. **Forecasts get dramatically better as the season goes on.** Skill means % better than guessing the station's normal, on the untouched 2018-19 to 2025-26 test seasons, using the best model:

   | Forecast made | April 1 snowpack | Peak snowpack | Melt-out date |
   |---|---|---|---|
   | Nov 1 (pre-season) | −2% | −2% | −5% |
   | Dec 1 | +25% | +28% | +11% |
   | Jan 1 | +23% | +32% | +13% |
   | **Feb 1** | **+54%** | **+64%** | **+31%** |
   | Mar 1 | +78% | +84% | +41% |
   | Apr 1 | (known) | +94% | +60% |

   By Feb 1, the typical miss on April 1 snowpack drops from 5.3 inches of snow-water (guessing normal) to 3.8 inches.
2. **Simple models win.** Ridge regression, a pooled linear model, was the best or tied for best on almost every target and date. The classic **NRCS-style per-station regression** came close behind. Gradient boosting and the neural network were within a few points by Mar–Apr, but worse early in the season.
3. **The climate indices hurt again, even in-season.** Adding them lowered test skill by 2–24 points for gradient boosting and the neural network at nearly every forecast date. Once you can measure the snowpack, El Niño and friends add nothing reliable.
4. **This transfers to a real resort.** Using only its SNOTEL station, we forecast **Loveland's own total season snowfall** at +29% skill on Feb 1 and +45% on Apr 1, versus guessing Loveland's average. Its days open stay hard to predict (+14–18%), because operating seasons are business decisions.
5. **Same validation lesson as before.** Validation picked the neural network with climate indices. On test, the simpler Ridge model without climate edged it out (Feb 1 peak snowpack: +57% vs. +64%). The gap is much smaller than in the pre-season experiment, because there is real signal to learn this time.

---

## 1. Why forecast during the season?

A ski area or water manager doesn't need a single forecast in October. They need one that updates through the winter. NRCS issues its official water-supply forecasts on the first of each month from January through June. They work mainly because the snow already on the ground is the best predictor of the snow that will be there later. Our pre-season inputs (climate indices and last season) contain almost none of that information.

## 2. Data

### 2.1 Forecast snapshots

`src/data_parsing/build_inseason_dataset.py` reads the same daily SNOTEL cache as the first report (541 long-running stations) and takes a snapshot of each station on the first of each month from November to April. **Every input uses only data available on the forecast date.**

| Input group | Inputs |
|---|---|
| Location & normals | latitude, longitude, elevation, day of season; the station's normal April 1 SWE, peak SWE, melt-out date; its normal SWE and precipitation *for this date* |
| Snowpack so far | SWE now, 15 and 30 days ago, maximum so far; days with snow on the ground; date the snowpack started; SWE anomaly and % of normal for this date |
| Precipitation so far | water-year precipitation to date, last 30 days; anomaly and % of normal |
| Climate indices | ONI, PDO, PNA, AO, NAO: the Aug–Oct averages, plus the **latest monthly value published by the forecast date** (previous month for PDO/PNA/AO/NAO; two months back for ONI, since its 3-month average needs the following month's data) |

"Normals" are always computed only from seasons the model is allowed to see.

### 2.2 Targets

| Target | Definition | Forecast from |
|---|---|---|
| April 1 snowpack | SWE on April 1 (the classic NRCS forecast point) | Nov 1 – Mar 1 |
| Peak snowpack | maximum SWE of the season; tracks resort snowfall (r = 0.83 at Loveland, see REPORT.md) | Nov 1 – Apr 1 |
| Melt-out date | first day after the peak with no snow on the ground, our stand-in for the end of the ski season | Nov 1 – Apr 1 |

### 2.3 Why SNOTEL and not resort data

We checked the resort data for anything usable month by month. Loveland's archive and the Epic/Ikon/OnTheSnow data only contain **season totals**, not monthly snowfall, so they can't support month-to-month training. SNOTEL has daily records at 523 usable stations over 45 seasons. We train on SNOTEL and bring the result back to a resort in [section 6](#6-back-to-the-resort-loveland).

## 3. Method

The rules are identical to the first report, so the two can be compared directly:

- **Train** 1981-82 to 2001-02. **Rolling validation** over four blocks from 2002-03 to 2017-18; each block is predicted only from earlier seasons, and every tuning choice uses these 16 seasons. **Test** 2018-19 to 2025-26, graded once after refitting on 1982–2018.
- **Skill** = 1 − (model error² / error² of guessing the station's normal). The 95% ranges come from resampling whole test seasons.

| Model | What it is |
|---|---|
| % of normal persists | "If the snowpack is 70% of normal today, April 1 will be 70% of normal" (snowpack targets only) |
| **NRCS-style station regression** | For each station and forecast date separately: target = a + b·(SWE now) + c·(precipitation to date), fitted on that station's own past seasons. This is the core of how NRCS statistical forecasts work. |
| Ridge regression | One pooled linear model for all stations, predicting the anomaly from normal. The weights on the snow and precipitation anomalies can differ by forecast date. Tuned: regularization, climate on/off, hybrid on/off. |
| Gradient boosting | Pooled tree ensemble. Tuned: tree size, leaf size, climate on/off, hybrid on/off. |
| Neural network | PyTorch on an RTX 5070. **One network predicts all three targets at once**, with a masked loss so "April 1 SWE forecast on April 1" never counts. Random search over 16 designs (depth, width, dropout, learning rate, weight decay, batch size, climate on/off, hybrid on/off) × 4 validation blocks, with early stopping; the final model is a 5-seed ensemble. |

"**Hybrid**" means feeding the NRCS-style station forecast to the ML model as an extra input, computed out-of-fold so it never leaks. Tuning rejected it for every model: the pooled models already learn the same information from the anomaly features.

## 4. Results

### 4.1 Skill rises month by month

![Skill by month](../results/inseason/charts/I1_skill_by_month.png)

**April 1 snowpack**, test skill with 95% range:

| Model | Nov 1 | Dec 1 | Jan 1 | Feb 1 | Mar 1 |
|---|---|---|---|---|---|
| % of normal persists | −362% | −27% | +4% | +55% | +79% |
| NRCS-style station regression | −18% | +18% [+1, +33] | +17% | +53% [+23, +66] | +78% [+76, +80] |
| **Ridge regression** | −2% | **+25%** [+9, +38] | **+23%** | **+54%** [+24, +68] | **+78%** [+77, +81] |
| Gradient boosting | −43% | −4% | +9% | +37% | +66% |
| Neural network (validation's pick) | −26% | +3% | +9% | +44% [+7, +60] | +71% [+61, +78] |

**Peak snowpack:**

| Model | Nov 1 | Dec 1 | Jan 1 | Feb 1 | Mar 1 | Apr 1 |
|---|---|---|---|---|---|---|
| NRCS-style station regression | −18% | +22% | +25% | +62% | +83% | +91% |
| **Ridge regression** | −2% | **+28%** | **+32%** | **+64%** [+37, +79] | **+84%** | **+94%** |
| Gradient boosting | −32% | +6% | +19% | +52% | +75% | +90% |
| Neural network | −24% | +11% | +17% | +57% [+32, +70] | +79% | +91% |

**Melt-out date** (typical miss from guessing normal: 12.3 days):

| Model | Nov 1 | Dec 1 | Jan 1 | Feb 1 | Mar 1 | Apr 1 |
|---|---|---|---|---|---|---|
| NRCS-style station regression | −13% | +3% | +5% | +23% | +35% | +42% |
| Ridge regression | −5% | +11% | +13% | **+31%** | +41% | +48% |
| Gradient boosting | −10% | +5% | +8% | +30% | +41% | **+60%** |
| Neural network | −15% | +7% | +4% | +28% | +40% | **+60%** |

How to read this:

- **Nov 1 reproduces the first report.** Before the season, nothing beats the normal.
- **December and January help modestly** (about +20–30%). Early-season snow is a weak predictor because most of the season is still to come.
- **February 1 is the turning point** (+54–64% for snowpack). By then about half the season's snow is usually on the ground.
- **Melt-out is harder.** It depends on spring temperatures and storms that haven't happened yet. Still, an Apr 1 forecast cuts the error substantially (+60%, typical miss about 8 days instead of 12).
- **"% of normal persists" is dangerous early** (−362% on Nov 1). A few inches of early snow at a spot that usually has none produces huge, wrong ratios. The regression-based models learn how much to trust early anomalies.

### 4.2 Forecasts vs. reality

![April 1 forecast vs actual](../results/inseason/charts/I2_april1_forecast_vs_actual.png)

![Forecast evolution](../results/inseason/charts/I3_forecast_evolution_examples.png)

The second chart follows real forecasts through two opposite test winters at stations next to four resorts:

- **2022-23** was a record winter in Utah and California. At Brighton/Alta and Palisades Tahoe, the forecast climbed from near-normal in November toward the true record peak by Feb–Mar.
- **2025-26** was a severe western snow drought. At Stevens Pass and Palisades Tahoe, the forecast fell steadily from November onward toward the real low peak.

In both winters the model never "knew" in November. It learned as the snow came in, which is exactly what an in-season forecast should do.

At the 96 stations next to ski resorts, the chosen model's skill was +48% (Feb 1) and +76% (Mar 1) for April 1 snowpack, and +60% / +83% / +93% (Feb / Mar / Apr 1) for peak snowpack.

### 4.3 The climate indices still don't help

![Climate indices in season](../results/inseason/charts/I4_climate_indices_in_season.png)

We retrained gradient boosting and the neural network with the same settings but without the climate indices. On the test seasons, adding the indices **lowered** skill at almost every forecast date: by 2–24 points for gradient boosting and by up to 20 points for the network early in the season. They helped in only 3 of 34 date × target × model cases (+1 to +7 points), with no consistent pattern.

Grouped permutation importance on the Feb 1 forecasts tells the same story. The models lean on location/normals and on **snowpack so far**; scrambling the climate indices barely changes the forecasts (0–7 skill points).

![What the forecast uses](../results/inseason/charts/I5_what_the_forecast_uses.png)

### 4.4 Model selection, again

Validation (16 seasons) picked the neural network with climate indices for all three targets. On test, it was slightly worse than Ridge without climate (for example, Feb 1 peak snowpack: +57% vs. +64%). This is the same pattern as the first report, but much milder: when real signal exists, the flexible model learns most of it and loses only a little to overfitting.

For the neural networks class:

- Validation loss falls for about 15–20 epochs on the last validation block, while training loss keeps falling.
- The median best epoch across the four blocks was only 4. Most of the learnable structure (anomaly now → anomaly later) is close to linear, and a linear model captures it directly.

![NN learning curve](../results/inseason/charts/I7_neural_network_learning_curve.png)

## 5. Comparison with the pre-season results

| Question | Pre-season (REPORT.md) | In-season (this report) |
|---|---|---|
| Best skill for peak snowpack on test | −8% (random forest) | +64% (Feb 1), +84% (Mar 1), +94% (Apr 1) |
| Do climate indices help? | No (they hurt) | No (they hurt) |
| Best model family | none beat normal | Ridge regression / NRCS-style regression |
| Neural network, peak snowpack: validation → test (all forecast dates pooled) | +21% → −27% | +55% → +39% (Ridge: +50% → +50%) |

The data, splits and models are the same; the only difference is *when* the forecast is made. The predictability comes almost entirely from **measuring the snowpack**, not from large-scale climate patterns.

## 6. Back to the resort: Loveland

![Loveland in-season](../results/inseason/charts/I6_loveland_in_season.png)

We forecast Loveland's own records from its SNOTEL station (Grizzly Peak, 6 km away), using a simple regression on station SWE and precipitation to date. It was trained on seasons through 2017-18 and tested on 2018-19 onward:

| Forecast made | Nov 1 | Dec 1 | Jan 1 | Feb 1 | Mar 1 | Apr 1 |
|---|---|---|---|---|---|---|
| Total season snowfall: skill vs. Loveland's average | +19% | +33% | +26% | +29% | +37% | **+45%** |
| Typical miss (in) | 90 | 79 | 79 | 81 | 80 | 77 (vs. 98 for the average) |
| Days open: skill | +15% | +18% | +14% | +14% | +17% | +14% |

There are only 8 test seasons, so treat these as illustrative. The main points:

- Season snowfall at a real resort becomes forecastable from the station data, and improves through the winter.
- Days open barely improves, because Loveland's opening and closing dates are set by the business calendar, not the snowpack.
- Even the Nov 1 forecast beats the average here (+19%), most likely because early-season precipitation at this high-elevation site counts toward the season total. That's partly a head start on the answer rather than a forecast.

## 7. Limitations

- **Eight test seasons.** The 95% ranges are wide for Dec–Jan forecasts, and Jan 1 ranges include zero.
- **SNOTEL is not the resort.** Peak snowpack tracks resort snowfall well (r = 0.83), but melt-out is only a natural-snow stand-in for the end of the season.
- **No weather forecasts are used.** Adding NOAA's 2–4 week precipitation and temperature outlooks, or forecast-discussion text (see `nlp_comparison.md`), is the obvious next test.
- **Station regression needs history.** New or short-record stations fall back to the pooled models.

## 8. Reproducing

| Step | Command | Time |
|---|---|---|
| Build snapshots (needs the SNOTEL cache from `build_snotel_dataset.py`) | `python src/data_parsing/build_inseason_dataset.py` | ~2.5 min |
| Run the experiment (tuning, test, charts, saves models) | `python src/models/inseason_experiment.py` | ~11 min on an RTX 5070 |
| Quick smoke test | `python src/models/inseason_experiment.py --quick` | ~4 min |

**Outputs:**
- `results/inseason/inseason_log.md` (full log)
- `test_results.csv` (every model × target × date, with 95% ranges)
- `tuning_trials.csv`, `climate_ablation.csv`, `feb1_importance.csv`, `loveland_in_season.csv`
- `charts/`

**Models** (`models/inseason/`):
- `test_version/` was trained on 1982–2018 and is the version graded above. `forecast_version/` was trained on all seasons, for real forecasts this winter.
- Each folder contains the NRCS-style station regressions, Ridge and gradient boosting per target, and the neural-network ensemble (`nn_ensemble.pt`).
- To load them, `import inseason_core` and use `joblib.load` or `torch.load`.
