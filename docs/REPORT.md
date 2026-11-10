# PowderCast: Can Pre-Season Climate Signals Forecast a Ski Season?

*Project report, November 2026. Data, code, and every number in this report are in this repository; see [Reproducing the results](#reproducing-the-results).*

## Summary

We asked whether five large-scale climate indices (ONI/El Niño, PDO, PNA, AO, NAO), together with last season's conditions at a location, can predict the coming winter's **peak snowpack** and **number of days with snow on the ground** before the season starts.

We built a dataset of **22,638 station-seasons** from **517 NRCS SNOTEL stations** across the western U.S. and Alaska (1982–2026). We then trained linear regression, ridge regression, random forests, gradient boosting, and a PyTorch neural network on it. Every model was tuned on validation seasons and graded once on eight later test seasons (2018-19 to 2025-26) that were never used for any decision.

**Main findings**

1. **Snowpack depends mostly on location, and the models learn that well.** On unseen seasons they explain 55–72% of the variation in peak snowpack and snow days (typical miss: about 5 inches of snow-water, or 17 days). Almost all of that comes from knowing what is normal for each spot.
2. **None of the models reliably beat "expect a normal year."** That is the real forecasting question: will this winter be above or below a spot's usual? For peak snowpack, every model did worse than simply guessing each station's average on the test seasons (−8% to −27%). For snow days, the best models tied it (+1% to +3%, within noise).
3. **The climate signals are real, but they depend on location.** In the Pacific Northwest and the Northern Rockies, El Niño winters average 86–89% of normal snowpack and La Niña winters 109–122%. In the Southwest the pattern reverses (El Niño 132%, La Niña 82%). In Utah & Colorado there is almost no El Niño signal. Averaged over the whole West, these effects largely cancel.
4. **Those signals didn't transfer into forecasts for 2019–2026.** Even a one-input El Niño model trained region by region failed to beat "normal" on the test seasons. The period included the extreme 2025-26 western snow drought, a triple-dip La Niña that did not produce the expected northern snowpack, and record-negative PDO values outside anything in the training data.
5. **A methodological lesson for the neural networks class.** When we tuned on only 7 validation seasons, the most flexible models (gradient boosting, neural network) looked 16–25% better than normal during tuning and then lost on the test seasons. The cause was memorizing year-specific climate patterns: there are only ~37 distinct climate "data points" (one per season), not 20,000. Switching to rolling validation over 16 seasons made the tuning scores more realistic, but did not create real skill.
6. **SNOTEL snowpack is a good stand-in for resort snowfall** (r = 0.83 against Loveland's own 45-season record), but a poor one for resort season length (r = 0.18). Opening and closing dates are business decisions as much as snow.

**In one sentence:** the five indices contain real, regional information about snow years, but with ~45 years of history that information is too weak and too unstable to beat a "normal year" forecast made before the season starts.

---

## 1. The question and the original plan

The original plan ([method.md](method.md)) was to predict each resort's **total snowfall** and **season length** from its location and elevation plus the five indices averaged over March–October before the season:

| Index | What it measures | Why it might matter |
|---|---|---|
| ONI (El Niño/La Niña) | Tropical Pacific sea-surface temperature anomaly | Shifts the winter jet stream north or south |
| PDO | North Pacific ocean temperature pattern (decadal) | Strengthens or weakens El Niño's effect |
| PNA | Jet stream ridge/trough pattern over North America | Storm track into the West |
| AO | Strength of the polar vortex | Cold-air outbreaks |
| NAO | Atlantic pressure seesaw | Mostly eastern U.S./Europe; a "control" for the West |

## 2. First attempt: the resort dataset

Tanner assembled `all_resort_data_combined_with_climate.csv`: 304 resort-seasons from 88 resorts (Epic/Ikon + OnTheSnow, 2021-22 to 2023-24) plus 47 seasons of Loveland history.

**Problem:** the climate indices are global, so every resort has identical values in a given season. The multi-resort data therefore contains only **3 distinct climate vectors** (one per season), which is far too few to learn anything about climate. Loveland has 47, but 47 rows is a very small sample.

**First-pass results** (`src/models/train.py`, `results/metrics.csv`):

- Across resorts, location and elevation alone predicted snowfall reasonably well (neural network R² ≈ 0.5), and **adding climate made it worse**.
- On Loveland alone (leave-one-season-out), **no model beat predicting Loveland's average season**. Climate correlations were weak (PDO r = +0.31, ONI r ≈ 0).

We needed many more seasons per location, which led to SNOTEL.

## 3. The SNOTEL dataset

[NRCS SNOTEL](https://www.nrcs.usda.gov/wps/portal/wcc/home/) stations record daily snow-water equivalent (SWE) and precipitation, many since the early 1980s. `src/data_parsing/build_snotel_dataset.py` downloads every long-running station (active since at least 1986-87, 541 stations), summarizes each water year (Oct 1 – Sep 30), and joins the climate indices.

**Targets (what we predict)**

| Target | Definition | Stand-in for |
|---|---|---|
| `peak_swe_in` | Highest snow-water equivalent of the season (inches of water) | How big the snow year was ("total snowfall") |
| `snow_days` | Days with at least 0.1" SWE on the ground | Season length |

**Inputs (all known by about Nov 1, before the season)**

| Group | Inputs |
|---|---|
| Location & normal | latitude, longitude, elevation, the station's average peak SWE and snow days (computed **only from seasons the model is allowed to see**) |
| Last season / recent history | last season's peak SWE, snow days, melt-out date, date of peak, winter precipitation, summer precipitation; 5- and 10-season averages |
| Climate indices | ONI, PDO, PNA, AO, NAO averaged Mar–Oct and Aug–Oct, plus the ONI trend (Aug–Oct minus Mar–May) |

**Is SNOTEL a fair stand-in for a resort?** We checked against Loveland's own records using the Grizzly Peak station 6 km away (45 seasons):

![SNOTEL vs Loveland](../results/forecast/charts/10_snotel_vs_resort_records.png)

Station snowpack tracks Loveland's total snowfall closely (r = 0.83). Station snow days barely relate to Loveland's operating season (r = 0.18), so the "season length" stand-in measures **natural snow cover**, not how long a resort stays open.

## 4. Method

### 4.1 Splitting by time

A random split would let the model train on, for example, 2015 at one station and be tested on 2015 at the next station, which sees the answer. We split strictly **by season**:

![Data split](../results/forecast/charts/00_how_the_data_is_split.png)

- **Train:** 1981-82 to 2001-02.
- **Validation:** four blocks (2002-03 to 2017-18). Each block is predicted by a model trained only on the seasons **before** it ("rolling-origin" validation). All tuning decisions, including which model is "best", use the pooled score over these 16 seasons.
- **Test:** 2018-19 to 2025-26. Used once, after refitting the chosen settings on 1982–2018.

### 4.2 The score: skill versus "expect a normal year"

Raw R² is misleading here: it looks good just because snowy places are snowy. We report **skill**:

> skill = 1 − (model's squared error) / (squared error of guessing each station's normal)

0% means no better than guessing the normal; 100% means perfect; negative means worse than the normal guess. Uncertainty ranges come from a **season bootstrap**: we resample whole test seasons, because all stations in one season share the same climate.

### 4.3 Models and fine-tuning

| Model | What was tuned (all on validation) | Settings tried |
|---|---|---|
| Linear regression | climate × location interaction terms on/off; which climate inputs | 6 |
| Ridge regression | regularization strength (alpha 0.1 to 100,000); interactions; climate inputs | 42 |
| Random forest | depth, leaf size, features per split; raw vs. anomaly target; climate inputs | 48 |
| Gradient boosting | learning rate, tree size, leaf size, number of trees; target form; climate inputs | 96 |
| **Neural network** (PyTorch, GPU) | random search over layers (1–3), width (32–256), dropout, learning rate, weight decay, batch size, activation, target form, climate inputs; early stopping on validation loss | 60 networks × 4 folds |

Every setting was trained once per validation block, for 2 targets, so the search covered about **1,800 model fits**. The final neural network is an ensemble of 5 networks with different random seeds, and **one network predicts both targets at once** (multi-output). The chosen network has 3 hidden layers of 64 ReLU units with dropout 0.2.

"Which climate inputs" was itself tuned: all 11, the five Aug–Oct values, or only ENSO + PDO. Fewer climate inputs leave less room to memorize individual seasons.

### 4.4 Safeguards we added (and why)

Each of these came from a problem found during development. Each is a useful lesson in its own right.

1. **Clip inputs to the training range.** PDO in 2022–2025 was more negative than any training season. Linear models and networks extrapolated wildly (−195% skill) until inputs were clipped.
2. **No climate × climate interaction terms.** These are constant within a season, so they act as "which year is it" labels and let a linear model memorize training years (it scored −188% on test). Only climate × location interactions are allowed; they are physically motivated (El Niño helps the south and hurts the north).
3. **Physical limits on predictions.** Snowpack can't be negative, and snow days fall between 0 and 366.
4. **Choose the "best" model on validation only.** An early version picked the winner by test score. That is a form of test-set leakage, and we removed it.
5. **Rolling validation instead of one 7-season block** (next section).

## 5. Results

### 5.1 Run 1 vs. Run 2: why validation design matters

**Run 1** tuned on a single validation block (2011-12 to 2017-18, 7 seasons). The flexible models looked excellent during tuning (+16% to +25%) and then scored −9% to −72% on test. Seven seasons are too few: with one climate vector per season, models that memorize those seasons' climate look like forecasters. Run 1 is archived in `results/forecast_run1_single_validation/` with an explanation.

**Run 2** (final) uses rolling validation over 16 seasons. Tuning scores became more modest, but the gap to the test seasons remained, especially for peak snowpack:

![Tuning vs final exam](../results/forecast/charts/11_tuning_vs_final_exam.png)

### 5.2 Final test results (2018-19 to 2025-26)

![Which model is best](../results/forecast/charts/01_which_model_is_best.png)

| Model | Peak snowpack: skill [95% range] | Snow days: skill [95% range] |
|---|---|---|
| Guess the spot's normal | 0% (reference) | 0% (reference) |
| Same as last year | −77% | −51% |
| Average of last 5 seasons | −12% [−32, +6] | −9% [−40, +7] |
| Linear regression | −24% [−42, −14] | −6% [−15, −1] |
| Ridge regression | −18% [−30, −10] | +0% [−1, +4] |
| Random forest | −8% [−38, +19] | **+3%** [−28, +17] |
| Gradient boosting | −10% [−39, +18] | +1% [−59, +28] |
| Neural network | −27% [−61, −4] | +1% [−28, +15] |

The neural network had the best validation score, so it was the pre-registered choice for the forecast. On test it was the weakest model for peak snowpack.

In absolute terms the models are accurate, because most of the variation is between places, not between years:

![Predicted vs actual](../results/forecast/charts/04_predicted_vs_actual.png)

![Resort timelines](../results/forecast/charts/05_resort_timelines.png)

### 5.3 What information helps?

We retrained the tuned models with different input groups:

![What information helps](../results/forecast/charts/02_what_information_helps.png)

- **Last season's conditions add essentially nothing** (−3% to +1%). Snow years don't persist from one winter to the next; "same as last year" is a terrible forecast (−77%).
- **Adding the climate indices hurt peak-snowpack forecasts** for every model (−16% to −34%) and was neutral for snow days.
- A paired season-bootstrap test of "does adding climate help the chosen model?" found no significant benefit for either target.

Grouped permutation importance confirms this: the model leans almost entirely on each spot's normal. Scrambling the climate indices (giving each test season another season's climate) barely changes its forecasts.

![What the model uses](../results/forecast/charts/06_what_the_model_uses.png)

### 5.4 Fine-tuning details

![Fine-tuning search](../results/forecast/charts/08_fine_tuning_search.png)

![Neural network learning curve](../results/forecast/charts/07_neural_network_learning_curve.png)

The network's validation loss bottoms out after very few epochs (median best epoch across folds: 3) while training loss keeps falling. It quickly learns the stable part (location and normals), and everything after that is memorization.

## 6. Regional analysis

Averaging over the whole West may hide signals that point in opposite directions in different places. We grouped stations into standard climate regions, **fixed by state before looking at any results**, and report every region. This guards against picking whichever grouping happens to look good.

| Region | States | Stations |
|---|---|---|
| Pacific Northwest | WA, OR | 101 |
| Sierra Nevada | CA, NV | 49 |
| Northern Rockies | ID, MT, WY | 198 |
| Utah & Colorado | UT, CO | 135 |
| Southwest | AZ, NM | 24 |
| Alaska | AK | 10 |
| Mountain West (U.S. Census) | ID, MT, WY, UT, CO, NV, AZ, NM | 382 |

### 6.1 The climate signals are real and regional

![Where El Nino matters](../results/forecast/charts/03_where_el_nino_matters.png)

![Climate signal by region](../results/regional/charts/R1_climate_signal_by_region.png)

Three region–index pairs are significant at p < 0.05 for El Niño (Pacific Northwest r = −0.37, Northern Rockies −0.37, Southwest +0.37), plus Southwest PDO (+0.45). With 35 tests, about 2 would pass p < 0.05 by chance, and none survive the strict Bonferroni correction. The physical consistency of the pattern (north and south of the jet-stream shift moving in opposite directions, matching published climatology) makes it credible anyway.

![El Nino vs La Nina by region](../results/regional/charts/R2_el_nino_vs_la_nina_by_region.png)

| Region | La Niña winters | Neutral | El Niño winters |
|---|---|---|---|
| Pacific Northwest | **122%** | 99% | **86%** |
| Northern Rockies | 109% | 103% | 89% |
| Utah & Colorado | 103% | 99% | 103% |
| Southwest | **82%** | 92% | **132%** |
| Mountain West (Census) | 105% | 101% | 97% |

Utah & Colorado sit in the "transition zone" between the northern and southern responses, which is why the Mountain West as a whole shows only a weak signal.

### 6.2 Long-term decline

![Snow years by region](../results/regional/charts/R3_snow_years_by_region.png)

Snowpack has declined in most regions: Mountain West −5.4% of normal per decade (p = 0.02), Utah & Colorado −6.5% (p = 0.03), and Southwest −16.6% (p = 0.001). Alaska shows no trend. Because of this drift, a "normal" computed from 1982–2018 is slightly too high for the test seasons, which also makes the forecasting task harder.

### 6.3 Region-specific forecast models

![Regional forecast skill](../results/regional/charts/R4_regional_forecast_skill.png)

Training separate models per region did **not** fix the test-season problem. Most regions still scored below "normal" for peak snowpack, and the climate inputs (bar vs. black tick) usually hurt. The Southwest is the one exception: ridge regression scored +8% on peak snowpack and +6% on snow days, and gradient boosting +22% on snow days. With only 24 stations and wide uncertainty ranges, we treat that as suggestive only.

### 6.4 The simplest possible test: El Niño alone

To rule out overfitting completely, we fit a one-input model per region: *snow year (% of normal) = a + b × El Niño strength*, learned from 1982–2018 (two numbers per region).

![El Nino only forecast](../results/regional/charts/R5_el_nino_only_forecast.png)

| Region | Learned effect per +1 ONI | Test skill | Without 2025-26 (sensitivity) |
|---|---|---|---|
| Pacific Northwest | −15.5% | −15% | +14% |
| Northern Rockies | −10.6% | −36% | −32% |
| Utah & Colorado | −2.4% | −4% | −1% |
| Southwest | +21.2% | +0% | −12% |

The learned effects match the climatology, but they didn't verify on 2019–2026. The Pacific Northwest model would have shown modest skill (+14%) without the record-low 2025-26 season, which no index anticipated. We report the full 8-season result as the headline. With only 8 test seasons, one extreme year can decide the score.

## 7. Experimental forecast for winter 2026-27

![Forecast 2026-27](../results/forecast/charts/09_forecast_2026_27.png)

Using the validation-chosen model retrained on all seasons, with 2025-26 conditions and indices through October 2026 (a strong El Niño, ONI +2.3), the median forecast across 30 resort stations is **96% of normal peak snowpack** (range 88% at Stevens Pass to 107% at June Mountain). The north-to-south pattern matches the regional El Niño analysis. Given the test-season results, this is a lean, not a forecast to plan around.

## 8. What it means

- **What we can conclude:**
  - Pre-season climate indices carry real, physically sensible, region-dependent information about western snow years: El Niño means drier in the north and wetter in the south.
  - With 45 seasons of history, that information is not strong or stable enough to beat "expect a normal year" at the station level on recent seasons.
  - This matches the operational experience of NOAA's seasonal outlooks, which show only modest skill over climatology.
- **Why the neural network didn't win:**
  - Neural networks excel with many independent examples. Here the climate inputs provide only ~37 independent training examples (one per season), however many stations there are.
  - More capacity simply meant more ways to memorize those seasons. Early stopping, dropout, weight decay, and ensembling limited the damage but could not create signal that isn't there.
- **Limitations:**
  - Only 8 test seasons, with wide uncertainty ranges.
  - SNOTEL snow days are not resort operating days.
  - Climate indices were averaged over months, not used as sequences.
  - The test period was unusually extreme: record-negative PDO and the 2025-26 snow drought.

## 9. Next steps

1. **Forecast during the season.** Predict April 1 snowpack from Jan 1 or Feb 1 conditions. This is how NRCS water-supply forecasts work, and the skill is much higher. It uses the same data and pipeline.
2. **Sequence models.** Feed the monthly index series and daily SNOTEL history into an LSTM or 1D-CNN instead of seasonal averages. This would also be a natural ANN-class extension.
3. **NLP component.** Extract features from text such as NOAA's monthly seasonal-outlook discussions and OnTheSnow snow reports (keyword or embedding features, or a small local language model), then test whether they add skill beyond the numeric indices.
4. **More history per region.** Use all ~900 SNOTEL stations, add older snow-course data (some back to the 1930s), and evaluate on more seasons to shrink the uncertainty ranges.

## Reproducing the results

Setup and commands: [SETUP.md](../SETUP.md).

| What | Where |
|---|---|
| SNOTEL dataset builder | `src/data_parsing/build_snotel_dataset.py` → `data/processed/snotel_station_seasons.csv` |
| Main experiment (tuning, test, charts, saves models) | `src/models/forecast_experiment.py` → `results/forecast/` (~30 min on an RTX 5070) |
| Regional analysis (saves regional models) | `src/models/regional_analysis.py` → `results/regional/` (~3 min) |
| First-pass resort-only baseline | `src/models/train.py` → `results/` |
| Full logs of every test | `results/forecast/experiment_log.md`, `results/regional/regional_log.md`, `results/forecast/tuning_trials.csv` (every setting tried) |
| Archived Run 1 | `results/forecast_run1_single_validation/` |
| Saved models | `models/test_version/` (graded on test), `models/forecast_version/` (all seasons), `models/regional/`; see [models/README.md](../models/README.md) |
