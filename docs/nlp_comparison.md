# NLP Comparison: Do NWS Forecast Discussions Improve PowderCast?

*December 2026. This covers (1) running Kyler's existing NLP comparison as-is, (2) checking why it came out the way it did, and (3) a redesigned NLP experiment built on the in-season framework from [month-to-month-prediction-report.md](month-to-month-prediction-report.md).*

## Summary

- **The original comparison (`compare_nlp.py`) reproduces exactly.** Adding the five forecast-discussion keyword scores **lowers** accuracy for every model and target. Snowfall R² goes from 0.42 to 0.39; season length from 0.52 to 0.47.
- **A placebo test shows those NLP features act like noise, and slightly worse than noise.** Replacing them with randomly shuffled copies of themselves hurt *less* than the real features in 94–97% of 200 tries. Three design issues explain this:
  - The text comes from **summer** (Jul–Oct) discussions: 93% of resort-seasons never mention snow.
  - There are only **3 seasons** of data, and each model trains on 2 of them.
  - The scores mostly **encode location** (the "cold" score correlates +0.43 with longitude).
- **Redesigned experiment:** on each in-season forecast date (Dec 1 – Mar 1), we attached the **winter** forecast discussions written in the 3 days before. That's 2,321 office-dates from 26 NWS offices, 2003–2026, a median of ~5,600 words each. We tested three text representations (weather-word rates, TF-IDF topics, and transformer sentence embeddings computed on the GPU) on top of the measured snowpack.
- **Result: text gives at most a small, inconsistent boost.**
  - **Our best model (Ridge):** text changes test skill by −2.5 to +2.9 points, every 95% range includes zero, and validation preferred **no text** for all four targets.
  - **Gradient boosting:** text adds +3 to +8 points, with several ranges above zero. Even so, gradient boosting *with* text stays below Ridge *without* text.
  - **Snowpack change over the next month** (where text about upcoming storms should matter most): no model beats normal, with or without text.
- **Bottom line:** once you can measure the snowpack, forecast-discussion text doesn't reliably improve the forecast. The best PowderCast models remain text-free.

---

## Part 1: The original comparison (`src/models/compare_nlp.py`)

### What it does

- **Data:** `data/processed/all_resort_data_combined_with_nlp.csv` (built by `src/data_parsing/add_forecast_discussions.py`).
- **Text:** for each resort-season, one NWS Area Forecast Discussion summary per month from **July to October** before the season, from the resort's local NWS office.
- **Features:** the text is cleaned (stopwords removed, words lemmatized) and turned into five keyword-frequency scores: snow, cold, precipitation, warm, rain.
- **Models:** linear regression and Ridge, predicting season snowfall and season length from location + climate indices, **with vs. without** the five NLP scores.
- **Evaluation:** leave-one-season-out over the 3 seasons with complete text (2021-22 to 2023-24), 205 resort-seasons from 69 resorts and 27 NWS offices.

### Results (re-run, identical to `results/nlp_comparison.csv`)

| Target | Model | R² without NLP | R² with NLP | MAE without | MAE with |
|---|---|---|---|---|---|
| Season snowfall | Linear regression | 0.415 | 0.355 | 84.2 in | 95.6 in |
| Season snowfall | Ridge | 0.423 | 0.389 | 83.3 in | 91.3 in |
| Season length | Linear regression | 0.517 | 0.483 | 19.5 days | 20.4 days |
| Season length | Ridge | 0.516 | 0.473 | 19.6 days | 20.8 days |

Adding the NLP features made every model worse.

### Why: a placebo check (`src/models/nlp_placebo_check.py`)

We reran the Ridge comparison 200 times, each time replacing the NLP columns with a random shuffle of themselves. The values stay realistic but no longer match their resort-season. If the real text carried useful information, it should beat most shuffles.

| Target | R² change from real NLP | Shuffled NLP: median change [5th–95th] | Shuffles that did at least as well as the real NLP |
|---|---|---|---|
| Season snowfall | −0.034 | −0.007 [−0.030, +0.017] | 97% |
| Season length | −0.044 | −0.017 [−0.046, +0.003] | 94% |

The real features did worse than almost every random shuffle. Three problems with the setup explain it:

1. **Summer text says little about winter.** July–October discussions cover thunderstorms, smoke, heat and monsoon moisture for the next few days. The "snow" score is **zero for 93%** of resort-seasons.
2. **The scores mostly encode where the office is, not what the season will be.** For example, the cold score correlates +0.43 with longitude and the precipitation score −0.44. Location is already in the model, so these features add redundant, noisy versions of it, and with few rows that costs accuracy.
3. **There's too little data to learn anything new.** There are 3 seasons, each model trains on 2, and there are only 79 distinct office-season texts. A pre-season signal would also face the problem found in [REPORT.md](REPORT.md): nothing measured before the season beats "expect a normal year."

---

## Part 2: A better test, with winter discussions during the season

### Design

The month-to-month report showed that forecasts made **during** the season are very skillful, because the snowpack can be measured. The natural NLP question is whether the forecasters' own written discussion of the **coming week's weather** adds anything the snowpack measurement doesn't already know.

- **Text** (`src/data_parsing/build_afd_inseason.py`):
  - Each of 523 SNOTEL stations is mapped to its NWS office (26 offices) through the `api.weather.gov` points API.
  - For each office, season (2003–2026) and forecast date (Dec 1, Jan 1, Feb 1, Mar 1), we collected **every** Area Forecast Discussion issued in the 3 days before, from the Iowa Environmental Mesonet archive.
  - We kept the forecast narrative (synopsis, short term, long term) and removed aviation, fire weather, marine and hydrology sections and product headers.
  - Coverage: 93% of office-dates, median 5,319 words; the archive is thin in 2003–2004.
- **Three text representations** (`src/models/nlp_inseason_experiment.py`), fitted on training text only:

  | Representation | What it is |
  |---|---|
  | Weather-word rates | per-1,000-word rates of 8 word groups: snow, heavy, storm (trough, front, atmospheric river, moisture…), cold, warm, dry (ridge, high pressure, inversion…), rain, "snow level" |
  | TF-IDF topics (LSA) | TF-IDF over 1–2 word phrases → 10 latent topics with truncated SVD |
  | Transformer embeddings | `all-MiniLM-L6-v2` sentence embeddings (run on the RTX 5070, ~2 min for all text), averaged per date → 10 PCA components |

  Every text feature is **office-normalized**: we subtract that office's average for that forecast date over the training seasons. The model then sees how unusual this week's discussion is, not each office's writing style. That fixes problem 2 from Part 1.
- **Models:** the in-season Ridge model (the best model in the month-to-month report) and gradient boosting, trained without climate indices, **with vs. without** each text representation. Rows are identical in both versions.
- **Targets:** April 1 snowpack, peak snowpack and melt-out date (as in the in-season report), plus **snowpack change over the next month** (e.g. Feb 1 → Mar 1), the most direct test of text about upcoming storms.
- **Splits:** text starts in 2002, so models train on 2003–2018 seasons. Validation uses two blocks (2010-11 to 2013-14, 2014-15 to 2017-18), each predicted from earlier seasons. **Test is 2018-19 to 2025-26**, the same as every other report. Station normals use all seasons back to 1982 that come before each evaluation period. In total: 48,513 forecast snapshots.

### Results

![Text effect by representation](../results/nlp_inseason/charts/N1_text_effect_by_representation.png)

**Ridge regression:** test skill without text, and the change from adding each text representation (95% range from resampling test seasons):

| Target | Skill without text | + Weather words | + TF-IDF topics | + Embeddings | + All three |
|---|---|---|---|---|---|
| Snowpack change, next month | +1.5% | −1.2 [−6.8, +4.3] | −0.4 [−4.9, +3.5] | −1.1 [−3.4, +1.3] | −2.5 [−6.8, +1.7] |
| April 1 snowpack | +44.2% | +1.1 [−0.9, +3.8] | +2.9 [−0.7, +7.2] | +1.1 [−0.9, +3.8] | +2.2 [−1.2, +6.1] |
| Peak snowpack | +51.6% | +1.0 [−0.7, +2.7] | +2.0 [−2.4, +6.1] | +0.8 [−2.0, +3.4] | +1.4 [−3.1, +5.6] |
| Melt-out date | +26.2% | +0.3 [−2.8, +1.5] | +0.8 [−9.0, +4.1] | −0.7 [−22.4, +6.7] | −1.5 [−29.0, +8.0] |

On validation, Ridge was best **without text** for all four targets.

**Gradient boosting:**

| Target | Skill without text | + Weather words | + TF-IDF topics | + Embeddings | + All three |
|---|---|---|---|---|---|
| Snowpack change, next month | −11.3% | +0.0 [−12.8, +17.1] | +1.8 [−7.9, +13.8] | +4.2 [−9.0, +22.5] | +4.0 [−9.8, +23.3] |
| April 1 snowpack | +31.8% | +5.6 [−1.0, +11.9] | +3.0 [+0.3, +6.4] | +4.1 [+0.6, +11.5] | +4.5 [+1.8, +10.8] |
| Peak snowpack | +37.6% | +6.0 [−0.9, +10.1] | +4.7 [+1.9, +7.1] | +3.4 [−1.5, +9.1] | **+8.0** [+4.4, +11.8] |
| Melt-out date | +14.6% | +4.7 [+1.0, +11.6] | +3.2 [−12.0, +9.4] | **+7.7** [+3.9, +18.4] | +6.7 [−0.4, +15.1] |

On validation, gradient boosting chose text for melt-out (where it also helped on test) and for next-month change. It chose **no text** for April 1 and peak snowpack, even though text then helped on test.

![Text effect by forecast date](../results/nlp_inseason/charts/N2_text_effect_by_date.png)

### What the words say

![Words before snowy months](../results/nlp_inseason/charts/N3_words_before_snowy_months.png)

On the training seasons, discussions that mention **snow levels, rain, heavy, snow** more than usual come before months with more snowpack gain than normal. Mentions of rain and snow levels typically mean a wet storm is coming, and at mountain stations much of it falls as snow. Discussions heavy on **dry / ridge / high pressure** come before below-normal months. The directions make physical sense, but the correlations are tiny (|r| ≤ 0.11).

### Interpretation

1. **The text contains a real but small signal.** The word directions are physically sensible, and gradient boosting gains a few points from it with confidence ranges above zero.
2. **The snowpack measurement already holds most of what the text could add.** Ridge, our best model, gains at most about 1–3 points, with no statistical support. Validation would never have switched the text on.
3. **The best forecasts are still text-free.** Gradient boosting *with* text (April 1: 36%; peak: 46%) still trails Ridge *without* text (44%; 52%). The text helped the tree model partly make up for being a worse model, not beat the best one.
4. **Text didn't help forecast next month's snowpack change.** A discussion written 1–3 days before the forecast date describes about the next 7 days, but the target spans 30. And the coming week's weather is already partly visible in the snowpack and precipitation trends near the forecast date.

## Recommendations

- **Report the original NLP result honestly as a negative result, and explain why.** The placebo check is a good piece of evidence for the class.
- **For the NLP class, Part 2 is the stronger experiment:**
  - The text matches the forecast timing.
  - Writing style is controlled for by office-normalizing.
  - It compares classic (keyword rates, TF-IDF/LSA) and modern (transformer embeddings) representations.
  - It answers the right question: does text add to what we can already measure?
- **Ideas that could still make text pay off:**
  - Target **1–2 week** changes instead of a month, so the text's forecast horizon matches the target.
  - Use NOAA **Climate Prediction Center 6–10 / 8–14 day outlook discussions** (written specifically about the coming weeks).
  - Fine-tune a small transformer end-to-end on the text instead of using frozen embeddings.

## Reproducing

| Step | Command | Time |
|---|---|---|
| Original comparison | `python src/models/compare_nlp.py` | seconds |
| Placebo check | `cd src/models && python nlp_placebo_check.py` | ~1 min |
| Download winter discussions (cache is git-ignored, ~100 MB) | `python src/data_parsing/build_afd_inseason.py` | ~45 min |
| In-season NLP experiment | `python src/models/nlp_inseason_experiment.py` | ~4 min with a GPU |

Outputs:
- `results/nlp_comparison.csv` and `results/nlp_placebo_check.csv`
- `results/nlp_inseason/`: `nlp_inseason_log.md`, `validation.csv`, `test_results.csv`, `test_by_issue.csv`, `word_group_correlations.csv`, `charts/`
- `data/processed/snotel_station_wfo.csv` (station → NWS office) and `data/processed/afd_inseason_index.csv` (text coverage)

`sentence-transformers` is needed for the embeddings (added to `requirements.txt`).
