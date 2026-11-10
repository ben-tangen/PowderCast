# Run 1 (archived): single validation block

These are the results of the first full run, kept so the report can compare them with the final run in `results/forecast/`.

**Setup:** train 1982-2011, one validation block 2012-2018 (7 seasons), test 2019-2026.

**What went wrong, and why it was changed:**

1. **Tuning didn't carry over to test.** Flexible models scored about +16 to +25% better than the "spot's normal" benchmark on the 7 validation
   seasons, then scored -9% to -72% on test. The neural network had the best validation score and the worst test score.
   With only 7 validation seasons, models that had memorised individual seasons' climate patterns looked great.
2. **The "best model" was picked using test scores** (`experiment_log.md` here says "Best model overall ... Linear regression").
   That is a methodological mistake: the test set must not influence any choice. Run 2 picks using validation only.
3. **Forecasts weren't limited to possible values.** A few stations were forecast at below 0% of normal.
   Run 2 keeps snowpack at 0 or above and snow days between 0 and 366.
4. **The single-input importance chart was misleading for the linear model.** Shuffling one El Nino input broke offsetting interaction terms and
   produced bars of 1000%+. Run 2 shuffles whole groups of inputs instead, and handles climate by giving each season another season's climate.

**Fix:** Run 2 uses rolling validation, with 4 blocks covering 2003-2018 (16 seasons). Each block is predicted only from earlier seasons.
