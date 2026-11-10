# Saved models

Created by `src/models/save_models.py` using the settings that won fine-tuning in
`results/forecast/tuning_trials.csv`. See `results/forecast/experiment_log.md` for how each one scored.

| Folder | Trained on | Use it for |
|---|---|---|
| `test_version/` | 1981-82 to 2017-18 (train + validation) | Reproducing the test-set results in the experiment log |
| `forecast_version/` | 1981-82 to 2025-26 (all seasons) | New forecasts, e.g. winter 2026-27 |

Each folder contains:

- `linear_*.joblib`, `ridge_*.joblib`, `rf_*.joblib`, `gbm_*.joblib`: scikit-learn models, one per target
  (`peak_swe_in` = peak snowpack, `snow_days` = days with snow on the ground)
- `nn_ensemble.pt`: the PyTorch neural network (5 networks averaged; one network predicts both targets)
- `station_normals.csv`: each station's average season, which the models use as an input
- `metadata.json`: settings and exact input columns for every model

## Loading

```python
import sys; sys.path.insert(0, "src/models")
from save_models import load_model

gbm = load_model("models/forecast_version/gbm_peak_swe_in.joblib")
nn = load_model("models/forecast_version/nn_ensemble.pt")
pred = gbm.predict(rows)     # rows = DataFrame with the columns in metadata.json (+ normal_* columns)
both = nn.predict(rows)      # (n, 2) array: [peak_swe_in, snow_days]
```

The model files are about 100 MB in total, mostly the random forests, and are git-ignored by default.
To share them, re-create them with `save_models.py`, which takes about a minute, or remove `models/**/*.joblib` from `.gitignore`.
