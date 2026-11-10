# Setup & how to run PowderCast

## 1. One-time setup

You need **Python 3.11 or newer** (3.12 recommended). On Windows, install it with `winget install Python.Python.3.12`.
The Microsoft Store `python` shortcut won't work.

| OS | Run this in the PowderCast folder |
|---|---|
| Windows | `powershell -ExecutionPolicy Bypass -File setup.ps1` |
| macOS / Linux | `bash setup.sh` |

This creates a `.venv/` folder with every package installed. If you have an NVIDIA GPU, it also installs the GPU version of PyTorch automatically.
`.venv/` is git-ignored. Each person runs setup on their own machine.

Then activate the environment in each new terminal:

```powershell
.venv\Scripts\Activate.ps1        # Windows
source .venv/bin/activate         # macOS / Linux
```

(In VS Code, select the interpreter `.venv` with *Python: Select Interpreter*, and new terminals activate it automatically.)

## 2. Run the pipeline

All commands are run from the PowderCast folder with the environment active.

| Step | Command | Time | Output |
|---|---|---|---|
| Build SNOTEL dataset (downloads ~40 MB the first time, then uses the cache) | `python src/data_parsing/build_snotel_dataset.py` | ~15 min first time, 30 s after | `data/processed/snotel_station_seasons.csv` |
| Main experiment: tune, test, charts, save models | `python src/models/forecast_experiment.py` | ~30-60 min (faster with a GPU) | `results/forecast/`, `models/` |
| Quick smoke test of the experiment (tiny settings) | `python src/models/forecast_experiment.py --quick` | ~1 min | same folders (overwritten) |
| Redraw charts only (no training) | `python src/models/forecast_experiment.py --charts-only` | seconds | `results/forecast/charts/` |
| Re-save models from the last tuning results | `python src/models/save_models.py` | ~2 min | `models/` |
| First-pass resort-only baseline (earlier experiment) | `python src/models/train.py` | ~1 min | `results/` |

The processed dataset (`data/processed/snotel_station_seasons.csv`) is committed to git, so you can skip the
first step unless you want fresh data.

## 3. What is NOT in git (and how to get it back)

| Ignored | Why | Re-create with |
|---|---|---|
| `.venv/` | Thousands of package files, machine-specific | `setup.ps1` / `setup.sh` |
| `data/raw/snotel_cache/` | ~540 downloaded files | `build_snotel_dataset.py` |
| `data/raw/onthesnow/` | Scraped HTML pages | the parsers in `src/data_parsing/` |
| `models/**/*.joblib` | Random-forest files are ~100 MB | `save_models.py` |
| `results/forecast/chart_data.pkl` | Chart cache | re-run the experiment |

## 4. Where to read the results

- `results/forecast/experiment_log.md`: every test, its settings and its scores
- `results/forecast/charts/`: plain-language charts
- `docs/`: datasets, method and write-ups
