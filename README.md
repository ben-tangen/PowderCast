# PowderCast
Machine learning prediction for snow year prediction at resorts across the globe


**Results:** see [docs/REPORT.md](docs/REPORT.md), [docs/month-to-month-prediction-report.md](month-to-month-prediction-report.md), [docs/nlp-comparison.md](docs/nlp-comparison.md).

## How to run the month-to-month forecasting model

This trains and evaluates the model described in the
[month-to-month prediction report](docs/month-to-month-prediction-report.md).
The data it needs is already in the repository, so there is nothing extra to download.

**Requirements:** Python 3.12 or newer, and an internet connection to install packages.
A GPU is optional.

Run all commands from the root `PowderCast` folder.

### 1. Set up (one time)

**Windows (PowerShell)**
```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

**macOS / Linux**
```bash
bash setup.sh
```

### 2. Train and evaluate

For a quick check that everything works (reduced settings):

**Windows**
```powershell
.venv\Scripts\python src/models/inseason_experiment.py --quick
```

**macOS / Linux**
```bash
.venv/bin/python src/models/inseason_experiment.py --quick
```

For the full run that produces the report's results, use the same command without `--quick`.

The quick run takes about 4 minutes and the full run about 11 minutes on an RTX 5070.
Expect it to be slower without a GPU.

### 3. View the output

| Location | Contents |
|---|---|
| `results/inseason/inseason_log.md` | Full log of settings and scores |
| `results/inseason/test_results.csv` | Test scores for each model, target and forecast date |
| `results/inseason/charts/` | Charts used in the report |
| `models/inseason/` | Trained models |

**Note:** both runs overwrite the saved results and models. Quick-run numbers will not match the report.
To restore the committed files, run `git restore results models`.