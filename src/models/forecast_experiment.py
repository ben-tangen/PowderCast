"""PowderCast forecasting experiment: can last year's conditions + 5 climate indices predict next season?

Data: data/processed/snotel_station_seasons.csv (build with src/data_parsing/build_snotel_dataset.py).
One row = one SNOTEL station x one season. Everything in the features is known by ~Nov 1.

Targets
  peak_swe_in  peak snowpack (inches of water)          -> stand-in for "how much snow"
  snow_days    days with snow on the ground (SWE>=0.1)  -> stand-in for "season length"

Splits (chronological, by season, so the model never sees the future):
  train       WY 1982-2002
  validation  WY 2003-2018   4 rolling blocks (2003-06, 2007-10, 2011-14, 2015-18); each block is predicted by a
                             model trained only on earlier seasons. Used for every tuning decision, including which
                             model family is "best".
  test        WY 2019-2026   touched ONCE at the end, after refitting on train+validation

Headline metric: SKILL vs. "guess this spot's normal" =
  1 - MSE(model) / MSE(station average). 0% = no better than the normal, 100% = perfect.
(Raw R2 looks great just because snowy places are snowy; skill measures real forecasting.)

Usage:  .venv/Scripts/python src/models/forecast_experiment.py [--quick]
Outputs: results/forecast/  (experiment_log.md, CSVs, charts/*.png)
"""

from __future__ import annotations

import argparse
import pickle
import textwrap
import itertools
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "snotel_station_seasons.csv"
RESORT_DATA = ROOT / "data" / "processed" / "all_resort_data_combined_with_climate.csv"
OUT = ROOT / "results" / "forecast"
CHARTS = OUT / "charts"
SEED = 42

TRAIN_WY = (1982, 2002)   # always training
VAL_WY = (2003, 2018)     # rolling validation blocks (each also becomes training for later blocks)
VAL_FOLDS = [(2003, 2006), (2007, 2010), (2011, 2014), (2015, 2018)]
TEST_WY = (2019, 2026)
FORECAST_WY = 2027

TARGETS = ["peak_swe_in", "snow_days"]
TARGET_LABEL = {"peak_swe_in": "Peak snowpack", "snow_days": "Days with snow on the ground"}
TARGET_UNIT = {"peak_swe_in": "in of water", "snow_days": "days"}

BASICS = ["latitude", "longitude", "elevation_ft", "normal_peak_swe_in", "normal_snow_days"]
LAST_YEAR = ["recent5_peak_swe_in", "recent5_snow_days", "recent10_peak_swe_in", "recent10_snow_days",
             "prev_peak_swe_in", "prev_snow_days", "prev_melt_out_day", "prev_peak_day",
             "prev_precip_oct_apr_in", "prev_precip_may_sep_in"]
CLIMATE = ["oni_mar_oct", "pdo_mar_oct", "pna_mar_oct", "ao_mar_oct", "nao_mar_oct",
           "oni_aug_oct", "pdo_aug_oct", "pna_aug_oct", "ao_aug_oct", "nao_aug_oct", "oni_trend"]
ALL = BASICS + LAST_YEAR + CLIMATE
# Tuned choice: how many climate inputs to give the model. Climate is one value per season, so every extra
# climate input is another chance to memorise individual training seasons.
CLIMATE_SETS = {
    "all11": CLIMATE,
    "fall5": ["oni_aug_oct", "pdo_aug_oct", "pna_aug_oct", "ao_aug_oct", "nao_aug_oct"],
    "enso_pdo": ["oni_aug_oct", "pdo_aug_oct", "oni_trend"],
}
LOCATION = ["latitude", "longitude", "elevation_ft"]


def select_features(features, cfg):
    """Drop the climate inputs that are not in the tuned climate set."""
    keep = set(CLIMATE_SETS[cfg.get("climate_set", "all11")])
    return [f for f in features if f not in CLIMATE or f in keep]
FEATURE_SETS = {
    "Location + spot's normal": BASICS,
    "+ last year's season": BASICS + LAST_YEAR,
    "+ 5 climate indices": BASICS + CLIMATE,
    "Everything": ALL,
}
PLAIN = {
    "latitude": "Latitude", "longitude": "Longitude", "elevation_ft": "Elevation",
    "normal_peak_swe_in": "Spot's normal snowpack", "normal_snow_days": "Spot's normal snow days",
    "prev_peak_swe_in": "Last year: peak snowpack", "prev_snow_days": "Last year: snow days",
    "prev_melt_out_day": "Last year: melt-out date", "prev_peak_day": "Last year: date of peak",
    "prev_precip_oct_apr_in": "Last year: winter precip", "prev_precip_may_sep_in": "Last summer's precip",
    "recent5_peak_swe_in": "Avg of last 5 seasons: snowpack", "recent5_snow_days": "Avg of last 5 seasons: snow days",
    "recent10_peak_swe_in": "Avg of last 10 seasons: snowpack", "recent10_snow_days": "Avg of last 10 seasons: snow days",
    "oni_mar_oct": "El Nino (ONI) Mar-Oct", "oni_aug_oct": "El Nino (ONI) Aug-Oct", "oni_trend": "El Nino trend",
    "pdo_mar_oct": "Pacific Decadal (PDO) Mar-Oct", "pdo_aug_oct": "Pacific Decadal (PDO) Aug-Oct",
    "pna_mar_oct": "Pacific-N. America (PNA) Mar-Oct", "pna_aug_oct": "Pacific-N. America (PNA) Aug-Oct",
    "ao_mar_oct": "Arctic Osc. (AO) Mar-Oct", "ao_aug_oct": "Arctic Osc. (AO) Aug-Oct",
    "nao_mar_oct": "N. Atlantic Osc. (NAO) Mar-Oct", "nao_aug_oct": "N. Atlantic Osc. (NAO) Aug-Oct",
}
FAMILY_LABEL = {
    "normal": "Guess the spot's normal", "persistence": "Same as last year", "recent5": "Average of last 5 seasons",
    "linear": "Linear regression", "ridge": "Ridge regression", "rf": "Random forest",
    "gbm": "Gradient boosting", "nn": "Neural network",
}

# chart tokens (dataviz reference palette, light mode)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
BLUE, ORANGE, AQUA, RED, GRAY, MID = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#a3a29c", "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list("rb", [RED, MID, BLUE])

LOG: list[str] = []


def log(line: str = "") -> None:
    print(line, flush=True)
    LOG.append(line)


# =============================================================================== data
def load() -> pd.DataFrame:
    df = pd.read_csv(DATA).sort_values(["station", "wy"])
    for t in TARGETS:  # recent averages use ONLY earlier seasons (shift(1)), so no peeking
        past = df.groupby("station")[t].shift(1)
        for n in (5, 10):
            df[f"recent{n}_{t}"] = past.groupby(df.station).transform(lambda s: s.rolling(n, min_periods=3).mean())
    df = df.dropna(subset=TARGETS + ["prev_peak_swe_in", "prev_snow_days"])
    df = df[df.wy.between(TRAIN_WY[0], TEST_WY[1])]
    n_train = df[df.wy.between(*TRAIN_WY)].groupby("station").size()
    keep = n_train[n_train >= 15].index  # need a reliable "normal" from training years
    df = df[df.station.isin(keep)].reset_index(drop=True)
    df["split"] = np.select(
        [df.wy.between(*TRAIN_WY), df.wy.between(*VAL_WY)], ["train", "val"], "test"
    )
    return df


def with_normals(df: pd.DataFrame, fit_mask: pd.Series) -> pd.DataFrame:
    """Station averages computed ONLY from rows in fit_mask (no peeking at eval seasons)."""
    normals = df[fit_mask].groupby("station")[TARGETS].mean().add_prefix("normal_")
    out = df.drop(columns=[c for c in normals.columns if c in df], errors="ignore")
    return out.merge(normals, left_on="station", right_index=True, how="left")


def metrics(y, p, normal) -> dict:
    mse_m, mse_n = mean_squared_error(y, p), mean_squared_error(y, normal)
    return {"skill": 1 - mse_m / mse_n, "MAE": mean_absolute_error(y, p),
            "RMSE": mse_m ** 0.5, "R2": r2_score(y, p)}


def season_bootstrap(df, pred, target, n=2000, seed=SEED):
    """95% CI of skill, resampling whole seasons (rows within a season share the climate)."""
    rng = np.random.default_rng(seed)
    err_m = (df[target].to_numpy() - pred) ** 2
    err_n = (df[target].to_numpy() - df[f"normal_{target}"].to_numpy()) ** 2
    g = pd.DataFrame({"s": df.season.to_numpy(), "m": err_m, "n": err_n}).groupby("s").sum()
    m, nn = g.m.to_numpy(), g.n.to_numpy()
    idx = rng.integers(0, len(g), size=(n, len(g)))
    skills = 1 - m[idx].sum(1) / nn[idx].sum(1)
    return np.percentile(skills, [2.5, 97.5])


# =============================================================================== sklearn models
class ClipToTrainingRange(BaseEstimator, TransformerMixin):
    """Clip each input to the min/max seen in training. Recent PDO values (2022-2025) are more negative than any
    training season; without this, linear models and neural nets extrapolate wildly."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.nanmin(X, 0), np.nanmax(X, 0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


class ClimateByLocation(BaseEstimator, TransformerMixin):
    """Adds climate x (lat, lon, elevation) products, so a linear model can learn that El Nino helps the south and
    hurts the north. Deliberately NO climate x climate terms: those are constant within a season and let a linear
    model memorise individual training years (that overfit badly on test in an earlier run)."""

    def fit(self, X, y=None):
        self.cols_ = list(X.columns)
        self.mu_ = X.mean()
        return self

    def transform(self, X):
        X = X.copy()
        clim = [c for c in self.cols_ if c in CLIMATE]
        for c in clim:
            for loc in [l for l in LOCATION if l in self.cols_]:
                X[f"{c}*{loc}"] = (X[c] - self.mu_[c]) * (X[loc] - self.mu_[loc])
        return X


def sk_pipeline(family: str, cfg: dict):
    if family == "linear":
        reg = LinearRegression()
    elif family == "ridge":
        reg = Ridge(alpha=cfg["alpha"])
    elif family == "rf":
        reg = RandomForestRegressor(n_estimators=200, max_depth=cfg["max_depth"],
                                    min_samples_leaf=cfg["min_samples_leaf"],
                                    max_features=cfg["max_features"], n_jobs=-1, random_state=SEED)
    elif family == "gbm":
        reg = HistGradientBoostingRegressor(learning_rate=cfg["learning_rate"],
                                            max_leaf_nodes=cfg["max_leaf_nodes"],
                                            min_samples_leaf=cfg["min_samples_leaf"],
                                            l2_regularization=cfg["l2"], max_iter=cfg["max_iter"],
                                            early_stopping=False, random_state=SEED)
    else:
        raise ValueError(family)
    steps = [ClimateByLocation()] if cfg.get("interactions") else []
    steps += [SimpleImputer(strategy="median"), ClipToTrainingRange(), StandardScaler()]
    return make_pipeline(*steps, reg)


def sk_fit_predict(family, cfg, target, fit_df, eval_df, features):
    anomaly = cfg["target_mode"] == "anomaly"
    features = select_features(features, cfg)
    y = fit_df[target] - (fit_df[f"normal_{target}"] if anomaly else 0)
    model = sk_pipeline(family, cfg).fit(fit_df[features], y)

    def predict(d):
        return physical(model.predict(d[features]) + (d[f"normal_{target}"].to_numpy() if anomaly else 0), target)

    return predict(eval_df), predict


class SavedSklearnModel:
    """Wraps the fitted pipeline + the info needed to use it (features, anomaly mode, station normals)."""

    def __init__(self, family, target, cfg, fit_df):
        self.family, self.target, self.cfg = family, target, cfg
        self.features = select_features(ALL, cfg)
        self.anomaly = cfg["target_mode"] == "anomaly"
        y = fit_df[target] - (fit_df[f"normal_{target}"] if self.anomaly else 0)
        self.pipeline = sk_pipeline(family, cfg).fit(fit_df[self.features], y)

    def predict(self, rows: pd.DataFrame):
        p = self.pipeline.predict(rows[self.features])
        return physical(p + (rows[f"normal_{self.target}"].to_numpy() if self.anomaly else 0), self.target)


def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


CS = list(CLIMATE_SETS)
# (for linear models raw vs anomaly target is mathematically identical because the normal is an input,
#  so they only use "anomaly")
SK_GRIDS = {
    "linear": grid(interactions=[False, True], climate_set=CS, target_mode=["anomaly"]),
    "ridge": grid(alpha=[0.1, 1, 10, 100, 1000, 10000, 100000], interactions=[False, True], climate_set=CS,
                  target_mode=["anomaly"]),
    "rf": grid(max_depth=[8, 16], min_samples_leaf=[20, 80], max_features=[0.33, 0.66], climate_set=CS,
               target_mode=["anomaly", "raw"]),
    "gbm": grid(learning_rate=[0.03, 0.1], max_leaf_nodes=[15, 31], min_samples_leaf=[40, 200], l2=[1.0],
                max_iter=[150, 400], climate_set=CS, target_mode=["anomaly", "raw"]),
}


LIMITS = {"peak_swe_in": (0, None), "snow_days": (0, 366)}


def physical(p, target):
    """Snowpack can't be negative and a season has at most 366 days."""
    lo, hi = LIMITS[target]
    return np.clip(p, lo, hi)


def make_folds(df):
    """Rolling-origin validation: for each block, train on every season before it (normals from those seasons)."""
    out = []
    for a, b in VAL_FOLDS:
        d = with_normals(df, df.wy < a)
        out.append((d[d.wy < a], d[d.wy.between(a, b)]))
    return out


def fold_skills(va_all, p, t):
    out = {}
    for a, b in VAL_FOLDS:
        m = va_all.wy.between(a, b).to_numpy()
        out[f"{a - 1}-{b}"] = round(metrics(va_all[t][m], p[m], va_all[f"normal_{t}"][m])["skill"], 4)
    return out


def cv_sk(fam, cfg, t, folds, feats):
    return np.concatenate([sk_fit_predict(fam, cfg, t, fit, ev, feats)[0] for fit, ev in folds])


def cv_nn(cfg, folds, feats, max_epochs):
    preds, epochs, hist = [], [], None
    for fit, ev in folds:
        m = NNModel(cfg, feats).fit(fit, ev, max_epochs=max_epochs)
        preds.append(m.predict_all(ev))
        epochs.append(m.best_epoch)
        hist = m.history
    return np.concatenate(preds), int(np.median(epochs)), hist


INPUT_GROUPS = {
    "Spot's normal": ["normal_peak_swe_in", "normal_snow_days"],
    "Location": ["latitude", "longitude", "elevation_ft"],
    "Last season": ["prev_peak_swe_in", "prev_snow_days", "prev_melt_out_day", "prev_peak_day",
                    "prev_precip_oct_apr_in", "prev_precip_may_sep_in"],
    "Recent 5/10-season averages": ["recent5_peak_swe_in", "recent5_snow_days", "recent10_peak_swe_in",
                                    "recent10_snow_days"],
    "Climate indices": CLIMATE,
}


# =============================================================================== neural network
class Net(torch.nn.Module):
    def __init__(self, n_in, n_out, layers, width, dropout, activation):
        super().__init__()
        act = {"relu": torch.nn.ReLU, "silu": torch.nn.SiLU}[activation]
        mods, prev = [], n_in
        for _ in range(layers):
            mods += [torch.nn.Linear(prev, width), act(), torch.nn.Dropout(dropout)]
            prev = width
        mods.append(torch.nn.Linear(prev, n_out))
        self.body = torch.nn.Sequential(*mods)

    def forward(self, x):
        return self.body(x)


class NNModel:
    """Joint 2-output MLP (predicts both targets at once). sklearn-like fit/predict."""

    def __init__(self, cfg, features, seed=SEED):
        self.cfg, self.features, self.seed = cfg, select_features(features, cfg), seed

    def _y(self, d):
        y = d[TARGETS].to_numpy(dtype=float)
        if self.cfg["target_mode"] == "anomaly":
            y = y - d[[f"normal_{t}" for t in TARGETS]].to_numpy(dtype=float)
        return y

    def fit(self, fit_df, val_df=None, epochs=None, max_epochs=300, patience=25):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.prep = make_pipeline(SimpleImputer(strategy="median"), ClipToTrainingRange(), StandardScaler()).fit(fit_df[self.features])
        self.ymu, self.ysd = self._y(fit_df).mean(0), self._y(fit_df).std(0)
        X = torch.tensor(self.prep.transform(fit_df[self.features]), dtype=torch.float32, device=DEVICE)
        Y = torch.tensor((self._y(fit_df) - self.ymu) / self.ysd, dtype=torch.float32, device=DEVICE)
        if val_df is not None:
            Xv = torch.tensor(self.prep.transform(val_df[self.features]), dtype=torch.float32, device=DEVICE)
            Yv = torch.tensor((self._y(val_df) - self.ymu) / self.ysd, dtype=torch.float32, device=DEVICE)
        c = self.cfg
        self.net = Net(X.shape[1], len(TARGETS), c["layers"], c["width"], c["dropout"], c["activation"]).to(DEVICE)
        opt = torch.optim.AdamW(self.net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        lossf = torch.nn.MSELoss()
        n_epochs = epochs or max_epochs
        self.history = {"train": [], "val": []}
        best, best_state, best_epoch, bad = np.inf, None, 0, 0
        for ep in range(1, n_epochs + 1):
            self.net.train()
            perm = torch.tensor(rng.permutation(len(X)), device=DEVICE)
            tot = torch.zeros((), device=DEVICE)
            for i in range(0, len(X), c["batch"]):
                b = perm[i : i + c["batch"]]
                opt.zero_grad()
                loss = lossf(self.net(X[b]), Y[b])
                loss.backward()
                opt.step()
                tot += loss.detach() * len(b)
            self.history["train"].append(tot.item() / len(X))
            if val_df is not None:
                self.net.eval()
                with torch.no_grad():
                    vl = lossf(self.net(Xv), Yv).item()
                self.history["val"].append(vl)
                if vl < best - 1e-4:
                    best, best_epoch, bad = vl, ep, 0
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
                    if epochs is None and bad >= patience:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_epoch = best_epoch if val_df is not None else n_epochs
        return self

    def predict_all(self, d) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            p = self.net(torch.tensor(self.prep.transform(d[self.features]), dtype=torch.float32, device=DEVICE)).cpu().numpy()
        p = p * self.ysd + self.ymu
        if self.cfg["target_mode"] == "anomaly":
            p = p + d[[f"normal_{t}" for t in TARGETS]].to_numpy(dtype=float)
        for k, t in enumerate(TARGETS):
            p[:, k] = physical(p[:, k], t)
        return p


class Ensemble:
    def __init__(self, models):
        self.models = models

    def predict_all(self, d):
        return np.mean([m.predict_all(d) for m in self.models], axis=0)


def nn_search_space(n, seed=SEED):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append({
            "layers": int(rng.choice([1, 2, 3])),
            "width": int(rng.choice([32, 64, 128, 256])),
            "dropout": float(rng.choice([0.0, 0.1, 0.2, 0.3])),
            "lr": float(10 ** rng.uniform(-3.5, -2.3)),
            "weight_decay": float(10 ** rng.uniform(-6, -1.5)),
            "batch": int(rng.choice([64, 128, 256])),
            "activation": str(rng.choice(["relu", "silu"])),
            "target_mode": str(rng.choice(["anomaly", "raw"])),
            "climate_set": str(rng.choice(CS)),
        })
    return out


def nn_final(cfg, epochs, fit_df, features, seeds):
    return Ensemble([NNModel(cfg, features, seed=s).fit(fit_df, epochs=max(epochs, 5)) for s in seeds])


# =============================================================================== charts
def style(ax, grid_axis="x"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def new_fig(w, h, ncols=1, nrows=1, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), facecolor=SURFACE, **kw)
    return fig, axes


def title(fig, main, sub):
    """Title + wrapped plain-language subtitle in fixed inches from the top; returns the rect top for tight_layout."""
    w, h = fig.get_size_inches()
    lines = textwrap.wrap(sub, int(w * 15.5))
    fig.text(0.01, 1 - 0.12 / h, main, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.01, 1 - 0.45 / h, "\n".join(lines), ha="left", va="top", fontsize=9.5, color=INK2, linespacing=1.4)
    return 1 - (0.62 + 0.2 * len(lines)) / h


def save(fig, name):
    fig.savefig(CHARTS / name, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def chart_split(df):
    fig, ax = new_fig(10, 3.6)
    style(ax, grid_axis="x")
    ax.grid(False)
    a, b = TRAIN_WY
    ax.barh(0, b - a + 1, left=a - 0.5, color=BLUE, height=0.5, edgecolor=SURFACE, lw=2)
    n = (df.split == "train").sum()
    ax.text((a + b) / 2, 0.33, f"TRAIN: the model learns\n{a - 1}-{str(a)[2:]} to {b - 1}-{str(b)[2:]}\n"
            f"{n:,} station-seasons", ha="center", va="bottom", fontsize=8.5, color=INK, linespacing=1.3)
    for i, (fa, fb) in enumerate(VAL_FOLDS):
        ax.barh(0, fb - fa + 1, left=fa - 0.5, color=ORANGE, height=0.5, edgecolor=SURFACE, lw=2)
        ax.text((fa + fb) / 2, 0, f"V{i + 1}", ha="center", va="center", fontsize=8.5, color=SURFACE,
                fontweight="bold")
    n = (df.split == "val").sum()
    va_, vb = VAL_WY
    ax.text((va_ + vb) / 2, -0.33, f"VALIDATION: we fine-tune settings\n4 blocks, {va_ - 1}-{str(va_)[2:]} to "
            f"{vb - 1}-{str(vb)[2:]} ({n:,} station-seasons)\neach block is predicted using only the seasons before it",
            ha="center", va="top", fontsize=8.5, color=INK, linespacing=1.3)
    a, b = TEST_WY
    ax.barh(0, b - a + 1, left=a - 0.5, color=AQUA, height=0.5, edgecolor=SURFACE, lw=2)
    n = (df.split == "test").sum()
    ax.text((a + b) / 2, 0.33, f"TEST: final exam, used once\n{a - 1}-{str(a)[2:]} to {b - 1}-{str(b)[2:]}\n"
            f"{n:,} station-seasons", ha="center", va="bottom", fontsize=8.5, color=INK, linespacing=1.3)
    ax.set_ylim(-1.5, 1.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Season (labelled by the spring it ends in)", color=INK2, fontsize=9)
    top = title(fig, "How the data is split",
                "Split by time, never at random: the model only learns from seasons that came BEFORE the ones it is "
                "graded on, just like a real forecast.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "00_how_the_data_is_split.png")


def chart_ablation(abl):
    fams = [f for f in ["ridge", "gbm", "nn"] if f in abl.family.unique()]
    colors = dict(zip(["ridge", "gbm", "nn"], [AQUA, BLUE, ORANGE]))
    sets = list(FEATURE_SETS)
    fig, axes = new_fig(12, 5.2, ncols=2, sharey=True)
    h = 0.8 / len(fams)
    floor = -60
    for ax, t in zip(axes, TARGETS):
        style(ax)
        for k, f in enumerate(fams):
            sub = abl[(abl.family == f) & (abl.target == t)].set_index("feature_set").loc[sets]
            y = np.arange(len(sets))[::-1] + (len(fams) - 1) / 2 * h - k * h
            v = sub.test_skill.to_numpy() * 100
            ax.barh(y, np.maximum(v, floor), height=h, color=colors[f], edgecolor=SURFACE, lw=1.5,
                    label=FAMILY_LABEL[f])
            for yi, vi in zip(y, v):
                if vi <= floor:
                    ax.text(floor + 1, yi, f"<< {vi:+.0f}%", va="center", fontsize=8, color=SURFACE,
                            fontweight="bold")
                else:
                    ax.text(max(vi, 0) + 0.8, yi, f"{vi:+.0f}%", va="center", fontsize=8, color=INK2)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_xlim(floor, max(12, abl.test_skill.max() * 100 + 8))
        ax.set_yticks(np.arange(len(sets))[::-1], sets, color=INK)
        ax.set_title(TARGET_LABEL[t], loc="left", fontsize=11, color=INK)
        ax.set_xlabel("% better than guessing the spot's normal (test seasons)", fontsize=8.5, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    top = title(fig, "What information actually helps?",
                "Same models, different inputs. Compare '+ 5 climate indices' and '+ last year's season' against the "
                "top row to see what each kind of information adds on seasons the models never saw.")
    fig.tight_layout(rect=(0, 0.06, 1, top))
    save(fig, "02_what_information_helps.png")


def chart_importance(imp, best_family):
    groups = list(INPUT_GROUPS)
    gcol = {"Spot's normal": GRAY, "Location": GRAY, "Last season": BLUE, "Recent 5/10-season averages": BLUE,
            "Climate indices": ORANGE}
    fig, axes = new_fig(12, 4.2, ncols=2, sharey=True)
    for ax, t in zip(axes, TARGETS):
        style(ax)
        s = imp[imp.target == t].set_index("group").loc[groups]
        y = np.arange(len(groups))[::-1]
        v = s["drop"].to_numpy() * 100
        ax.barh(y, v, color=[gcol[g] for g in groups], height=0.62, edgecolor=SURFACE, lw=1.5)
        ax.errorbar(v, y, xerr=s["drop_sd"].to_numpy() * 100, fmt="none", ecolor=INK2, lw=1, capsize=3)
        for yi, vi, sd in zip(y, v, s["drop_sd"].to_numpy() * 100):
            ax.text(max(vi, 0) + sd + 1, yi, f"{vi:.0f} pts", va="center", fontsize=8.5, color=INK)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(y, groups, color=INK)
        ax.set_title(TARGET_LABEL[t], loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Forecast skill lost when this information is scrambled (percentage points)", fontsize=8.5,
                      color=INK2)
    top = title(fig, f"What the {FAMILY_LABEL[best_family].lower()} relies on",
                "We give the model scrambled information on the test seasons (e.g. the WRONG year's climate indices) "
                "and measure how much worse the forecast gets. Bigger bar = the model relies on it more. "
                "Grey = place, blue = recent history, orange = climate.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "06_what_the_model_uses.png")


def chart_val_vs_test(final):
    fams = ["linear", "ridge", "rf", "gbm", "nn"]
    fig, axes = new_fig(12, 4.4, ncols=2, sharey=True)
    for ax, t in zip(axes, TARGETS):
        style(ax)
        s = final[(final.target == t)].set_index("family").loc[fams]
        y = np.arange(len(fams))[::-1]
        v, te_ = s.val_skill.to_numpy() * 100, s.skill.to_numpy() * 100
        floor = -60
        te_c = np.maximum(te_, floor)
        for yi, a, b in zip(y, v, te_c):
            ax.plot([a, b], [yi, yi], color=GRAY, lw=2, zorder=1)
        ax.scatter(v, y, s=70, color=ORANGE, edgecolor=SURFACE, lw=1.5, zorder=3, label="Validation (tuning)")
        ax.scatter(te_c, y, s=70, color=AQUA, edgecolor=SURFACE, lw=1.5, zorder=3, label="Test (final exam)")
        for yi, b, raw in zip(y, te_c, te_):
            ax.text(b, yi + 0.22, f"{raw:+.0f}%" + (" (off chart)" if raw <= floor else ""), ha="center",
                    fontsize=8, color=INK2)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_xlim(floor - 3, max(10, np.nanmax(v) + 5))
        ax.set_yticks(y, [FAMILY_LABEL[f] for f in fams], color=INK)
        ax.set_title(TARGET_LABEL[t], loc="left", fontsize=11, color=INK)
        ax.set_xlabel("% better than guessing the spot's normal", fontsize=8.5, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    top = title(fig, "Did tuning scores hold up on the final exam?",
                "Orange = score during fine-tuning (validation seasons), green = score on the untouched test seasons. "
                "A long grey line means the model looked better during tuning than it really was.")
    fig.tight_layout(rect=(0, 0.07, 1, top))
    save(fig, "11_tuning_vs_final_exam.png")


def chart_leaderboard(final):
    fig, axes = new_fig(12, 4.8, ncols=2, sharey=True)
    order = ["normal", "persistence", "recent5", "linear", "ridge", "rf", "gbm", "nn"]
    for ax, t in zip(axes, TARGETS):
        style(ax)
        sub = final[(final.target == t)].set_index("family").loc[order]
        y = np.arange(len(order))[::-1]
        vals = sub.skill.to_numpy() * 100
        best = sub.skill.idxmax()
        cols = [GRAY if f in ("normal", "persistence", "recent5") else (ORANGE if f == best else BLUE) for f in order]
        lo = (sub.skill - sub.ci_low).to_numpy() * 100
        hi = (sub.ci_high - sub.skill).to_numpy() * 100
        floor = -60
        shown = np.maximum(vals, floor)
        ax.barh(y, shown, color=cols, height=0.62, edgecolor=SURFACE, lw=2)
        ok = vals > floor
        ax.errorbar(vals[ok], y[ok], xerr=[np.minimum(lo[ok], vals[ok] - floor), hi[ok]], fmt="none",
                    ecolor=INK2, lw=1, capsize=3)
        for yi, v, l_, h in zip(y, vals, lo, hi):
            if v <= floor:
                ax.text(floor + 1.5, yi, f"<< {v:+.0f}% (off the chart)", va="center", fontsize=8.5, color=SURFACE,
                        fontweight="bold")
            else:
                ax.text(max(v + h, 0) + 1.5, yi, f"{v:+.0f}%", va="center", fontsize=9, color=INK)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(y, [FAMILY_LABEL[f] for f in order], color=INK)
        ax.set_title(f"{TARGET_LABEL[t]}", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("% better than guessing the spot's normal  (test seasons 2018-19 to 2025-26)", fontsize=8.5, color=INK2)
        ax.set_xlim(floor, max(15, np.nanmax(np.where(ok, vals + hi, 0)) + 12))
    top = title(fig, "Which model forecasts best?",
          "Bars right of 0 beat the simple 'expect a normal year' guess; left of 0 is worse than that guess. "
          "Whiskers = 95% range when re-sampling test seasons. Orange = best.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "01_which_model_is_best.png")


def station_oni_corr(df):
    d = df.copy()
    d["anom"] = d.peak_swe_in / d.normal_peak_swe_in - 1
    rows = []
    for st, g in d.groupby("station"):
        if len(g) >= 20:
            rows.append((st, g.longitude.iloc[0], g.latitude.iloc[0], g["anom"].corr(g["oni_aug_oct"]),
                         g.nearest_resort.iloc[0] if isinstance(g.nearest_resort.iloc[0], str) else ""))
    c = pd.DataFrame(rows, columns=["station", "lon", "lat", "r", "resort"])
    return c


def chart_map(c):
    c = c[c.lon > -125]  # contiguous US only (Alaska stations are in the log/CSV)
    fig, ax = new_fig(9.5, 7.5)
    style(ax, grid_axis="both")
    sc = ax.scatter(c.lon, c.lat, c=c.r, cmap=DIVERGING, vmin=-0.6, vmax=0.6, s=34,
                    edgecolor=SURFACE, lw=0.6)
    show = {"Stevens Pass Ski Resort": "Stevens Pass", "Mt. Bachelor Ski Resort": "Mt. Bachelor",
            "Palisades Tahoe Ski Resort": "Palisades Tahoe", "Brighton Ski Resort": "Brighton/Alta",
            "Jackson Hole Mountain Resort": "Jackson Hole", "Loveland": "Loveland", "Taos Ski Valley": "Taos",
            "Big Sky Resort": "Big Sky", "Schweitzer Mountain Resort": "Schweitzer", "Telluride Ski Resort": "Telluride",
            "Sun Valley Resort": "Sun Valley", "Mammoth Mountain Ski Resort": "Mammoth"}
    pick = c[c.resort.isin(show)].sort_values("r").drop_duplicates("resort")
    ax.scatter(pick.lon, pick.lat, s=60, facecolor="none", edgecolor=INK, lw=1.2)
    for _, r in pick.iterrows():
        ax.annotate(show[r.resort], (r.lon, r.lat), xytext=(7, 5), textcoords="offset points", fontsize=8.5,
                    color=INK, fontweight="bold")
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label("Correlation: El Nino strength (Aug-Oct) vs. that winter's snowpack", fontsize=8.5, color=INK2)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    ax.text(0.01, 0.01, "Blue: El Nino years tend to be SNOWIER here.   Red: El Nino years tend to be DRIER here.",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    ax.set_xlabel("Longitude", fontsize=9, color=INK2)
    ax.set_ylabel("Latitude", fontsize=9, color=INK2)
    ax.set_aspect(1.25)
    top = title(fig, "Where does El Nino matter?",
          "Each dot is a SNOTEL station (1982-2026). El Nino pushes snow in opposite directions in the north and the "
          "south, which is why a single average effect is close to zero.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "03_where_el_nino_matters.png")


def chart_pred_vs_actual(test_df, preds, best_family):
    fig, axes = new_fig(11, 5, ncols=2)
    for ax, t, k in zip(axes, TARGETS, range(2)):
        style(ax, grid_axis="both")
        y, p = test_df[t].to_numpy(), preds[t]
        ax.scatter(y, p, s=7, alpha=0.35, color=BLUE, lw=0)
        lo, hi = 0, max(y.max(), p.max()) * 1.03
        ax.plot([lo, hi], [lo, hi], ls="--", color=INK2, lw=1)
        ax.text(hi * 0.97, hi * 0.9, "perfect\nforecast", ha="right", fontsize=8, color=INK2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"What actually happened ({TARGET_UNIT[t]})", fontsize=9, color=INK2)
        ax.set_ylabel(f"What the model predicted ({TARGET_UNIT[t]})", fontsize=9, color=INK2)
        m = metrics(y, p, test_df[f"normal_{t}"])
        ax.set_title(f"{TARGET_LABEL[t]}   (typical miss: {m['MAE']:.1f} {TARGET_UNIT[t]})", loc="left",
                     fontsize=10.5, color=INK)
    top = title(fig, f"Predicted vs. actual on the test seasons ({FAMILY_LABEL[best_family]})",
          "Each dot is one station in one test season. Most of the accuracy comes from knowing which places are "
          "usually snowy; the year-to-year swings are much harder.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "04_predicted_vs_actual.png")


def chart_timelines(df_all, pred_col, best_family):
    wanted = ["Loveland", "Brighton Ski Resort", "Stevens Pass Ski Resort", "Palisades Tahoe Ski Resort",
              "Jackson Hole Mountain Resort", "Taos Ski Valley"]
    present = [w for w in wanted if (df_all.nearest_resort == w).any()]
    present = present[:6]
    if not present:
        return
    n = len(present)
    fig, axes = new_fig(12, 2.6 * ((n + 1) // 2), ncols=2, nrows=(n + 1) // 2, squeeze=False)
    for ax, resort in zip(axes.ravel(), present):
        style(ax, grid_axis="y")
        st = df_all[df_all.nearest_resort == resort].station.value_counts().index[0]
        g = df_all[df_all.station == st].sort_values("wy")
        ax.axvspan(TEST_WY[0] - 0.5, TEST_WY[1] + 0.5, color=AQUA, alpha=0.10, lw=0)
        ax.plot(g.wy, g.peak_swe_in, color=BLUE, lw=2, marker="o", ms=3, label="Actual")
        tg = g[g.split == "test"]
        ax.plot(tg.wy, tg[pred_col], color=ORANGE, lw=0, marker="o", ms=7, mec=SURFACE, mew=1.5,
                label="Forecast (test)")
        ax.axhline(g.normal_peak_swe_in.iloc[0], color=GRAY, ls="--", lw=1, label="Normal")
        ax.set_title(f"{resort}  ({g.station_name.iloc[0]} station)", loc="left", fontsize=9.5, color=INK)
        ax.set_ylabel("Peak snowpack (in)", fontsize=8, color=INK2)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes.ravel()[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    top = title(fig, "Real snow years at stations next to ski resorts",
          f"Blue = what happened each season. Orange = the {FAMILY_LABEL[best_family].lower()}'s forecast for the "
          "test seasons (shaded), made before each season began. Dashed = the spot's normal.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "05_resort_timelines.png")


def chart_nn_curves(history, cfg):
    fig, ax = new_fig(8, 4.5)
    style(ax, grid_axis="y")
    ep = np.arange(1, len(history["train"]) + 1)
    ax.plot(ep, history["train"], color=BLUE, lw=2, label="Training data")
    ax.plot(ep, history["val"], color=ORANGE, lw=2, label="Validation data")
    best = int(np.argmin(history["val"])) + 1
    ax.axvline(best, color=INK2, ls="--", lw=1)
    ax.text(best + 1, max(history["val"]) * 0.98, f"best epoch = {best}\n(stop here)", fontsize=8.5, color=INK2, va="top")
    ax.set_xlabel("Epoch (one pass over the training data)", fontsize=9, color=INK2)
    ax.set_ylabel("Error (mean squared, standardized)", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=9)
    arch = f"{cfg['layers']} hidden layer(s) x {cfg['width']} neurons, {cfg['activation']}, dropout {cfg['dropout']}"
    top = title(fig, "Neural network learning curve (best tuned network)",
          f"{arch}. When validation error stops falling while training error keeps falling, the network is starting "
          "to memorize - early stopping keeps the best point.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "07_neural_network_learning_curve.png")


def chart_tuning(trials):
    fams = ["linear", "ridge", "rf", "gbm", "nn"]
    fig, axes = new_fig(12, 4.6, ncols=2, sharey=True)
    rng = np.random.default_rng(0)
    for ax, t in zip(axes, TARGETS):
        style(ax)
        for k, f in enumerate(fams):
            s = trials[(trials.family == f) & (trials.target == t)].val_skill * 100
            if s.empty:
                continue
            y = len(fams) - 1 - k + rng.uniform(-0.18, 0.18, len(s))
            ax.scatter(s.clip(lower=-40), y, s=16, color=GRAY, alpha=0.7, lw=0)
            ax.scatter([s.max()], [len(fams) - 1 - k], s=70, color=ORANGE, edgecolor=SURFACE, lw=1.5, zorder=3)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(range(len(fams))[::-1], [FAMILY_LABEL[f] for f in fams], color=INK)
        ax.set_title(TARGET_LABEL[t], loc="left", fontsize=11, color=INK)
        ax.set_xlabel("% better than the normal on VALIDATION seasons (clipped at -40%)", fontsize=8.5, color=INK2)
    top = title(fig, "Fine-tuning: every setting we tried",
          "Each grey dot is one combination of settings, scored on the validation seasons. Orange = the setting we kept "
          "and then graded on the test seasons.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "08_fine_tuning_search.png")


def chart_forecast(fc, best_family, final):
    s = fc.sort_values("pct_of_normal_peak_swe")
    h = 0.3 * len(s) + 2.2
    fig, ax = new_fig(9.5, h)
    style(ax)
    v = s.pct_of_normal_peak_swe - 100
    ax.barh(s.label, v, color=[BLUE if x >= 0 else RED for x in v], height=0.65, edgecolor=SURFACE, lw=1.2,
            left=100)
    ax.axvline(100, color=INK2, lw=1)
    for yi, x in enumerate(s.pct_of_normal_peak_swe):
        ax.text(x + (1 if x >= 100 else -1), yi, f"{x:.0f}%", va="center", ha="left" if x >= 100 else "right",
                fontsize=7.5, color=INK2)
    lo = min(40, s.pct_of_normal_peak_swe.min() - 10)
    ax.set_xlim(lo, max(130, s.pct_of_normal_peak_swe.max() + 10))
    ax.set_xlabel("Forecast peak snowpack, % of the spot's normal (100% = normal year)", fontsize=9, color=INK2)
    ax.tick_params(axis="y", labelsize=8)
    sk = final[final.family == best_family].set_index("target").skill
    top = title(fig, "Experimental forecast for winter 2026-27",
                f"{FAMILY_LABEL[best_family]} (chosen by validation), retrained on all seasons; one SNOTEL station per "
                f"resort. Inputs: 2025-26 conditions + climate indices through Oct 2026 (strong El Nino). On the test "
                f"seasons this model was {sk['peak_swe_in']:+.0%} vs. just guessing normal, so treat this as a "
                f"lean, not a promise. Blue = above normal, red = below.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "09_forecast_2026_27.png")


def chart_proxy(lv):
    fig, axes = new_fig(11, 4.6, ncols=2)
    pairs = [("peak_swe_in", "season_snowfall_in", "Peak snowpack at Grizzly Peak station (in)",
              "Loveland total snowfall (in)"),
             ("snow_days", "season_length", "Days with snow on the ground at the station",
              "Loveland season length (days open)")]
    for ax, (a, b, xl, yl) in zip(axes, pairs):
        style(ax, grid_axis="both")
        ax.scatter(lv[a], lv[b], s=26, color=BLUE, edgecolor=SURFACE, lw=0.8)
        r = lv[a].corr(lv[b])
        ax.set_title(f"r = {r:.2f}  ({len(lv)} seasons)", loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel(xl, fontsize=9, color=INK2)
        ax.set_ylabel(yl, fontsize=9, color=INK2)
    top = title(fig, "Is SNOTEL a fair stand-in for a resort's season?",
          "Loveland's own records vs. the SNOTEL station 6 km away. r = 1 would be a perfect match; r = 0 no relationship.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "10_snotel_vs_resort_records.png")


# =============================================================================== main
def main(quick: bool):
    OUT.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(exist_ok=True)
    t0 = time.time()
    df = load()
    log("# PowderCast forecast experiment log")
    log("")
    log(f"Compute: neural networks on {torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'}; "
        "random forest on all CPU cores.")
    log(f"Generated by `src/models/forecast_experiment.py`{' (QUICK MODE)' if quick else ''} on "
        f"{pd.Timestamp.now():%Y-%m-%d %H:%M}.")
    log("")
    log("## Data")
    log(f"- {len(df):,} station-seasons from {df.station.nunique()} SNOTEL stations "
        f"({df[df.nearest_resort.fillna('') != ''].station.nunique()} within 40 km of a resort in our resort dataset).")
    for sp in ["train", "val", "test"]:
        g = df[df.split == sp]
        log(f"- **{sp}**: {len(g):,} rows, seasons {g.season.min()} .. {g.season.max()} ({g.season.nunique()} seasons)")
    log(f"- Features ({len(ALL)}): location+normal {BASICS}; last year {LAST_YEAR}; climate {CLIMATE}.")
    log("- Station normals are computed only from the seasons the model is allowed to see (train when tuning, "
        "train+val for the final test).")
    log("")

    tune_df = df[df.split != "test"]
    folds = make_folds(df)
    va_all = pd.concat([ev for _, ev in folds], ignore_index=True)  # all validation rows, with fold-specific normals
    final_df = with_normals(df, df.split.isin(["train", "val"]))
    trva, te = final_df[final_df.split.isin(["train", "val"])], final_df[final_df.split == "test"].reset_index(drop=True)
    max_ep = 60 if quick else 300

    # ---------------------------------------------------------------- tuning: sklearn
    log("## Fine-tuning with rolling validation")
    log("Every setting is scored on 4 validation blocks (" + ", ".join(f"{a - 1}-{b}" for a, b in VAL_FOLDS)
        + "). Each block is predicted by a model trained ONLY on seasons before it, and the station normals are "
          "recomputed from those earlier seasons too. Scores are pooled over all 16 validation seasons. "
          "(Run 1 used a single 7-season block, which picked models that failed on test - see "
          "results/forecast_run1_single_validation/.)")
    trials = []
    grids = {k: (v[:: max(1, len(v) // 4)] if quick else v) for k, v in SK_GRIDS.items()}
    for fam, g in grids.items():
        for t in TARGETS:
            for cfg in g:
                p = cv_sk(fam, cfg, t, folds, ALL)
                m = metrics(va_all[t], p, va_all[f"normal_{t}"])
                trials.append({"family": fam, "target": t, "config": json.dumps(cfg), "val_skill": m["skill"],
                               "val_MAE": m["MAE"], "val_R2": m["R2"],
                               "fold_skills": json.dumps(fold_skills(va_all, p, t))})
        best = pd.DataFrame(trials).query("family == @fam").groupby("target").val_skill.max()
        log(f"- {FAMILY_LABEL[fam]}: {len(g)} settings x 2 targets x 4 folds; best val skill "
            + ", ".join(f"{t} {best[t]:+.1%}" for t in TARGETS) + f"  [{time.time() - t0:.0f}s]")

    # ---------------------------------------------------------------- tuning: neural network
    n_trials = 6 if quick else 60
    nn_best, nn_best_score, nn_best_hist = None, -np.inf, None
    for i, cfg in enumerate(nn_search_space(n_trials)):
        p, ep, hist = cv_nn(cfg, folds, ALL, max_ep)
        sk = {t: metrics(va_all[t], p[:, k], va_all[f"normal_{t}"]) for k, t in enumerate(TARGETS)}
        mean_skill = np.mean([sk[t]["skill"] for t in TARGETS])
        c = dict(cfg, best_epoch=ep)
        for k, t in enumerate(TARGETS):
            trials.append({"family": "nn", "target": t, "config": json.dumps(c), "val_skill": sk[t]["skill"],
                           "val_MAE": sk[t]["MAE"], "val_R2": sk[t]["R2"],
                           "fold_skills": json.dumps(fold_skills(va_all, p[:, k], t))})
        if mean_skill > nn_best_score:
            nn_best, nn_best_score, nn_best_hist = c, mean_skill, hist
        print(f"  nn trial {i + 1}/{n_trials}: mean val skill {mean_skill:+.3f} (best {nn_best_score:+.3f})", flush=True)
    log(f"- Neural network: {n_trials} random-search trials x 4 folds (joint 2-output network, early stopping on "
        f"validation loss with patience 25; final epoch count = median best epoch over folds); best mean val skill "
        f"{nn_best_score:+.1%}  [{time.time() - t0:.0f}s]")
    trials = pd.DataFrame(trials)
    trials.to_csv(OUT / "tuning_trials.csv", index=False)

    best_cfg, val_best = {}, {}
    for fam in ["linear", "ridge", "rf", "gbm"]:
        for t in TARGETS:
            row = trials[(trials.family == fam) & (trials.target == t)].sort_values("val_skill").iloc[-1]
            best_cfg[(fam, t)] = json.loads(row.config)
            val_best[(fam, t)] = row.val_skill
    nn_rows = trials[(trials.family == "nn") & (trials.config == json.dumps(nn_best))].set_index("target")
    for t in TARGETS:
        val_best[("nn", t)] = nn_rows.loc[t, "val_skill"]
    log("")
    log("### Chosen settings (by pooled validation skill)")
    log("| Model | Target | Val skill | Settings |")
    log("|---|---|---|---|")
    for (fam, t), c in best_cfg.items():
        log(f"| {FAMILY_LABEL[fam]} | {t} | {val_best[(fam, t)]:+.1%} | `{json.dumps(c)}` |")
    log(f"| Neural network | both (one network) | {val_best[('nn', TARGETS[0])]:+.1%} / "
        f"{val_best[('nn', TARGETS[1])]:+.1%} | `{json.dumps(nn_best)}` |")
    log("")
    fams = ["linear", "ridge", "rf", "gbm", "nn"]
    best_family = max(fams, key=lambda f: np.mean([val_best[(f, t)] for t in TARGETS]))
    log(f"**Model chosen for the forecast (best mean VALIDATION skill, decided before looking at test): "
        f"{FAMILY_LABEL[best_family]}.**")
    log("")

    # ---------------------------------------------------------------- final test evaluation
    log("## Final test (refit on train+validation 1982-2018, graded once on the test seasons)")
    seeds = [SEED + k for k in range(2 if quick else 5)]
    test_preds, predictors, rows = {}, {}, []
    for t in TARGETS:
        test_preds[("normal", t)] = te[f"normal_{t}"].to_numpy()
        test_preds[("persistence", t)] = te[f"prev_{t}"].to_numpy()
        test_preds[("recent5", t)] = te[f"recent5_{t}"].fillna(te[f"normal_{t}"]).to_numpy()
    for fam in ["linear", "ridge", "rf", "gbm"]:
        for t in TARGETS:
            p, pred_fn = sk_fit_predict(fam, best_cfg[(fam, t)], t, trva, te, ALL)
            test_preds[(fam, t)], predictors[(fam, t)] = p, pred_fn
    nn_cfg = {k: v for k, v in nn_best.items() if k != "best_epoch"}
    nn_ens = nn_final(nn_cfg, nn_best["best_epoch"], trva, ALL, seeds)
    pnn = nn_ens.predict_all(te)
    for k, t in enumerate(TARGETS):
        test_preds[("nn", t)] = pnn[:, k]
        predictors[("nn", t)] = (lambda d, k=k: nn_ens.predict_all(d)[:, k])
    for (fam, t), p in test_preds.items():
        m = metrics(te[t], p, te[f"normal_{t}"])
        lo, hi = season_bootstrap(te, p, t)
        rows.append({"family": fam, "model": FAMILY_LABEL[fam], "target": t, **m, "ci_low": lo, "ci_high": hi,
                     "val_skill": val_best.get((fam, t), np.nan)})
    final = pd.DataFrame(rows)
    final.to_csv(OUT / "final_test_metrics.csv", index=False)
    log("| Model | Target | Val skill | **Test skill vs normal** | Test 95% CI (season bootstrap) | MAE | RMSE | R2 |")
    log("|---|---|---|---|---|---|---|---|")
    for _, r in final.iterrows():
        vs = "" if np.isnan(r.val_skill) else f"{r.val_skill:+.1%}"
        log(f"| {r.model} | {r.target} | {vs} | **{r.skill:+.1%}** | [{r.ci_low:+.1%}, {r.ci_high:+.1%}] | "
            f"{r.MAE:.2f} | {r.RMSE:.2f} | {r.R2:.3f} |")
    log("")
    test_rank = final[final.family.isin(fams)].groupby("family").skill.mean().sort_values(ascending=False)
    log("For reference only (NOT used to choose anything): ranking by mean test skill = "
        + ", ".join(f"{FAMILY_LABEL[f]} {s:+.1%}" for f, s in test_rank.items()) + ".")
    log("")

    # resort-adjacent subset
    near = te.nearest_resort.fillna("") != ""
    log(f"### Test results at the {te[near].station.nunique()} stations next to ski resorts ({near.sum()} rows)")
    log("| Model | Target | Skill vs normal | MAE |")
    log("|---|---|---|---|")
    for (fam, t), p in test_preds.items():
        m = metrics(te.loc[near, t], p[near.to_numpy()], te.loc[near, f"normal_{t}"])
        log(f"| {FAMILY_LABEL[fam]} | {t} | {m['skill']:+.1%} | {m['MAE']:.2f} |")
    log("")

    # ---------------------------------------------------------------- ablation
    log("## What information helps? (feature-group ablation)")
    log("Each model keeps its tuned settings; only the inputs change. Val = pooled rolling validation; "
        "Test = refit on 1982-2018.")
    abl = []
    for fs_name, feats in FEATURE_SETS.items():
        for fam in ["ridge", "gbm"]:
            for t in TARGETS:
                cfg = best_cfg[(fam, t)]
                pv = cv_sk(fam, cfg, t, folds, feats)
                pt, _ = sk_fit_predict(fam, cfg, t, trva, te, feats)
                abl.append({"feature_set": fs_name, "family": fam, "target": t,
                            "val_skill": metrics(va_all[t], pv, va_all[f"normal_{t}"])["skill"],
                            "test_skill": metrics(te[t], pt, te[f"normal_{t}"])["skill"],
                            "test_ci": season_bootstrap(te, pt, t).round(3).tolist()})
        pv, ep, _ = cv_nn(nn_cfg, folds, feats, max_ep)
        pt = nn_final(nn_cfg, ep, trva, feats, seeds[:3]).predict_all(te)
        for k, t in enumerate(TARGETS):
            abl.append({"feature_set": fs_name, "family": "nn", "target": t,
                        "val_skill": metrics(va_all[t], pv[:, k], va_all[f"normal_{t}"])["skill"],
                        "test_skill": metrics(te[t], pt[:, k], te[f"normal_{t}"])["skill"],
                        "test_ci": season_bootstrap(te, pt[:, k], t).round(3).tolist()})
    abl = pd.DataFrame(abl)
    abl.to_csv(OUT / "ablation.csv", index=False)
    log("| Inputs | Model | Target | Val skill | Test skill | Test 95% CI |")
    log("|---|---|---|---|---|---|")
    for _, r in abl.iterrows():
        log(f"| {r.feature_set} | {FAMILY_LABEL[r.family]} | {r.target} | {r.val_skill:+.1%} | {r.test_skill:+.1%} | "
            f"[{r.test_ci[0]:+.1%}, {r.test_ci[1]:+.1%}] |")
    log("")

    # does climate add anything beyond last year? paired season bootstrap of the difference
    log(f"### Do the 5 climate indices add skill on top of last year's season? ({FAMILY_LABEL[best_family]}, test, "
        "paired season bootstrap)")
    for t in TARGETS:
        if best_family == "nn":
            k = TARGETS.index(t)
            _, ep, _ = cv_nn(nn_cfg, folds, BASICS + LAST_YEAR, max_ep)
            p_without = nn_final(nn_cfg, ep, trva, BASICS + LAST_YEAR, seeds[:3]).predict_all(te)[:, k]
        else:
            p_without, _ = sk_fit_predict(best_family, best_cfg[(best_family, t)], t, trva, te, BASICS + LAST_YEAR)
        p_with = test_preds[(best_family, t)]
        rng = np.random.default_rng(SEED)
        e_w, e_wo, e_n = ((te[t] - p_with) ** 2), ((te[t] - p_without) ** 2), ((te[t] - te[f"normal_{t}"]) ** 2)
        g = pd.DataFrame({"s": te.season, "w": e_w, "wo": e_wo, "n": e_n}).groupby("s").sum()
        idx = rng.integers(0, len(g), size=(2000, len(g)))
        diff = (g.wo.to_numpy()[idx].sum(1) - g.w.to_numpy()[idx].sum(1)) / g.n.to_numpy()[idx].sum(1)
        point = (g.wo.sum() - g.w.sum()) / g.n.sum()
        log(f"- {t}: adding climate changes skill by {point:+.1%} (95% CI [{np.percentile(diff, 2.5):+.1%}, "
            f"{np.percentile(diff, 97.5):+.1%}]); share of resamples where climate helped: {(diff > 0).mean():.0%}")
    log("")

    # ---------------------------------------------------------------- grouped permutation importance
    # Shuffle a whole GROUP of inputs at once. For climate we hand each test season another test season's
    # climate ("the wrong year's climate"), the honest way to scramble an input that is fixed per season.
    rng = np.random.default_rng(SEED)
    seasons = te.season.unique()
    clim_by_season = te.groupby("season")[CLIMATE].first()
    imp = []
    for t in TARGETS:
        f = predictors[(best_family, t)]
        base = metrics(te[t], f(te), te[f"normal_{t}"])["skill"]
        for gname, cols in INPUT_GROUPS.items():
            drops = []
            for _ in range(10):
                d = te.copy()
                if gname == "Climate indices":
                    perm = dict(zip(seasons, rng.permutation(seasons)))
                    d[CLIMATE] = clim_by_season.loc[d.season.map(perm)].to_numpy()
                else:
                    d[cols] = te[cols].to_numpy()[rng.permutation(len(d))]
                drops.append(base - metrics(te[t], f(d), te[f"normal_{t}"])["skill"])
            imp.append({"target": t, "group": gname, "drop": float(np.mean(drops)), "drop_sd": float(np.std(drops))})
    imp = pd.DataFrame(imp)
    imp.to_csv(OUT / "feature_importance.csv", index=False)
    log(f"## What the {FAMILY_LABEL[best_family].lower()} relies on (grouped permutation importance on test)")
    log("Skill lost (percentage points) when a group of inputs is scrambled; larger = relied on more.")
    for t in TARGETS:
        s_ = imp[imp.target == t].sort_values("drop", ascending=False)
        log(f"- {t}: " + ", ".join(f"{r.group} {r['drop'] * 100:+.1f}" for _, r in s_.iterrows()))
    log("")

    # ---------------------------------------------------------------- SNOTEL vs resort records
    resorts = pd.read_csv(RESORT_DATA)
    lv = resorts[resorts.resort == "Loveland"][["season", "season_snowfall_in", "season_length"]]
    lv_st = pd.Series([1], index=["505:CO:SNTL"])  # Grizzly Peak SNOTEL, 6 km from Loveland
    if len(lv_st):
        lv = lv.merge(df[df.station == lv_st.index[0]][["season", "peak_swe_in", "snow_days"]], on="season")
        log("## Sanity check: SNOTEL vs. Loveland's own records")
        log(f"- {len(lv)} overlapping seasons. Corr(station peak SWE, Loveland snowfall) = "
            f"{lv.peak_swe_in.corr(lv.season_snowfall_in):.2f}; corr(station snow days, Loveland season length) = "
            f"{lv.snow_days.corr(lv.season_length):.2f}.")
        log("")

    # ---------------------------------------------------------------- 2026-27 forecast
    full = with_normals(df, df.wy <= TEST_WY[1])
    raw = pd.read_csv(DATA)
    last = raw[raw.wy == TEST_WY[1]].dropna(subset=TARGETS).set_index("station")
    fc = full.sort_values("wy").groupby("station").tail(1).set_index("station").copy()
    fc = fc[fc.index.isin(last.index)]
    lag_src = {"prev_peak_swe_in": "peak_swe_in", "prev_snow_days": "snow_days", "prev_melt_out_day": "melt_out_day",
               "prev_peak_day": "peak_day", "prev_precip_oct_apr_in": "precip_oct_apr_in",
               "prev_precip_may_sep_in": "precip_may_sep_in"}
    for dst, src in lag_src.items():
        fc[dst] = last.loc[fc.index, src]
    for t in TARGETS:
        for n in (5, 10):
            recent = raw[raw.wy.between(TEST_WY[1] - n + 1, TEST_WY[1])].groupby("station")[t].mean()
            fc[f"recent{n}_{t}"] = recent.reindex(fc.index)
    sys_path = ROOT / "src" / "data_parsing"
    import sys

    sys.path.insert(0, str(sys_path))
    from build_snotel_dataset import climate_features  # noqa: E402

    clim = climate_features().loc[FORECAST_WY - 1]
    for c in CLIMATE:
        fc[c] = clim[c]
    fc = fc.reset_index()
    log(f"## Experimental forecast for {FORECAST_WY - 1}-{str(FORECAST_WY)[2:]}")
    log("Climate inputs (calendar 2026): " + ", ".join(f"{c}={clim[c]:+.2f}" for c in CLIMATE))
    if best_family == "nn":
        ens_all = nn_final(nn_cfg, nn_best["best_epoch"], full, ALL, seeds)
        pf = ens_all.predict_all(fc)
        fc["fc_peak_swe_in"], fc["fc_snow_days"] = pf[:, 0], pf[:, 1]
    else:
        for t in TARGETS:
            _, fn = sk_fit_predict(best_family, best_cfg[(best_family, t)], t, full, full.head(1), ALL)
            fc[f"fc_{t}"] = fn(fc)
    fc["pct_of_normal_peak_swe"] = 100 * fc.fc_peak_swe_in / fc.normal_peak_swe_in
    fc["snow_days_vs_normal"] = fc.fc_snow_days - fc.normal_snow_days
    out_fc = fc[fc.nearest_resort.fillna("") != ""].copy()
    out_fc["label"] = out_fc.nearest_resort.str.replace(" Ski Resort", "").str.replace(" Mountain Resort", "") \
        .str.replace(" Resort", "").str.replace(" Ski Area", "") + " (" + out_fc.station_name + " station)"
    out_fc = out_fc.sort_values("nearest_resort_km").drop_duplicates("nearest_resort")
    out_fc[["nearest_resort", "station", "station_name", "normal_peak_swe_in", "fc_peak_swe_in",
            "pct_of_normal_peak_swe", "normal_snow_days", "fc_snow_days", "snow_days_vs_normal"]] \
        .round(2).to_csv(OUT / "forecast_2026_27.csv", index=False)
    log(f"- Median forecast across resort stations: {out_fc.pct_of_normal_peak_swe.median():.0f}% of normal peak "
        f"snowpack, {out_fc.snow_days_vs_normal.median():+.0f} snow days vs normal. Full table: forecast_2026_27.csv")
    log("")

    map_corr = station_oni_corr(final_df)
    map_corr.round(3).to_csv(OUT / "station_el_nino_correlation.csv", index=False)
    log("## Where El Nino matters (descriptive, all seasons)")
    log(f"- Station correlation between Aug-Oct ONI and peak-snowpack anomaly: median {map_corr.r.median():+.2f}, "
        f"range {map_corr.r.min():+.2f} to {map_corr.r.max():+.2f}. "
        f"Stations south of 40N: median {map_corr[map_corr.lat < 40].r.median():+.2f}; "
        f"north of 45N: median {map_corr[map_corr.lat > 45].r.median():+.2f}.")
    log("")
    final_df = final_df.copy()
    final_df["pred_peak"] = np.nan
    final_df.loc[final_df.split == "test", "pred_peak"] = test_preds[(best_family, "peak_swe_in")]
    bundle = {"df": df, "final": final, "abl": abl, "map_corr": map_corr, "te": te, "best_family": best_family,
              "test_preds_best": {t: test_preds[(best_family, t)] for t in TARGETS}, "final_df": final_df,
              "imp": imp, "nn_best_hist": nn_best_hist, "nn_best": nn_best, "trials": trials, "out_fc": out_fc,
              "lv": lv if len(lv_st) else None}
    with open(OUT / "chart_data.pkl", "wb") as fh:
        pickle.dump(bundle, fh)
    render_charts(bundle)

    pd.DataFrame({"station": te.station, "season": te.season, "nearest_resort": te.nearest_resort,
                  **{f"actual_{t}": te[t] for t in TARGETS}, **{f"normal_{t}": te[f"normal_{t}"] for t in TARGETS},
                  **{f"pred_{f}_{t}": test_preds[(f, t)] for (f, t) in test_preds}}) \
        .round(3).to_csv(OUT / "test_predictions.csv", index=False)
    log("## Files")
    log("- `tuning_trials.csv` every setting tried and its validation score")
    log("- `final_test_metrics.csv`, `ablation.csv`, `feature_importance.csv`, `test_predictions.csv`, "
        "`forecast_2026_27.csv`")
    log("- `charts/` all figures")
    log(f"\nTotal runtime: {(time.time() - t0) / 60:.1f} min")
    (OUT / "experiment_log.md").write_text("\n".join(LOG), encoding="utf-8")


def render_charts(b):
    CHARTS.mkdir(parents=True, exist_ok=True)
    chart_split(b["df"])
    chart_leaderboard(b["final"])
    chart_ablation(b["abl"])
    chart_map(b["map_corr"])
    chart_pred_vs_actual(b["te"], b["test_preds_best"], b["best_family"])
    chart_timelines(b["final_df"], "pred_peak", b["best_family"])
    chart_importance(b["imp"], b["best_family"])
    chart_nn_curves(b["nn_best_hist"], b["nn_best"])
    chart_tuning(b["trials"])
    chart_forecast(b["out_fc"], b["best_family"], b["final"])
    chart_val_vs_test(b["final"])
    if b["lv"] is not None:
        chart_proxy(b["lv"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny grids for a smoke test")
    ap.add_argument("--charts-only", action="store_true", help="redraw charts from the last run (no training)")
    args = ap.parse_args()
    if args.charts_only:
        with open(OUT / "chart_data.pkl", "rb") as fh:
            render_charts(pickle.load(fh))
    else:
        main(args.quick)
        if not args.quick:
            import save_models  # saves the tuned models to PowderCast/models/

            save_models.main()
