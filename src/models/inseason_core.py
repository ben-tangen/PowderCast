"""Shared pieces for the in-season (month-to-month) forecasting experiment: data loading, features,
the NRCS-style per-station regression baseline, and model wrappers that can be saved and re-loaded.

Kept separate from inseason_experiment.py so saved models unpickle from any script (`import inseason_core`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "snotel_inseason.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

ISSUES = ["Nov 1", "Dec 1", "Jan 1", "Feb 1", "Mar 1", "Apr 1"]
# which issue dates make sense for each target (April 1 SWE is already known on April 1)
TARGET_ISSUES = {
    "swe_apr1_in": ["Nov 1", "Dec 1", "Jan 1", "Feb 1", "Mar 1"],
    "peak_swe_in": ISSUES,
    "melt_out_day": ISSUES,
}
TARGETS = list(TARGET_ISSUES)
TARGET_LABEL = {"swe_apr1_in": "April 1 snowpack", "peak_swe_in": "Peak snowpack",
                "melt_out_day": "Melt-out date (end of season)"}
TARGET_UNIT = {"swe_apr1_in": "in of water", "peak_swe_in": "in of water", "melt_out_day": "days"}
LIMITS = {"swe_apr1_in": (0, None), "peak_swe_in": (0, None), "melt_out_day": (0, 366)}

TRAIN_WY = (1982, 2002)
VAL_FOLDS = [(2003, 2006), (2007, 2010), (2011, 2014), (2015, 2018)]
TEST_WY = (2019, 2026)

LOCATION = ["latitude", "longitude", "elevation_ft", "issue_day",
            "normal_swe_apr1_in", "normal_peak_swe_in", "normal_melt_out_day",
            "normal_swe_now_in", "normal_precip_to_date_in"]
SNOW_NOW = ["swe_now_in", "swe_15d_ago_in", "swe_30d_ago_in", "swe_max_to_date_in", "snow_days_to_date",
            "started_day", "swe_anom_in", "swe_pct"]
PRECIP_NOW = ["precip_to_date_in", "precip_last30_in", "precip_anom_in", "precip_pct"]
CLIMATE = ["oni_aug_oct", "pdo_aug_oct", "pna_aug_oct", "ao_aug_oct", "nao_aug_oct",
           "oni_latest", "pdo_latest", "pna_latest", "ao_latest", "nao_latest"]
ALL = LOCATION + SNOW_NOW + PRECIP_NOW + CLIMATE
NO_CLIMATE = LOCATION + SNOW_NOW + PRECIP_NOW
INPUT_GROUPS = {"Location & normals": LOCATION, "Snowpack so far": SNOW_NOW,
                "Precipitation so far": PRECIP_NOW, "Climate indices": CLIMATE}


# ============================================================================ data
def load() -> pd.DataFrame:
    df = pd.read_csv(DATA).dropna(subset=TARGETS)
    df = df[df.wy.between(TRAIN_WY[0], TEST_WY[1])]
    n_train = df[df.wy.between(*TRAIN_WY) & (df.issue == "Feb 1")].groupby("station").size()
    df = df[df.station.isin(n_train[n_train >= 15].index)].reset_index(drop=True)
    df["split"] = np.select([df.wy <= TRAIN_WY[1], df.wy <= VAL_FOLDS[-1][1]], ["train", "val"], "test")
    df["issue_ord"] = df.issue.map({k: i for i, k in enumerate(ISSUES)})
    return df


def with_normals(df: pd.DataFrame, fit_mask) -> pd.DataFrame:
    """Normals from the seasons in fit_mask only: target normals per station, issue-date normals per
    (station, issue). Then derive anomaly and %-of-normal features."""
    fit = df[fit_mask]
    tn = fit.drop_duplicates(["station", "wy"]).groupby("station")[TARGETS].mean().add_prefix("normal_")
    inorm = fit.groupby(["station", "issue"])[["swe_now_in", "precip_to_date_in"]].mean().add_prefix("normal_")
    out = df.drop(columns=[c for c in list(tn.columns) + list(inorm.columns) if c in df], errors="ignore")
    out = out.merge(tn, left_on="station", right_index=True, how="left")
    out = out.merge(inorm, left_on=["station", "issue"], right_index=True, how="left")
    out["swe_anom_in"] = out.swe_now_in - out.normal_swe_now_in
    out["precip_anom_in"] = out.precip_to_date_in - out.normal_precip_to_date_in
    out["swe_pct"] = out.swe_now_in / np.maximum(out.normal_swe_now_in, 0.5)
    out["precip_pct"] = out.precip_to_date_in / np.maximum(out.normal_precip_to_date_in, 0.5)
    return out


def physical(p, target):
    lo, hi = LIMITS[target]
    return np.clip(p, lo, hi)


def metrics(y, p, normal) -> dict:
    y, p, normal = np.asarray(y, float), np.asarray(p, float), np.asarray(normal, float)
    mse_m, mse_n = mean_squared_error(y, p), mean_squared_error(y, normal)
    return {"skill": 1 - mse_m / mse_n, "MAE": mean_absolute_error(y, p), "RMSE": mse_m ** 0.5,
            "R2": r2_score(y, p)}


def season_bootstrap(seasons, y, p, normal, n=2000, seed=SEED):
    """95% range of skill, resampling whole seasons (all stations in a season share the weather)."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"s": np.asarray(seasons), "m": (np.asarray(y) - np.asarray(p)) ** 2,
                      "n": (np.asarray(y) - np.asarray(normal)) ** 2}).groupby("s").sum()
    idx = rng.integers(0, len(g), size=(n, len(g)))
    sk = 1 - g.m.to_numpy()[idx].sum(1) / g.n.to_numpy()[idx].sum(1)
    return np.percentile(sk, [2.5, 97.5])


# ============================================================================ baselines
def percent_of_normal(d, target):
    """'Snowpack so far, as % of normal, will persist': normal target x SWE % of normal (SWE targets only)."""
    return physical(d[f"normal_{target}"] * np.clip(d.swe_pct, 0, 3), target)


class StationRegression:
    """NRCS-style forecast: for each station and issue date, ordinary least squares
    target ~ SWE now + precipitation to date, fitted on that station's own past seasons.
    Falls back to the station normal when a station has fewer than 10 usable seasons."""

    def __init__(self, target):
        self.target = target

    def fit(self, fit_df):
        self.coef_ = {}
        cols = ["swe_now_in", "precip_to_date_in"]
        for (st, iss), g in fit_df.dropna(subset=cols + [self.target]).groupby(["station", "issue"]):
            if len(g) < 10:
                continue
            X = np.column_stack([np.ones(len(g)), g[cols].to_numpy()])
            self.coef_[(st, iss)] = np.linalg.lstsq(X, g[self.target].to_numpy(), rcond=None)[0]
        return self

    def predict(self, d):
        coefs = pd.DataFrame.from_dict(self.coef_, orient="index", columns=["c0", "c1", "c2"])
        coefs.index = pd.MultiIndex.from_tuples(coefs.index, names=["station", "issue"])
        c = d[["station", "issue"]].merge(coefs, left_on=["station", "issue"], right_index=True, how="left")
        pred = c.c0.to_numpy() + c.c1.to_numpy() * d.swe_now_in.to_numpy() + c.c2.to_numpy() * d.precip_to_date_in.to_numpy()
        out = np.where(np.isnan(pred), d[f"normal_{self.target}"].to_numpy(dtype=float), pred)
        return physical(out, self.target)


def add_station_regression_features(fit_df, eval_df, n_blocks=5):
    """Adds `nrcs_<target>_anom`: the NRCS-style station-regression forecast (as an anomaly from normal), used as
    an input to the hybrid ML models. On the fitting rows it is computed OUT-OF-FOLD (each block of seasons is
    predicted by a regression fitted on the other blocks), so the ML model never sees an in-sample, too-good value."""
    fit_df, eval_df = fit_df.copy(), eval_df.copy()
    block = fit_df.wy % n_blocks
    for t in TARGETS:
        col = f"nrcs_{t}_anom"
        fit_df[col] = np.nan
        for b in range(n_blocks):
            m = (block == b).to_numpy()
            reg = StationRegression(t).fit(fit_df[~m])
            fit_df.loc[m, col] = reg.predict(fit_df[m]) - fit_df.loc[m, f"normal_{t}"]
        eval_df[col] = StationRegression(t).fit(fit_df).predict(eval_df) - eval_df[f"normal_{t}"]
    return fit_df, eval_df


STACK = [f"nrcs_{t}_anom" for t in TARGETS]


# ============================================================================ pooled ML models
class ClipToTrainingRange(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.nanmin(X, 0), np.nanmax(X, 0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


class IssueInteractions(BaseEstimator, TransformerMixin):
    """For Ridge: lets the weight on 'snowpack/precip anomaly so far' differ by issue date
    (a December anomaly says less about April than a March anomaly)."""

    COLS = ["swe_anom_in", "precip_anom_in", "swe_pct", "precip_pct"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.COLS:
            for i, (lo, hi) in enumerate(_ISSUE_DAY_BINS):
                X[f"{c}@{i}"] = X[c].where((X.issue_day >= lo) & (X.issue_day < hi), 0.0)
        return X


# day-of-season ranges for each issue date (Oct 1 = 0): Nov 1 = 31, Dec 1 = 61, Jan 1 = 92, Feb 1 = 123,
# Mar 1 = 151/152, Apr 1 = 182/183
_ISSUE_DAY_BINS = [(25, 45), (55, 75), (85, 105), (115, 135), (145, 165), (175, 195)]


class SkModel:
    """Pooled Ridge or gradient-boosting model for one target; predicts the anomaly from the station normal."""

    def __init__(self, family, cfg, target, features):
        self.family, self.cfg, self.target = family, cfg, target
        self.features = [f for f in features if cfg.get("climate", True) or f not in CLIMATE]
        if cfg.get("stack"):
            self.features = self.features + [f"nrcs_{target}_anom"]

    def _pipe(self):
        if self.family == "ridge":
            steps = [IssueInteractions()] if self.cfg.get("by_issue", True) else []
            return make_pipeline(*steps, SimpleImputer(strategy="median"), ClipToTrainingRange(), StandardScaler(),
                                 Ridge(alpha=self.cfg["alpha"]))
        reg = HistGradientBoostingRegressor(learning_rate=self.cfg["learning_rate"],
                                            max_leaf_nodes=self.cfg["max_leaf_nodes"],
                                            min_samples_leaf=self.cfg["min_samples_leaf"],
                                            max_iter=self.cfg["max_iter"], l2_regularization=1.0,
                                            early_stopping=False, random_state=SEED)
        return make_pipeline(SimpleImputer(strategy="median"), ClipToTrainingRange(), reg)

    def fit(self, fit_df):
        d = fit_df[fit_df.issue.isin(TARGET_ISSUES[self.target])]
        self.pipe_ = self._pipe().fit(d[self.features], d[self.target] - d[f"normal_{self.target}"])
        return self

    def predict(self, d):
        return physical(self.pipe_.predict(d[self.features]) + d[f"normal_{self.target}"].to_numpy(), self.target)


class Net(torch.nn.Module):
    def __init__(self, n_in, n_out, layers, width, dropout):
        super().__init__()
        mods, prev = [], n_in
        for _ in range(layers):
            mods += [torch.nn.Linear(prev, width), torch.nn.SiLU(), torch.nn.Dropout(dropout)]
            prev = width
        mods.append(torch.nn.Linear(prev, n_out))
        self.body = torch.nn.Sequential(*mods)

    def forward(self, x):
        return self.body(x)


class NNModel:
    """One network predicts all three targets' anomalies at once. Rows where a target doesn't apply
    (April 1 SWE from an April 1 issue date) are masked out of the loss."""

    def __init__(self, cfg, features, seed=SEED):
        self.cfg, self.seed = cfg, seed
        self.features = [f for f in features if cfg.get("climate", True) or f not in CLIMATE]
        if cfg.get("stack"):
            self.features = self.features + STACK

    def _xy(self, d):
        X = torch.tensor(self.prep.transform(d[self.features]), dtype=torch.float32, device=DEVICE)
        Y = np.column_stack([d[t] - d[f"normal_{t}"] for t in TARGETS]).astype(float)
        M = np.column_stack([d.issue.isin(TARGET_ISSUES[t]) for t in TARGETS]).astype(float)
        Y = (Y - self.ymu) / self.ysd
        return (X, torch.tensor(np.nan_to_num(Y), dtype=torch.float32, device=DEVICE),
                torch.tensor(M, dtype=torch.float32, device=DEVICE))

    def fit(self, fit_df, val_df=None, epochs=None, max_epochs=80, patience=8):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.prep = make_pipeline(SimpleImputer(strategy="median"), ClipToTrainingRange(), StandardScaler())
        self.prep.fit(fit_df[self.features])
        Yraw = np.column_stack([fit_df[t] - fit_df[f"normal_{t}"] for t in TARGETS]).astype(float)
        self.ymu, self.ysd = np.nanmean(Yraw, 0), np.nanstd(Yraw, 0)
        X, Y, M = self._xy(fit_df)
        if val_df is not None:
            Xv, Yv, Mv = self._xy(val_df)
        c = self.cfg
        self.net = Net(X.shape[1], len(TARGETS), c["layers"], c["width"], c["dropout"]).to(DEVICE)
        opt = torch.optim.AdamW(self.net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])

        def loss_fn(pred, y, m):
            return (((pred - y) ** 2) * m).sum() / m.sum()

        self.history = {"train": [], "val": []}
        best, best_state, best_epoch, bad = np.inf, None, 0, 0
        for ep in range(1, (epochs or max_epochs) + 1):
            self.net.train()
            perm = torch.tensor(rng.permutation(len(X)), device=DEVICE)
            tot = torch.zeros((), device=DEVICE)
            for i in range(0, len(X), c["batch"]):
                b = perm[i: i + c["batch"]]
                opt.zero_grad()
                loss = loss_fn(self.net(X[b]), Y[b], M[b])
                loss.backward()
                opt.step()
                tot += loss.detach() * len(b)
            self.history["train"].append(tot.item() / len(X))
            if val_df is not None:
                self.net.eval()
                with torch.no_grad():
                    vl = loss_fn(self.net(Xv), Yv, Mv).item()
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
        self.best_epoch = best_epoch if val_df is not None else (epochs or max_epochs)
        return self

    def predict_all(self, d) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            X = torch.tensor(self.prep.transform(d[self.features]), dtype=torch.float32, device=DEVICE)
            p = self.net(X).cpu().numpy() * self.ysd + self.ymu
        return np.column_stack([physical(p[:, k] + d[f"normal_{t}"].to_numpy(), t) for k, t in enumerate(TARGETS)])


class Ensemble:
    def __init__(self, models):
        self.models = models

    def predict_all(self, d):
        return np.mean([m.predict_all(d) for m in self.models], axis=0)
