"""PowderCast baseline + neural network experiments.

Predicts a ski resort's total season snowfall (in) and season length (days)
from location/elevation and pre-season (Mar-Oct) climate indices.

Two experiments, because the climate indices are global (one value per season):

  A. Multi-resort (~88 resorts x 2021-22..2023-24). Only 3 distinct climate
     vectors exist here, so we evaluate two ways:
       - leave-one-SEASON-out: can the model handle an unseen climate year?
       - grouped-by-RESORT k-fold: can the model handle an unseen resort?
     Each with "geo" features only vs. "geo + climate".

  B. Loveland only (1979-80..2025-26, 47 seasons). The only place climate
     varies enough to test the core hypothesis. Leave-one-season-out CV,
     climate features only (location/elevation is constant).

Models: mean predictor (floor), Linear Regression, Ridge, sklearn MLP,
and a PyTorch MLP (for the ANN class).

Usage:  .venv/Scripts/python src/models/train.py
Outputs: results/metrics.csv, results/*.png
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "all_resort_data_combined_with_climate.csv"
OUT = ROOT / "results"

SEED = 42
GEO = ["latitude", "longitude", "base_elevation_ft", "top_elevation_ft", "elevation_difference_ft"]
CLIMATE = ["oni_mar_oct", "pdo_mar_oct", "pna_mar_oct", "ao_mar_oct", "nao_mar_oct"]
TARGETS = {"season_snowfall_in": "Snowfall (in)", "season_length": "Season length (days)"}
MULTI_RESORT_SEASONS = ["2021-2022", "2022-2023", "2023-2024"]


class TorchMLP(BaseEstimator, RegressorMixin):
    """Small feed-forward network with a scikit-learn interface so it plugs into the same CV."""

    def __init__(self, hidden=(32, 16), dropout=0.1, lr=1e-2, weight_decay=1e-3, epochs=400, seed=SEED):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.seed = seed

    def _build(self, n_in):
        layers, prev = [], n_in
        for h in self.hidden:
            layers += [torch.nn.Linear(prev, h), torch.nn.ReLU(), torch.nn.Dropout(self.dropout)]
            prev = h
        layers.append(torch.nn.Linear(prev, 1))
        return torch.nn.Sequential(*layers)

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        y = torch.tensor(np.asarray(y), dtype=torch.float32).reshape(-1, 1)
        self.net_ = self._build(X.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.MSELoss()
        self.net_.train()
        for _ in range(self.epochs):  # full-batch: the dataset is tiny
            opt.zero_grad()
            loss = loss_fn(self.net_(X), y)
            loss.backward()
            opt.step()
        return self

    def predict(self, X):
        self.net_.eval()
        with torch.no_grad():
            return self.net_(torch.tensor(np.asarray(X), dtype=torch.float32)).numpy().ravel()


def scaled_target(model):
    """Standardize X and y; neural nets train poorly on raw inches/days."""
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), model), transformer=StandardScaler())


def models():
    return {
        "Mean (floor)": DummyRegressor(),
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
        "MLP (sklearn)": scaled_target(
            MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=3000, random_state=SEED)
        ),
        "MLP (PyTorch)": scaled_target(TorchMLP()),
    }


def evaluate(df, features, cv, groups, experiment, split, feature_set):
    rows, preds = [], {}
    for target in TARGETS:
        X, y = df[features].to_numpy(), df[target].to_numpy()
        for name, model in models().items():
            p = cross_val_predict(clone(model), X, y, cv=cv, groups=groups)
            preds[(target, name)] = p
            rows.append(
                {
                    "experiment": experiment,
                    "split": split,
                    "features": feature_set,
                    "target": target,
                    "model": name,
                    "n": len(y),
                    "MAE": mean_absolute_error(y, p),
                    "RMSE": mean_squared_error(y, p) ** 0.5,
                    "R2": r2_score(y, p),
                }
            )
    return rows, preds


def plot_pred_vs_actual(df, preds, title, path, model_names=("Ridge", "MLP (PyTorch)")):
    fig, axes = plt.subplots(len(model_names), len(TARGETS), figsize=(10, 4.5 * len(model_names)))
    for i, m in enumerate(model_names):
        for j, (t, label) in enumerate(TARGETS.items()):
            ax = axes[i, j]
            y, p = df[t].to_numpy(), preds[(t, m)]
            ax.scatter(y, p, s=14, alpha=0.6)
            lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ax.set_title(f"{m} - {label}\nR2={r2_score(y, p):.2f}  MAE={mean_absolute_error(y, p):.1f}")
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted (out-of-fold)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    all_rows = []

    # ---- Experiment A: multi-resort ------------------------------------------------
    multi = df[df.season.isin(MULTI_RESORT_SEASONS)].reset_index(drop=True)
    print(f"Experiment A: {len(multi)} rows, {multi.resort.nunique()} resorts, seasons {MULTI_RESORT_SEASONS}")
    for split, cv, groups in [
        ("leave-one-season-out", LeaveOneGroupOut(), multi.season),
        ("group-5fold-by-resort", GroupKFold(n_splits=5), multi.resort),
    ]:
        for feature_set, feats in [("geo", GEO), ("geo+climate", GEO + CLIMATE)]:
            rows, preds = evaluate(multi, feats, cv, groups, "A: multi-resort", split, feature_set)
            all_rows += rows
            if split == "group-5fold-by-resort" and feature_set == "geo+climate":
                plot_pred_vs_actual(multi, preds, "Multi-resort, unseen resorts (geo+climate)", OUT / "multi_resort_pred_vs_actual.png")

    # ---- Experiment B: Loveland time series ----------------------------------------
    lv = df[df.resort.str.contains("Loveland")].sort_values("season").reset_index(drop=True)
    print(f"Experiment B: Loveland, {len(lv)} seasons ({lv.season.iloc[0]} .. {lv.season.iloc[-1]})")
    rows, preds = evaluate(lv, CLIMATE, LeaveOneGroupOut(), lv.season, "B: Loveland", "leave-one-season-out", "climate")
    all_rows += rows
    plot_pred_vs_actual(lv, preds, "Loveland, leave-one-season-out (climate only)", OUT / "loveland_pred_vs_actual.png")

    # Ridge coefficients on full Loveland data: which index matters?
    coefs = {}
    for t in TARGETS:
        r = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))).fit(lv[CLIMATE], lv[t])
        coefs[t] = r[-1].coef_
    coef_df = pd.DataFrame(coefs, index=CLIMATE).round(2)
    coef_df.to_csv(OUT / "loveland_ridge_coefficients.csv")

    # ---- Report ---------------------------------------------------------------------
    res = pd.DataFrame(all_rows)
    res.to_csv(OUT / "metrics.csv", index=False)
    pd.set_option("display.width", 200)
    for (exp, split, target), g in res.groupby(["experiment", "split", "target"], sort=False):
        print(f"\n=== {exp} | {split} | {target}")
        table = g.pivot_table(index="model", columns="features", values=["MAE", "R2"], sort=False)
        print(table.round(2).to_string())
    print("\nLoveland standardized Ridge coefficients (effect of +1 std of each index):")
    print(coef_df.to_string())
    print(f"\nSaved metrics and plots to {OUT}")


if __name__ == "__main__":
    main()
