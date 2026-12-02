"""Placebo check for compare_nlp.py: is the drop in skill from adding the NLP features different from
adding the same number of random/shuffled columns?

We repeat compare_nlp.py's exact Ridge comparison 200 times with the NLP columns replaced by shuffled copies
(rows permuted, so the values are realistic but carry no information about each resort-season).

Usage:  .venv/Scripts/python src/models/nlp_placebo_check.py
Output: results/nlp_placebo_check.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import compare_nlp as C

ROOT = Path(__file__).resolve().parents[2]


def r2(data, features, target):
    p = cross_val_predict(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
                          data[features], data[target], cv=LeaveOneGroupOut(), groups=data.season)
    return r2_score(data[target], p)


def main():
    data = pd.read_csv(C.DATA)
    data = data[data.season.isin(C.SEASONS) & (data.afd_status == "complete")]
    data = data.dropna(subset=C.GEO + C.CLIMATE + C.NLP + C.TARGETS).reset_index(drop=True)
    rng = np.random.default_rng(0)
    rows = []
    for target in C.TARGETS:
        base = r2(data, C.GEO + C.CLIMATE, target)
        real = r2(data, C.GEO + C.CLIMATE + C.NLP, target) - base
        placebo = []
        for _ in range(200):
            d = data.copy()
            d[C.NLP] = data[C.NLP].to_numpy()[rng.permutation(len(d))]
            placebo.append(r2(d, C.GEO + C.CLIMATE + C.NLP, target) - base)
        placebo = np.array(placebo)
        rows.append({"target": target, "r2_without_nlp": base, "r2_change_real_nlp": real,
                     "placebo_median_change": np.median(placebo), "placebo_5th": np.percentile(placebo, 5),
                     "placebo_95th": np.percentile(placebo, 95),
                     "share_of_placebos_at_least_as_good_as_real": float((placebo >= real).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "nlp_placebo_check.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
