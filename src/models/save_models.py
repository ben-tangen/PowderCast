"""Save the tuned PowderCast models to disk (PowderCast/models/).

Reads the winning settings for each model family from results/forecast/tuning_trials.csv
(written by forecast_experiment.py), retrains each one, and saves it. No re-tuning.

Two versions of every model are saved:
  models/test_version/      trained on train+validation seasons (1982-2018). These are exactly the
                            models graded on the test seasons in experiment_log.md.
  models/forecast_version/  trained on ALL seasons (1982-2026). Use these for new forecasts (e.g. 2026-27).

Usage:  .venv/Scripts/python src/models/save_models.py

Loading example:
    import joblib, torch, sys; sys.path.insert(0, "src/models")
    from save_models import load_model
    m = load_model("models/forecast_version/gbm_peak_swe_in.joblib")    # sklearn
    nn = load_model("models/forecast_version/nn_ensemble.pt")             # PyTorch ensemble
    preds = m.predict(rows)        # rows: DataFrame with the columns listed in the model's metadata
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forecast_experiment as fe  # noqa: E402

MODELS = fe.ROOT / "models"
SEEDS = [fe.SEED + k for k in range(5)]


def best_configs(trials: pd.DataFrame):
    out = {}
    for fam in ["linear", "ridge", "rf", "gbm"]:
        for t in fe.TARGETS:
            row = trials[(trials.family == fam) & (trials.target == t)].sort_values("val_skill").iloc[-1]
            out[(fam, t)] = json.loads(row.config)
    nn = trials[trials.family == "nn"].groupby("config").val_skill.mean().sort_values()
    out["nn"] = json.loads(nn.index[-1])
    return out


def save_version(name, fit_df, cfgs, normals):
    d = MODELS / name
    d.mkdir(parents=True, exist_ok=True)
    meta = {"trained_on_seasons": f"{fit_df.season.min()} .. {fit_df.season.max()}", "rows": int(len(fit_df)),
            "models": {}}
    for (fam, t), cfg in [(k, v) for k, v in cfgs.items() if k != "nn"]:
        m = fe.SavedSklearnModel(fam, t, cfg, fit_df)
        path = d / f"{fam}_{t}.joblib"
        joblib.dump(m, path)
        meta["models"][path.name] = {"family": fe.FAMILY_LABEL[fam], "target": t, "settings": cfg,
                                     "features": m.features}
        print(f"  saved {path.relative_to(fe.ROOT)}")
    nn_cfg = {k: v for k, v in cfgs["nn"].items() if k != "best_epoch"}
    ens = fe.nn_final(nn_cfg, cfgs["nn"]["best_epoch"], fit_df, fe.ALL, SEEDS)
    torch.save({
        "cfg": nn_cfg, "epochs": cfgs["nn"]["best_epoch"], "features": ens.models[0].features,
        "targets": fe.TARGETS,
        "members": [{"state_dict": {k: v.cpu() for k, v in m.net.state_dict().items()}, "prep": m.prep,
                     "ymu": m.ymu, "ysd": m.ysd, "seed": m.seed} for m in ens.models],
    }, d / "nn_ensemble.pt")
    meta["models"]["nn_ensemble.pt"] = {"family": "Neural network (5-seed ensemble, joint 2-output)",
                                        "target": fe.TARGETS, "settings": cfgs["nn"],
                                        "features": ens.models[0].features}
    print(f"  saved {(d / 'nn_ensemble.pt').relative_to(fe.ROOT)}")
    normals.round(3).to_csv(d / "station_normals.csv")
    (d / "metadata.json").write_text(json.dumps(meta, indent=2))


def load_model(path):
    """Load either a .joblib sklearn model or the .pt neural-network ensemble (returns an object with
    .predict(rows) -> predictions; the NN returns an (n, 2) array: [peak_swe_in, snow_days])."""
    path = Path(path)
    if path.suffix == ".joblib":
        return joblib.load(path)
    blob = torch.load(path, map_location=fe.DEVICE, weights_only=False)
    members = []
    for mb in blob["members"]:
        m = fe.NNModel(blob["cfg"], fe.ALL, seed=mb["seed"])
        m.prep, m.ymu, m.ysd = mb["prep"], mb["ymu"], mb["ysd"]
        c = blob["cfg"]
        m.net = fe.Net(len(m.features), len(fe.TARGETS), c["layers"], c["width"], c["dropout"],
                       c["activation"]).to(fe.DEVICE)
        m.net.load_state_dict(mb["state_dict"])
        members.append(m)
    ens = fe.Ensemble(members)
    ens.predict = ens.predict_all
    return ens


def main():
    trials = pd.read_csv(fe.OUT / "tuning_trials.csv")
    cfgs = best_configs(trials)
    df = fe.load()
    trva = fe.with_normals(df, df.split.isin(["train", "val"]))
    full = fe.with_normals(df, df.wy <= fe.TEST_WY[1])
    print("Test version (trained on train+validation):")
    save_version("test_version", trva[trva.split != "test"],
                 cfgs, trva[trva.split != "test"].groupby("station")[fe.TARGETS].mean().add_prefix("normal_"))
    print("Forecast version (trained on all seasons):")
    save_version("forecast_version", full, cfgs, full.groupby("station")[fe.TARGETS].mean().add_prefix("normal_"))


if __name__ == "__main__":
    main()
