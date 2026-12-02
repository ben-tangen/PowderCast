"""PowderCast in-season (month-to-month) forecasting experiment.

Question: once the season has started, how well can we forecast April 1 snowpack, peak snowpack and the melt-out
date from conditions on Nov 1, Dec 1, Jan 1, Feb 1, Mar 1 and Apr 1? (This is how NRCS water-supply forecasts work.)

Same rules as the pre-season experiment (forecast_experiment.py):
  train 1982-2002 | rolling validation 2003-2018 (4 blocks, each predicted only from earlier seasons) |
  test 2019-2026, graded once after refitting on 1982-2018. Skill = % better than guessing the station's normal.

Models
  Guess the normal              station average (the reference, skill 0%)
  % of normal persists          normal x (snowpack so far as % of normal)      [snowpack targets]
  NRCS-style station regression per station and issue date: target ~ SWE now + precipitation to date
  Ridge, Gradient boosting, Neural network (PyTorch, GPU, one network for all 3 targets)
    - tuned on validation, including whether to use the climate indices and whether to use the
      station-regression forecast as an extra input ("hybrid")

Usage:  .venv/Scripts/python src/models/inseason_experiment.py [--quick]
Output: results/inseason/ (inseason_log.md, CSVs, charts/), models/inseason/
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inseason_core as C  # noqa: E402
from forecast_experiment import (AQUA, BLUE, GRAY, INK, INK2, ORANGE, RED, SURFACE, new_fig, style,  # noqa: E402
                                 title)

YELLOW = "#eda100"
OUT = C.ROOT / "results" / "inseason"
CHARTS = OUT / "charts"
MODELS = C.ROOT / "models" / "inseason"
LOG: list[str] = []

FAMILY_LABEL = {"normal": "Guess the normal", "pct": "% of normal persists",
                "station": "NRCS-style station regression", "ridge": "Ridge regression",
                "gbm": "Gradient boosting", "nn": "Neural network"}
FAMILY_COLOR = {"normal": GRAY, "pct": GRAY, "station": BLUE, "ridge": AQUA, "gbm": ORANGE, "nn": YELLOW}


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def grid(**axes):
    return [dict(zip(axes, v)) for v in itertools.product(*axes.values())]


SK_GRIDS = {
    "ridge": grid(alpha=[1, 10, 100, 1000], by_issue=[True], climate=[True, False], stack=[False, True]),
    "gbm": grid(learning_rate=[0.05], max_leaf_nodes=[31, 63], min_samples_leaf=[100, 400], max_iter=[400],
                climate=[True, False], stack=[False, True]),
}


def nn_space(n, seed=C.SEED):
    rng = np.random.default_rng(seed)
    return [{"layers": int(rng.choice([2, 3, 4])), "width": int(rng.choice([64, 128, 256])),
             "dropout": float(rng.choice([0.0, 0.1, 0.2])), "lr": float(10 ** rng.uniform(-3.5, -2.5)),
             "weight_decay": float(10 ** rng.uniform(-6, -3)), "batch": int(rng.choice([512, 1024, 2048])),
             "climate": bool(rng.choice([True, False])), "stack": bool(rng.choice([True, False]))}
            for _ in range(n)]


# ============================================================================ folds
def make_folds(df):
    """Rolling validation: each block predicted from seasons before it; normals + stacked feature from those only."""
    out = []
    for a, b in C.VAL_FOLDS:
        d = C.with_normals(df, df.wy < a)
        fit, ev = C.add_station_regression_features(d[d.wy < a], d[d.wy.between(a, b)])
        out.append((fit, ev))
    return out


def rows_for(d, t):
    return d[d.issue.isin(C.TARGET_ISSUES[t])]


def score_by_issue(d, p, t):
    """Skill per issue date and pooled over all of this target's issue dates."""
    e = rows_for(d, t)
    out = {"all": C.metrics(e[t], p, e[f"normal_{t}"])["skill"]}
    for iss in C.TARGET_ISSUES[t]:
        k = (e.issue == iss).to_numpy()
        out[iss] = C.metrics(e[t][k], p[k], e[f"normal_{t}"][k])["skill"]
    return out


def cv_sk(fam, cfg, t, folds):
    preds, evs = [], []
    for fit, ev in folds:
        e = rows_for(ev, t)
        preds.append(C.SkModel(fam, cfg, t, C.ALL).fit(fit).predict(e))
        evs.append(e)
    return np.concatenate(preds), pd.concat(evs)


def cv_nn(cfg, folds, max_epochs):
    preds, evs, epochs, hist = [], [], [], None
    for fit, ev in folds:
        m = C.NNModel(cfg, C.ALL).fit(fit, ev, max_epochs=max_epochs)
        preds.append(m.predict_all(ev))
        evs.append(ev)
        epochs.append(m.best_epoch)
        hist = m.history
    return np.concatenate(preds), pd.concat(evs), int(np.median(epochs)), hist


# ============================================================================ charts
def save(fig, name):
    fig.savefig(CHARTS / name, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def chart_lead_time(res):
    fams = ["pct", "station", "ridge", "gbm", "nn"]
    fig, axes = new_fig(13, 4.8, ncols=3, sharey=True)
    for ax, t in zip(axes, C.TARGETS):
        style(ax, grid_axis="y")
        iss = C.TARGET_ISSUES[t]
        x = np.arange(len(iss))
        ax.axhline(0, color=INK2, lw=1)
        ax.text(x[-1] + 0.1, 1.5, "guess the normal", fontsize=7.5, color=INK2, va="bottom", ha="right")
        for f in fams:
            s = res[(res.family == f) & (res.target == t)].set_index("issue")
            if s.empty:
                continue
            y = s.loc[iss, "skill"].to_numpy() * 100
            ls = ":" if f == "pct" else "-"
            ax.plot(x, np.maximum(y, -40), color=FAMILY_COLOR[f], lw=2.2, ls=ls, marker="o", ms=5,
                    label=FAMILY_LABEL[f], mec=SURFACE, mew=1)
        ax.set_xticks(x, [i.replace(" 1", "\n1") for i in iss], fontsize=8.5)
        ax.set_ylim(-42, 100)
        ax.set_title(C.TARGET_LABEL[t], loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("Forecast made on", fontsize=8.5, color=INK2)
    axes[0].set_ylabel("% better than guessing the normal (test seasons)", fontsize=8.5, color=INK2)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=9, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    top = title(fig, "Forecast skill rises as the season unfolds",
                "Skill on the untouched test seasons (2018-19 to 2025-26) for forecasts made on the first of each month. "
                "Nov 1 is a pre-season forecast (the situation in the earlier report): nothing beats the normal. "
                "From Feb 1 the snowpack already on the ground does most of the work. Values below -40% are drawn "
                "at -40%.")
    fig.tight_layout(rect=(0, 0.08, 1, top))
    save(fig, "I1_skill_by_month.png")


def chart_pred_vs_actual(te, preds, best, t="swe_apr1_in"):
    iss_list = ["Dec 1", "Feb 1", "Mar 1"]
    fig, axes = new_fig(13, 4.6, ncols=3, sharey=True)
    e = rows_for(te, t)
    p = preds[(best[t], t)]
    hi = np.nanpercentile(e[t], 99.7) * 1.05
    for ax, iss in zip(axes, iss_list):
        style(ax, grid_axis="both")
        k = (e.issue == iss).to_numpy()
        ax.scatter(e[t][k], p[k], s=6, alpha=0.3, color=BLUE, lw=0)
        ax.plot([0, hi], [0, hi], ls="--", color=INK2, lw=1)
        m = C.metrics(e[t][k], p[k], e[f"normal_{t}"][k])
        ax.set_title(f"Forecast made {iss}: skill {m['skill']:+.0%}, typical miss {m['MAE']:.1f} in",
                     loc="left", fontsize=9.5, color=INK)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_xlabel("Actual April 1 snowpack (in of water)", fontsize=8.5, color=INK2)
    axes[0].set_ylabel("Forecast (in of water)", fontsize=8.5, color=INK2)
    top = title(fig, f"April 1 snowpack: forecast vs. actual ({FAMILY_LABEL[best[t]]})",
                "Each dot is one station in one test season. Dashed line = perfect forecast. The cloud tightens as "
                "the forecast date gets closer to April 1.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "I2_april1_forecast_vs_actual.png")


def chart_evolution(te, preds, best, t="peak_swe_in"):
    resorts = {"Brighton Ski Resort": "Brighton / Alta (UT)", "Stevens Pass Ski Resort": "Stevens Pass (WA)",
               "Palisades Tahoe Ski Resort": "Palisades Tahoe (CA)", "Jackson Hole Mountain Resort": "Jackson Hole (WY)"}
    seasons = ["2022-2023", "2025-2026"]
    e = rows_for(te, t).copy()
    e["pred"] = preds[(best[t], t)]
    fig, axes = new_fig(12, 8.6, ncols=2, nrows=len(resorts), squeeze=False, sharex=True)
    for i, (r, lab) in enumerate(resorts.items()):
        cand = e[e.nearest_resort == r]
        if cand.empty:
            continue
        st = cand.sort_values("nearest_resort_km").station.iloc[0]
        for j, s in enumerate(seasons):
            ax = axes[i, j]
            style(ax, grid_axis="y")
            g = e[(e.station == st) & (e.season == s)].set_index("issue").reindex(C.TARGET_ISSUES[t])
            x = np.arange(len(g))
            ax.axhline(g[t].iloc[0], color=BLUE, lw=2.2, label="What actually happened")
            ax.axhline(g[f"normal_{t}"].iloc[0], color=GRAY, lw=1.2, ls="--", label="Normal")
            ax.plot(x, g.pred, color=ORANGE, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.2, label="Forecast")
            ax.plot(x, g.swe_now_in, color=INK2, lw=1, ls=":", marker=".", label="Snowpack on the forecast date")
            ax.set_xticks(x, [k.replace(" 1", "\n1") for k in g.index], fontsize=8)
            ax.set_title(f"{lab}, {s}", loc="left", fontsize=9.5, color=INK)
            if j == 0:
                ax.set_ylabel("Peak snowpack (in)", fontsize=8, color=INK2)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    top = title(fig, "How a forecast evolves through two very different winters",
                f"Peak-snowpack forecasts ({FAMILY_LABEL[best[t]].lower()}) issued on the first of each month at "
                "stations next to four resorts, for the huge 2022-23 winter and the 2025-26 snow drought. The forecast "
                "starts near normal and closes in on the real outcome as snow accumulates.")
    fig.tight_layout(rect=(0, 0.05, 1, top))
    save(fig, "I3_forecast_evolution_examples.png")


def chart_climate(abl):
    fig, axes = new_fig(13, 4.4, ncols=3, sharey=True)
    for ax, t in zip(axes, C.TARGETS):
        style(ax, grid_axis="y")
        iss = C.TARGET_ISSUES[t]
        x = np.arange(len(iss))
        w = 0.36
        for k, (f, c) in enumerate([("gbm", ORANGE), ("nn", YELLOW)]):
            s = abl[(abl.family == f) & (abl.target == t)].set_index("issue").loc[iss]
            diff = (s.with_climate - s.without_climate).to_numpy() * 100
            ax.bar(x + (k - 0.5) * w, diff, width=w, color=c, edgecolor=SURFACE, lw=1, label=FAMILY_LABEL[f])
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x, [i.replace(" 1", "\n1") for i in iss], fontsize=8.5)
        ax.set_title(C.TARGET_LABEL[t], loc="left", fontsize=10.5, color=INK)
    axes[0].set_ylabel("Skill change from adding climate (pts)", fontsize=8.5, color=INK2)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=9, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    top = title(fig, "Do the climate indices still help once the season has started?",
                "Test-season skill WITH the 5 climate indices minus skill WITHOUT them, same tuned model otherwise. "
                "Above 0 = the indices helped.")
    fig.tight_layout(rect=(0, 0.08, 1, top))
    save(fig, "I4_climate_indices_in_season.png")


def chart_importance(imp, best):
    groups = list(C.INPUT_GROUPS)
    cols = {"Location & normals": GRAY, "Snowpack so far": BLUE, "Precipitation so far": AQUA,
            "Climate indices": ORANGE}
    fig, axes = new_fig(13, 3.8, ncols=3, sharey=True)
    for ax, t in zip(axes, C.TARGETS):
        style(ax)
        s = imp[imp.target == t].set_index("group").loc[groups]
        y = np.arange(len(groups))[::-1]
        v = s["drop"].to_numpy() * 100
        ax.barh(y, v, color=[cols[g] for g in groups], height=0.6, edgecolor=SURFACE, lw=1.2)
        for yi, vi in zip(y, v):
            ax.text(max(vi, 0) + 1, yi, f"{vi:.0f}", va="center", fontsize=8.5, color=INK)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(y, groups, fontsize=9, color=INK)
        ax.set_title(f"{C.TARGET_LABEL[t]}\n({FAMILY_LABEL[best[t]]})", loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("Skill lost when scrambled (pts)", fontsize=8.5, color=INK2)
    top = title(fig, "What the Feb 1 forecasts rely on",
                "Each group of inputs is scrambled on the Feb 1 test forecasts and the loss in skill is measured. "
                "Bigger bar = relied on more. (Location & normals are scrambled together, so that bar is large by design.)")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "I5_what_the_forecast_uses.png")


def chart_loveland(lv_res, lv_pred):
    fig, axes = new_fig(12, 4.4, ncols=2)
    ax = axes[0]
    style(ax, grid_axis="y")
    for tgt, c, lab in [("season_snowfall_in", BLUE, "Total snowfall"), ("season_length", ORANGE, "Days open")]:
        s = lv_res[lv_res.target == tgt].set_index("issue").reindex(C.ISSUES)
        ax.plot(np.arange(len(s)), np.maximum(s.test_skill * 100, -60), color=c, lw=2.2, marker="o", ms=6,
                mec=SURFACE, mew=1, label=lab)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(np.arange(len(C.ISSUES)), [i.replace(" 1", "\n1") for i in C.ISSUES], fontsize=8.5)
    ax.set_ylim(-62, 100)
    ax.set_ylabel("% better than Loveland's average (test seasons)", fontsize=8.5, color=INK2)
    ax.set_title("Skill by forecast date", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    style(ax, grid_axis="both")
    p = lv_pred[lv_pred.issue == "Feb 1"]
    for split, c in [("train", GRAY), ("test", BLUE)]:
        q = p[p.split == split]
        ax.scatter(q.season_snowfall_in, q.pred, s=34, color=c, edgecolor=SURFACE, lw=0.8,
                   label="training seasons" if split == "train" else "test seasons (2018-19 on)")
    lo, hi = 150, max(p.season_snowfall_in.max(), p.pred.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], ls="--", color=INK2, lw=1)
    ax.set_xlabel("Actual Loveland season snowfall (in)", fontsize=8.5, color=INK2)
    ax.set_ylabel("Forecast made Feb 1 (in)", fontsize=8.5, color=INK2)
    ax.set_title("Feb 1 forecast of Loveland's total snowfall", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5)
    top = title(fig, "Back to the resort: forecasting Loveland's season from its SNOTEL station",
                "A simple regression on the Grizzly Peak station's snowpack and precipitation so far, trained on seasons "
                "up to 2017-18, then tested on 2018-19 onward against Loveland's own records.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "I6_loveland_in_season.png")


def chart_nn_curve(hist, cfg):
    fig, ax = new_fig(8, 4.2)
    style(ax, grid_axis="y")
    ep = np.arange(1, len(hist["train"]) + 1)
    ax.plot(ep, hist["train"], color=BLUE, lw=2, label="Training data")
    ax.plot(ep, hist["val"], color=ORANGE, lw=2, label="Validation data")
    b = int(np.argmin(hist["val"])) + 1
    ax.axvline(b, color=INK2, ls="--", lw=1)
    ax.set_xlabel("Epoch", fontsize=9, color=INK2)
    ax.set_ylabel("Error (masked MSE, standardized)", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=9)
    top = title(fig, "Neural network learning curve (best tuned network, last validation block)",
                f"{cfg['layers']} hidden layers x {cfg['width']} neurons, dropout {cfg['dropout']}, "
                f"{'with' if cfg['climate'] else 'without'} climate indices, "
                f"{'with' if cfg['stack'] else 'without'} the station-regression input. Dashed = best epoch "
                "(early stopping on this block). Validation error improves only slowly while training error keeps falling; "
                "the final networks use the median best epoch over the four validation blocks.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "I7_neural_network_learning_curve.png")


# ============================================================================ Loveland
def loveland(df_raw):
    hist = pd.read_csv(C.ROOT / "data" / "processed" / "loveland_seasons_history.csv")
    hist["wy"] = hist.season_start_year + 1
    hist.loc[~hist.snowfall_ok.astype(bool), "season_snowfall_in"] = np.nan
    hist.loc[~hist.length_ok.astype(bool), "season_length"] = np.nan
    st = df_raw[df_raw.station == "505:CO:SNTL"].merge(hist[["wy", "season_snowfall_in", "season_length"]], on="wy")
    rows, preds = [], []
    for tgt in ["season_snowfall_in", "season_length"]:
        for iss in C.ISSUES:
            g = st[(st.issue == iss)].dropna(subset=[tgt, "swe_now_in", "precip_to_date_in"]).copy()
            tr, te = g[g.wy <= C.VAL_FOLDS[-1][1]], g[g.wy >= C.TEST_WY[0]]
            X = lambda d: np.column_stack([np.ones(len(d)), d.swe_now_in, d.precip_to_date_in])  # noqa: E731
            coef = np.linalg.lstsq(X(tr), tr[tgt], rcond=None)[0]
            pt = X(te) @ coef
            avg = tr[tgt].mean()
            skill = 1 - ((te[tgt] - pt) ** 2).sum() / ((te[tgt] - avg) ** 2).sum()
            rows.append({"target": tgt, "issue": iss, "train_seasons": len(tr), "test_seasons": len(te),
                         "test_skill": skill, "test_MAE": float(np.mean(np.abs(te[tgt] - pt))),
                         "avg_MAE": float(np.mean(np.abs(te[tgt] - avg)))})
            if tgt == "season_snowfall_in":
                g["pred"] = X(g) @ coef
                g["split"] = np.where(g.wy >= C.TEST_WY[0], "test", "train")
                preds.append(g)
    return pd.DataFrame(rows), pd.concat(preds)


# ============================================================================ main
def main(quick: bool):
    for d in (OUT, CHARTS, MODELS / "test_version", MODELS / "forecast_version"):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = C.load()
    log("# PowderCast in-season forecast log")
    log("")
    log(f"Generated by `src/models/inseason_experiment.py`{' (QUICK MODE)' if quick else ''} on "
        f"{pd.Timestamp.now():%Y-%m-%d %H:%M}; neural networks on "
        f"{torch.cuda.get_device_name(0) if C.DEVICE.type == 'cuda' else 'CPU'}.")
    log("")
    log("## Data")
    log(f"- {len(df):,} forecast snapshots (station x season x issue date) from {df.station.nunique()} SNOTEL stations.")
    for sp in ["train", "val", "test"]:
        g = df[df.split == sp]
        log(f"- **{sp}**: {len(g):,} rows, seasons {g.season.min()} .. {g.season.max()}")
    log(f"- Issue dates: {', '.join(C.ISSUES)}. Inputs ({len(C.ALL)}): location & normals {C.LOCATION}; "
        f"snowpack so far {C.SNOW_NOW}; precipitation so far {C.PRECIP_NOW}; climate {C.CLIMATE}.")
    log("")

    folds = make_folds(df)
    final = C.with_normals(df, df.split != "test")
    trva, te = C.add_station_regression_features(final[final.split != "test"],
                                                 final[final.split == "test"].reset_index(drop=True))
    max_ep = 15 if quick else 80

    # ------------------------------------------------------------------ tuning
    log("## Fine-tuning (pooled rolling-validation skill over each target's issue dates)")
    trials, best_cfg, val_best = [], {}, {}
    grids = {k: (v[:: max(1, len(v) // 3)] if quick else v) for k, v in SK_GRIDS.items()}
    for t in C.TARGETS:
        # baselines on validation, for reference
        ev_all = pd.concat([rows_for(ev, t) for _, ev in folds])
        st_pred = np.concatenate([C.StationRegression(t).fit(fit).predict(rows_for(ev, t)) for fit, ev in folds])
        val_best[("station", t)] = C.metrics(ev_all[t], st_pred, ev_all[f"normal_{t}"])["skill"]
        for fam, g in grids.items():
            scored = []
            for cfg in g:
                p, ev = cv_sk(fam, cfg, t, folds)
                sk = C.metrics(ev[t], p, ev[f"normal_{t}"])["skill"]
                scored.append((sk, cfg))
                trials.append({"family": fam, "target": t, "config": json.dumps(cfg), "val_skill": sk})
            val_best[(fam, t)], best_cfg[(fam, t)] = max(scored, key=lambda x: x[0])
        log(f"- {t}: station regression {val_best[('station', t)]:+.1%}, best Ridge {val_best[('ridge', t)]:+.1%} "
            f"`{json.dumps(best_cfg[('ridge', t)])}`, best GBM {val_best[('gbm', t)]:+.1%} "
            f"`{json.dumps(best_cfg[('gbm', t)])}`  [{time.time() - t0:.0f}s]")

    n_trials = 3 if quick else 16
    nn_best, nn_score, nn_hist = None, -np.inf, None
    for i, cfg in enumerate(nn_space(n_trials)):
        p, ev, ep, hist = cv_nn(cfg, folds, max_ep)
        sks = {}
        for k, t in enumerate(C.TARGETS):
            m = ev.issue.isin(C.TARGET_ISSUES[t]).to_numpy()
            sks[t] = C.metrics(ev[t][m], p[m, k], ev[f"normal_{t}"][m])["skill"]
            trials.append({"family": "nn", "target": t, "config": json.dumps(dict(cfg, best_epoch=ep)),
                           "val_skill": sks[t]})
        mean = np.mean(list(sks.values()))
        if mean > nn_score:
            nn_best, nn_score, nn_hist = dict(cfg, best_epoch=ep), mean, hist
            for t in C.TARGETS:
                val_best[("nn", t)] = sks[t]
        print(f"  nn trial {i + 1}/{n_trials}: mean val skill {mean:+.3f} (best {nn_score:+.3f}) "
              f"[{time.time() - t0:.0f}s]", flush=True)
    log(f"- Neural network: {n_trials} random-search trials x 4 blocks; best `{json.dumps(nn_best)}`, val skill "
        + ", ".join(f"{t} {val_best[('nn', t)]:+.1%}" for t in C.TARGETS) + f"  [{time.time() - t0:.0f}s]")
    pd.DataFrame(trials).to_csv(OUT / "tuning_trials.csv", index=False)

    best = {t: max(["station", "ridge", "gbm", "nn"], key=lambda f: val_best[(f, t)]) for t in C.TARGETS}
    log("")
    log("**Best model per target, chosen on validation before looking at test:** "
        + "; ".join(f"{C.TARGET_LABEL[t]}: {FAMILY_LABEL[best[t]]}" for t in C.TARGETS) + ".")
    log("")

    # ------------------------------------------------------------------ final test
    log("## Final test (refit on 1982-2018, graded once on 2018-19 .. 2025-26)")
    preds, fitted = {}, {}
    for t in C.TARGETS:
        e = rows_for(te, t)
        preds[("normal", t)] = e[f"normal_{t}"].to_numpy()
        if t != "melt_out_day":
            preds[("pct", t)] = C.percent_of_normal(e, t).to_numpy()
        fitted[("station", t)] = C.StationRegression(t).fit(trva)
        preds[("station", t)] = fitted[("station", t)].predict(e)
        for fam in ["ridge", "gbm"]:
            fitted[(fam, t)] = C.SkModel(fam, best_cfg[(fam, t)], t, C.ALL).fit(trva)
            preds[(fam, t)] = fitted[(fam, t)].predict(e)
    nn_cfg = {k: v for k, v in nn_best.items() if k != "best_epoch"}
    seeds = [C.SEED + k for k in range(2 if quick else 5)]
    nn_ens = C.Ensemble([C.NNModel(nn_cfg, C.ALL, seed=s).fit(trva, epochs=max(nn_best["best_epoch"], 3))
                         for s in seeds])
    pall = nn_ens.predict_all(te)
    for k, t in enumerate(C.TARGETS):
        m = te.issue.isin(C.TARGET_ISSUES[t]).to_numpy()
        preds[("nn", t)] = pall[m, k]

    rows = []
    for (fam, t), p in preds.items():
        e = rows_for(te, t)
        for iss in C.TARGET_ISSUES[t] + ["all"]:
            k = np.ones(len(e), bool) if iss == "all" else (e.issue == iss).to_numpy()
            mt = C.metrics(e[t][k], p[k], e[f"normal_{t}"][k])
            lo, hi = C.season_bootstrap(e.season[k], e[t][k], p[k], e[f"normal_{t}"][k])
            rows.append({"family": fam, "model": FAMILY_LABEL[fam], "target": t, "issue": iss, **mt,
                         "ci_low": lo, "ci_high": hi, "val_skill": val_best.get((fam, t), np.nan)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "test_results.csv", index=False)
    for t in C.TARGETS:
        iss = C.TARGET_ISSUES[t]
        log(f"### {C.TARGET_LABEL[t]} (`{t}`): test skill vs. guessing the normal")
        log("| Model | " + " | ".join(iss) + " | Typical miss (MAE) on Feb 1 |")
        log("|---|" + "---|" * (len(iss) + 1))
        for fam in ["pct", "station", "ridge", "gbm", "nn"]:
            s = res[(res.family == fam) & (res.target == t)].set_index("issue")
            if s.empty:
                continue
            mark = " **(chosen)**" if fam == best[t] else ""
            log(f"| {FAMILY_LABEL[fam]}{mark} | " + " | ".join(
                f"{s.loc[i, 'skill']:+.0%} [{s.loc[i, 'ci_low']:+.0%}, {s.loc[i, 'ci_high']:+.0%}]" for i in iss)
                + f" | {s.loc['Feb 1', 'MAE']:.1f} {C.TARGET_UNIT[t]} |")
        nmae = res[(res.family == "normal") & (res.target == t)].set_index("issue").loc["Feb 1", "MAE"]
        log(f"\n(Guessing the normal misses by {nmae:.1f} {C.TARGET_UNIT[t]} on average.)")
        log("")

    # resort-adjacent stations
    near = te.nearest_resort.fillna("") != ""
    log(f"### At the {te[near].station.nunique()} stations next to ski resorts (chosen model, test seasons)")
    log("| Target | " + " | ".join(C.ISSUES) + " |")
    log("|---|" + "---|" * len(C.ISSUES))
    for t in C.TARGETS:
        e = rows_for(te, t)
        p = preds[(best[t], t)]
        cells = []
        for iss in C.ISSUES:
            k = ((e.issue == iss) & (e.nearest_resort.fillna("") != "")).to_numpy()
            cells.append(f"{C.metrics(e[t][k], p[k], e[f'normal_{t}'][k])['skill']:+.0%}" if k.any() else "")
        log(f"| {C.TARGET_LABEL[t]} | " + " | ".join(cells) + " |")
    log("")

    # ------------------------------------------------------------------ climate ablation
    log("## Do the climate indices help once the season has started? (test skill with vs. without)")
    abl = []
    for fam in ["gbm", "nn"]:
        if fam == "gbm":
            p_with = {t: preds[("gbm", t)] for t in C.TARGETS}
            p_wo = {t: C.SkModel("gbm", dict(best_cfg[("gbm", t)], climate=False), t, C.ALL).fit(trva)
                    .predict(rows_for(te, t)) for t in C.TARGETS}
            on = {t: best_cfg[("gbm", t)].get("climate", True) for t in C.TARGETS}
            if not all(on.values()):
                p_with = {t: C.SkModel("gbm", dict(best_cfg[("gbm", t)], climate=True), t, C.ALL).fit(trva)
                          .predict(rows_for(te, t)) for t in C.TARGETS}
        else:
            ens = {c: C.Ensemble([C.NNModel(dict(nn_cfg, climate=c), C.ALL, seed=s)
                                  .fit(trva, epochs=max(nn_best["best_epoch"], 3)) for s in seeds[:3]])
                   for c in (True, False)}
            pw, pwo = ens[True].predict_all(te), ens[False].predict_all(te)
            p_with, p_wo = {}, {}
            for k, t in enumerate(C.TARGETS):
                m = te.issue.isin(C.TARGET_ISSUES[t]).to_numpy()
                p_with[t], p_wo[t] = pw[m, k], pwo[m, k]
        for t in C.TARGETS:
            e = rows_for(te, t)
            for iss in C.TARGET_ISSUES[t]:
                k = (e.issue == iss).to_numpy()
                abl.append({"family": fam, "target": t, "issue": iss,
                            "with_climate": C.metrics(e[t][k], p_with[t][k], e[f"normal_{t}"][k])["skill"],
                            "without_climate": C.metrics(e[t][k], p_wo[t][k], e[f"normal_{t}"][k])["skill"]})
    abl = pd.DataFrame(abl)
    abl.to_csv(OUT / "climate_ablation.csv", index=False)
    log("| Model | Target | " + " | ".join(C.ISSUES) + " |")
    log("|---|---|" + "---|" * len(C.ISSUES))
    for (fam, t), g in abl.groupby(["family", "target"], sort=False):
        g = g.set_index("issue")
        log(f"| {FAMILY_LABEL[fam]} | {t} | " + " | ".join(
            f"{(g.loc[i, 'with_climate'] - g.loc[i, 'without_climate']) * 100:+.1f} pts" if i in g.index else ""
            for i in C.ISSUES) + " |")
    log("")

    # ------------------------------------------------------------------ importance (Feb 1)
    rng = np.random.default_rng(C.SEED)
    imp = []
    feb = te[te.issue == "Feb 1"].reset_index(drop=True)
    for k, t in enumerate(C.TARGETS):
        f = best[t]
        predict = ((lambda d, k=k: nn_ens.predict_all(d)[:, k]) if f == "nn" else fitted[(f, t)].predict)
        base = C.metrics(feb[t], predict(feb), feb[f"normal_{t}"])["skill"]
        for gname, cols in C.INPUT_GROUPS.items():
            drops = []
            for _ in range(5):
                d = feb.copy()
                if gname == "Climate indices":
                    seas = d.season.unique()
                    perm = dict(zip(seas, rng.permutation(seas)))
                    src = feb.groupby("season")[cols].first()
                    d[cols] = src.loc[d.season.map(perm)].to_numpy()
                else:
                    extra = [c for c in C.STACK if c in d] if gname == "Snowpack so far" else []
                    cc = cols + extra
                    d[cc] = feb[cc].to_numpy()[rng.permutation(len(d))]
                drops.append(base - C.metrics(feb[t], predict(d), feb[f"normal_{t}"])["skill"])
            imp.append({"target": t, "group": gname, "drop": float(np.mean(drops))})
    imp = pd.DataFrame(imp)
    imp.to_csv(OUT / "feb1_importance.csv", index=False)
    log("## What the Feb 1 forecasts rely on (grouped permutation importance, skill points lost)")
    for t in C.TARGETS:
        s = imp[imp.target == t].sort_values("drop", ascending=False)
        log(f"- {t} ({FAMILY_LABEL[best[t]]}): " + ", ".join(f"{r.group} {r['drop'] * 100:+.0f}" for _, r in s.iterrows()))
    log("")

    # ------------------------------------------------------------------ Loveland
    raw = pd.read_csv(C.DATA)
    lv_res, lv_pred = loveland(raw)
    lv_res.to_csv(OUT / "loveland_in_season.csv", index=False)
    log("## Loveland: forecasting the resort's own season from its SNOTEL station (Grizzly Peak)")
    log("Linear regression on the station's SWE now + precipitation to date, trained on seasons through 2017-18, "
        "tested on 2018-19 onward. Skill = % better than predicting Loveland's average.")
    log("| Target | " + " | ".join(C.ISSUES) + " |")
    log("|---|" + "---|" * len(C.ISSUES))
    for tgt, g in lv_res.groupby("target", sort=False):
        g = g.set_index("issue")
        log(f"| {tgt} (test n={int(g.test_seasons.iloc[0])}) | " + " | ".join(
            f"{g.loc[i, 'test_skill']:+.0%} (MAE {g.loc[i, 'test_MAE']:.0f} vs {g.loc[i, 'avg_MAE']:.0f})"
            for i in C.ISSUES) + " |")
    log("")

    # ------------------------------------------------------------------ save models
    full = C.with_normals(df, df.wy <= C.TEST_WY[1])
    full_fit, _ = C.add_station_regression_features(full, full.head(1))
    for ver, fit in [("test_version", trva), ("forecast_version", full_fit)]:
        meta = {"trained_on": f"{fit.season.min()} .. {fit.season.max()}", "chosen": best, "models": {}}
        for t in C.TARGETS:
            joblib.dump(C.StationRegression(t).fit(fit), MODELS / ver / f"station_regression_{t}.joblib")
            for fam in ["ridge", "gbm"]:
                joblib.dump(C.SkModel(fam, best_cfg[(fam, t)], t, C.ALL).fit(fit), MODELS / ver / f"{fam}_{t}.joblib")
                meta["models"][f"{fam}_{t}.joblib"] = best_cfg[(fam, t)]
        ens = C.Ensemble([C.NNModel(nn_cfg, C.ALL, seed=s).fit(fit, epochs=max(nn_best["best_epoch"], 3))
                          for s in seeds])
        torch.save({"cfg": nn_cfg, "features": ens.models[0].features, "targets": C.TARGETS,
                    "members": [{"state_dict": {k: v.cpu() for k, v in m.net.state_dict().items()}, "prep": m.prep,
                                 "ymu": m.ymu, "ysd": m.ysd, "seed": m.seed} for m in ens.models]},
                   MODELS / ver / "nn_ensemble.pt")
        meta["models"]["nn_ensemble.pt"] = nn_best
        (MODELS / ver / "metadata.json").write_text(json.dumps(meta, indent=2))
    log(f"Models saved to models/inseason/ (test_version = trained 1982-2018, forecast_version = all seasons).")
    log("")

    # ------------------------------------------------------------------ charts
    chart_lead_time(res[res.issue != "all"])
    chart_pred_vs_actual(te, preds, best)
    chart_evolution(te, preds, best)
    chart_climate(abl)
    chart_importance(imp, best)
    chart_loveland(lv_res, lv_pred)
    chart_nn_curve(nn_hist, nn_best)
    log(f"Total runtime: {(time.time() - t0) / 60:.1f} min")
    (OUT / "inseason_log.md").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
