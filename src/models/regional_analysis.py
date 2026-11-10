"""PowderCast regional analysis: do the climate indices work better within a region than across the whole West?

Regions are fixed in advance by state (standard climate regions) and EVERY region is reported, so this is not a
search for whichever grouping happens to look good. "Mountain West" uses the U.S. Census definition.

Part A (descriptive, all 45 seasons): per region, the average snowpack anomaly each season vs. each climate index,
         El Nino / La Nina / neutral comparison, and the long-term trend.
Part B (forecasting): per region, Ridge and Gradient Boosting trained ONLY on that region, tuned with the same
         rolling validation (2003-2018) and graded once on 2019-2026; each run with and without climate indices.

Usage:  .venv/Scripts/python src/models/regional_analysis.py
Output: results/regional/ (regional_log.md, CSVs, charts/)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forecast_experiment as fe  # noqa: E402
from forecast_experiment import (AQUA, BLUE, DIVERGING, GRAY, INK, INK2, ORANGE, RED, SURFACE, TARGETS,  # noqa: E402
                                 grid, metrics, new_fig, style, title)

OUT = fe.ROOT / "results" / "regional"
CHARTS = OUT / "charts"
MODELS = fe.ROOT / "models" / "regional"

REGIONS = {
    "Pacific Northwest": ["WA", "OR"],
    "Sierra Nevada": ["CA", "NV"],
    "Northern Rockies": ["ID", "MT", "WY"],
    "Utah & Colorado": ["UT", "CO"],
    "Southwest": ["AZ", "NM"],
    "Alaska": ["AK"],
    "Mountain West (Census)": ["ID", "MT", "WY", "UT", "CO", "NV", "AZ", "NM"],
}
INDICES = {"oni_aug_oct": "El Nino (ONI)", "pdo_aug_oct": "Pacific Decadal (PDO)",
           "pna_aug_oct": "Pacific-N. American (PNA)", "ao_aug_oct": "Arctic Osc. (AO)",
           "nao_aug_oct": "N. Atlantic Osc. (NAO)"}

GRIDS = {
    "ridge": grid(alpha=[10, 100, 1000, 10000], interactions=[False, True], climate_set=list(fe.CLIMATE_SETS),
                  target_mode=["anomaly"]),
    "gbm": grid(learning_rate=[0.03], max_leaf_nodes=[15, 31], min_samples_leaf=[40, 200], l2=[1.0],
                max_iter=[300], climate_set=list(fe.CLIMATE_SETS), target_mode=["anomaly"]),
}
LOG: list[str] = []


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def save(fig, name):
    fig.savefig(CHARTS / name, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# ============================================================================ Part A: descriptive
def regional_series(df, states):
    """One row per season: average % of normal peak snowpack across the region's stations + the indices."""
    d = df[df.state.isin(states)].copy()
    d["pct"] = 100 * d.peak_swe_in / d.groupby("station").peak_swe_in.transform("mean")
    d["days_anom"] = d.snow_days - d.groupby("station").snow_days.transform("mean")
    s = d.groupby("wy").agg(pct=("pct", "mean"), days_anom=("days_anom", "mean"), n=("station", "nunique"))
    return s.join(d.groupby("wy")[list(INDICES)].first())


def part_a(df):
    log("## Part A - how each region's snow years relate to the climate indices (1982-2026)")
    log("Each season gets ONE number per region: the average across its stations of peak snowpack as a % of that "
        "station's normal. Correlations use the 45 seasons (Aug-Oct index values, i.e. known before winter).")
    log(f"With {len(REGIONS)} regions x {len(INDICES)} indices = {len(REGIONS) * len(INDICES)} tests, about "
        f"{len(REGIONS) * len(INDICES) * 0.05:.1f} would hit p<0.05 by pure chance, so we also mark the stricter "
        f"Bonferroni threshold (p < {0.05 / (len(REGIONS) * len(INDICES)):.4f}).")
    log("")
    rows, enso, trends, series = [], [], [], {}
    bonf = 0.05 / (len(REGIONS) * len(INDICES))
    for reg, states in REGIONS.items():
        s = regional_series(df, states)
        series[reg] = s
        for idx in INDICES:
            ok = s[[idx, "pct"]].dropna()
            r, p = stats.pearsonr(ok[idx], ok.pct)
            rows.append({"region": reg, "index": idx, "r": r, "p": p, "n": len(ok), "bonferroni": p < bonf})
        oni = s.oni_aug_oct
        for phase, mask in [("La Nina (ONI <= -0.5)", oni <= -0.5), ("Neutral", oni.abs() < 0.5),
                            ("El Nino (ONI >= 0.5)", oni >= 0.5), ("Strong El Nino (ONI >= 1.5)", oni >= 1.5)]:
            enso.append({"region": reg, "phase": phase, "mean_pct": s.pct[mask].mean(), "n": int(mask.sum()),
                         "seasons": ", ".join(str(w - 1) + "-" + str(w)[2:] for w in s.index[mask])})
        slope, _, _, p_tr, _ = stats.linregress(s.index, s.pct)
        trends.append({"region": reg, "pct_per_decade": slope * 10, "p": p_tr})
    corr, enso, trends = pd.DataFrame(rows), pd.DataFrame(enso), pd.DataFrame(trends)
    corr.to_csv(OUT / "region_index_correlations.csv", index=False)
    enso.to_csv(OUT / "region_enso_phase.csv", index=False)
    trends.to_csv(OUT / "region_trends.csv", index=False)

    log("### Correlation of each index with the region's snow year (r; * p<0.05, ** Bonferroni-significant)")
    log("| Region | " + " | ".join(INDICES.values()) + " |")
    log("|---|" + "---|" * len(INDICES))
    for reg in REGIONS:
        cells = []
        for idx in INDICES:
            r = corr[(corr.region == reg) & (corr["index"] == idx)].iloc[0]
            cells.append(f"{r.r:+.2f}" + ("**" if r.bonferroni else "*" if r.p < 0.05 else ""))
        log(f"| {reg} | " + " | ".join(cells) + " |")
    log("")
    log("### Average snowpack (% of normal) by El Nino phase")
    phases = enso.phase.unique()
    log("| Region | " + " | ".join(f"{p} (n={int(enso[enso.phase == p].n.iloc[0])})" for p in phases) + " |")
    log("|---|" + "---|" * len(phases))
    for reg in REGIONS:
        e = enso[enso.region == reg].set_index("phase")
        log(f"| {reg} | " + " | ".join(f"{e.loc[p, 'mean_pct']:.0f}%" for p in phases) + " |")
    log("")
    log("Strong El Nino seasons in the data: " + enso[enso.phase.str.startswith("Strong")].seasons.iloc[0] + ".")
    log("")
    log("### Long-term trend in snowpack (% of normal per decade)")
    for _, r in trends.iterrows():
        log(f"- {r.region}: {r.pct_per_decade:+.1f}% per decade (p={r.p:.3f})")
    log("")
    return corr, enso, trends, series


# ============================================================================ Part B: regional forecasting
def part_b(df):
    log("## Part B - forecasting models trained on one region at a time")
    log("Same rules as the main experiment: train 1982-2002, rolling validation 2003-2018 (4 blocks) for every "
        "tuning choice, refit on 1982-2018, graded ONCE on 2019-2026. Skill = % better than guessing each station's "
        "normal. 'Without climate' = same tuned settings, climate indices removed.")
    log("")
    rows = []
    for reg, states in REGIONS.items():
        d = df[df.state.isin(states)].reset_index(drop=True)
        folds = fe.make_folds(d)
        va_all = pd.concat([ev for _, ev in folds], ignore_index=True)
        final_df = fe.with_normals(d, d.split.isin(["train", "val"]))
        trva, te = final_df[final_df.split != "test"], final_df[final_df.split == "test"].reset_index(drop=True)
        for fam, g in GRIDS.items():
            for t in TARGETS:
                scored = []
                for cfg in g:
                    p = fe.cv_sk(fam, cfg, t, folds, fe.ALL)
                    scored.append((metrics(va_all[t], p, va_all[f"normal_{t}"])["skill"], cfg))
                val_skill, cfg = max(scored, key=lambda x: x[0])
                p_with, _ = fe.sk_fit_predict(fam, cfg, t, trva, te, fe.ALL)
                p_without, _ = fe.sk_fit_predict(fam, cfg, t, trva, te, fe.BASICS + fe.LAST_YEAR)
                m_w = metrics(te[t], p_with, te[f"normal_{t}"])
                m_wo = metrics(te[t], p_without, te[f"normal_{t}"])
                lo, hi = fe.season_bootstrap(te, p_with, t)
                # save the tuned regional model: test version (1982-2018) and forecast version (all seasons)
                slug = reg.lower().replace(" & ", "_").replace(" (census)", "").replace(" ", "_")
                full = fe.with_normals(d, d.wy <= fe.TEST_WY[1])
                for ver, fit in [("test_version", trva), ("forecast_version", full)]:
                    path = MODELS / ver / f"{slug}_{fam}_{t}.joblib"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(fe.SavedSklearnModel(fam, t, cfg, fit), path)
                rows.append({"region": reg, "family": fam, "target": t, "stations": d.station.nunique(),
                             "test_rows": len(te), "val_skill": val_skill, "test_skill": m_w["skill"],
                             "test_ci_low": lo, "test_ci_high": hi, "test_skill_without_climate": m_wo["skill"],
                             "test_MAE": m_w["MAE"], "config": json.dumps(cfg)})
        print(f"  {reg} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "regional_forecast_results.csv", index=False)
    log("| Region | Model | Target | Val skill | **Test skill** | Test 95% CI | Test skill without climate |")
    log("|---|---|---|---|---|---|---|")
    for _, r in res.iterrows():
        log(f"| {r.region} | {fe.FAMILY_LABEL[r.family]} | {r.target} | {r.val_skill:+.1%} | **{r.test_skill:+.1%}** "
            f"| [{r.test_ci_low:+.1%}, {r.test_ci_high:+.1%}] | {r.test_skill_without_climate:+.1%} |")
    log("")
    return res


# ============================================================================ Part C: one-input El Nino model
def part_c(df):
    """The simplest test of the idea: region's snow year (% of normal) = a + b * ONI(Aug-Oct).
    Fit on 1982-2018 seasons, graded on 2019-2026. Normals come only from 1982-2018."""
    log("## Part C - the simplest possible El Nino model, per region")
    log("Snow year (% of normal) = a + b x El Nino strength (ONI, Aug-Oct). One input, two numbers to learn, so very "
        "little room to overfit. Fit on 1982-2018 (37 seasons), graded once on 2019-2026 (8 seasons) both for the "
        "region's average and for every individual station (station forecast = its normal x the regional %).")
    log("")
    rows, preds = [], {}
    for reg, states in REGIONS.items():
        d = df[df.state.isin(states)].copy()
        fit_mask = d.wy <= fe.VAL_WY[1]
        normal = d[fit_mask].groupby("station").peak_swe_in.mean()
        d["normal"] = d.station.map(normal)
        d["pct"] = 100 * d.peak_swe_in / d.normal
        s = d.groupby("wy").agg(pct=("pct", "mean"), oni=("oni_aug_oct", "first"))
        tr, te = s[s.index <= fe.VAL_WY[1]], s[s.index >= fe.TEST_WY[0]]
        b, a, r, p, _ = stats.linregress(tr.oni, tr.pct)
        pred = a + b * te.oni
        reg_skill = 1 - ((te.pct - pred) ** 2).sum() / ((te.pct - 100) ** 2).sum()
        k = te.index < fe.TEST_WY[1]  # sensitivity check: drop the extreme 2025-26 snow drought
        reg_skill_x = 1 - ((te.pct[k] - pred[k]) ** 2).sum() / ((te.pct[k] - 100) ** 2).sum()
        dt = d[d.wy >= fe.TEST_WY[0]].dropna(subset=["normal"])
        st_pred = dt.normal * dt.wy.map(a + b * s.oni) / 100
        st = metrics(dt.peak_swe_in, st_pred, dt.normal)
        hits = int((np.sign(pred - 100) == np.sign(te.pct - 100)).sum())
        rows.append({"region": reg, "slope_pct_per_oni": b, "intercept": a, "train_r": r, "train_p": p,
                     "test_regional_skill": reg_skill, "test_regional_skill_without_2025_26": reg_skill_x,
                     "test_station_skill": st["skill"],
                     "test_direction_hits": hits, "test_seasons": len(te)})
        preds[reg] = pd.DataFrame({"actual": te.pct, "pred": pred, "oni": te.oni})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "el_nino_only_model.csv", index=False)
    log("| Region | Learned effect (% of normal per +1 ONI) | Fit r (p) | Test skill, region average | "
        "Sensitivity: same, without 2025-26 | Test skill, stations | Above/below-normal calls right |")
    log("|---|---|---|---|---|---|---|")
    for _, r in res.iterrows():
        log(f"| {r.region} | {r.slope_pct_per_oni:+.1f} | {r.train_r:+.2f} ({r.train_p:.3f}) | "
            f"{r.test_regional_skill:+.1%} | {r.test_regional_skill_without_2025_26:+.1%} | "
            f"{r.test_station_skill:+.1%} | {r.test_direction_hits}/{r.test_seasons} |")
    log("")
    log("The 'without 2025-26' column is a sensitivity check only (2025-26 was an extreme western snow drought that "
        "no index anticipated); the headline result is the full 8-season test.")
    log("")
    log("Test seasons and their ONI (Aug-Oct): " + ", ".join(
        f"{w - 1}-{str(w)[2:]} {o:+.1f}" for w, o in preds["Pacific Northwest"].oni.items()) + ".")
    log("")
    return res, preds


def chart_el_nino_only(res, preds):
    regs = [r for r in REGIONS if r != "Mountain West (Census)"]
    fig, axes = new_fig(12, 6.4, ncols=3, nrows=2, squeeze=False, sharey=True)
    for ax, reg in zip(axes.ravel(), regs):
        style(ax, grid_axis="y")
        p = preds[reg]
        lab = [f"{w - 1}-{str(w)[2:]}" for w in p.index]
        x = np.arange(len(p))
        ax.bar(x, p.actual - 100, bottom=100, color=[BLUE if v >= 100 else RED for v in p.actual], width=0.65,
               edgecolor=SURFACE, lw=1, label="What happened")
        ax.scatter(x, p.pred, color=ORANGE, s=55, zorder=3, edgecolor=SURFACE, lw=1.2, label="El Nino-only forecast")
        ax.axhline(100, color=INK2, lw=1)
        ax.set_xticks(x, lab, rotation=45, fontsize=7.5)
        r = res[res.region == reg].iloc[0]
        ax.set_title(f"{reg}\nskill {r.test_regional_skill:+.0%}, direction right {r.test_direction_hits}/"
                     f"{r.test_seasons}", loc="left", fontsize=9.5, color=INK)
    axes[0, 0].set_ylabel("Snowpack, % of normal", fontsize=9, color=INK2)
    axes[1, 0].set_ylabel("Snowpack, % of normal", fontsize=9, color=INK2)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=9, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    top = title(fig, "Test seasons: a one-input El Nino forecast vs. what happened",
                "Bars = each region's actual snow year in the 8 test seasons (blue above normal, red below). Orange = "
                "forecast from El Nino strength alone, learned from 1982-2018. Skill > 0 means it beat 'expect normal'.")
    fig.tight_layout(rect=(0, 0.06, 1, top))
    save(fig, "R5_el_nino_only_forecast.png")


# ============================================================================ charts
def chart_heatmap(corr):
    regs, idxs = list(REGIONS), list(INDICES)
    m = corr.pivot(index="region", columns="index", values="r").loc[regs, idxs].to_numpy()
    fig, ax = new_fig(10, 5.4)
    im = ax.imshow(m, cmap=DIVERGING, vmin=-0.6, vmax=0.6, aspect="auto")
    for i, reg in enumerate(regs):
        for j, idx in enumerate(idxs):
            r = corr[(corr.region == reg) & (corr["index"] == idx)].iloc[0]
            star = "**" if r.bonferroni else "*" if r.p < 0.05 else ""
            ax.text(j, i, f"{r.r:+.2f}{star}", ha="center", va="center", fontsize=10,
                    color=SURFACE if abs(r.r) > 0.42 else INK, fontweight="bold" if star else "normal")
    ax.set_xticks(range(len(idxs)), [INDICES[i].replace(" (", "\n(") for i in idxs], fontsize=9, color=INK)
    ax.set_yticks(range(len(regs)), regs, fontsize=9.5, color=INK)
    ax.set_xticks(np.arange(-0.5, len(idxs)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(regs)), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("Correlation with that winter's snowpack", fontsize=8.5, color=INK2)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    top = title(fig, "Which climate signals matter in which region?",
                "Correlation between each index (Aug-Oct, known before winter) and the region's average snowpack, "
                "1982-2026. Blue = high index -> snowier, red = high index -> drier. * p<0.05, ** still significant "
                "after correcting for running 35 tests.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "R1_climate_signal_by_region.png")


def chart_enso(enso):
    regs = list(REGIONS)
    phases = ["La Nina (ONI <= -0.5)", "Neutral", "El Nino (ONI >= 0.5)"]
    cols = [BLUE, GRAY, ORANGE]
    fig, ax = new_fig(11, 5)
    style(ax, grid_axis="y")
    w = 0.26
    x = np.arange(len(regs))
    for k, (ph, c) in enumerate(zip(phases, cols)):
        v = [enso[(enso.region == r) & (enso.phase == ph)].mean_pct.iloc[0] for r in regs]
        n = int(enso[enso.phase == ph].n.iloc[0])
        bars = ax.bar(x + (k - 1) * w, np.array(v) - 100, bottom=100, width=w, color=c, edgecolor=SURFACE, lw=1.5,
                      label=f"{ph.split(' (')[0]} years (n={n})")
        for xi, vi in zip(x + (k - 1) * w, v):
            ax.text(xi, vi + (1 if vi >= 100 else -1), f"{vi:.0f}", ha="center", va="bottom" if vi >= 100 else "top",
                    fontsize=7.5, color=INK2)
    ax.axhline(100, color=INK2, lw=1)
    ax.set_xticks(x, [r.replace(" (Census)", "\n(Census)") for r in regs], fontsize=9, color=INK)
    ax.set_ylabel("Average peak snowpack, % of normal", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    top = title(fig, "El Nino vs. La Nina winters, region by region",
                "Average snowpack in each type of winter (100 = normal). The pattern flips from north to south: "
                "the Northwest and Northern Rockies do better in La Nina years, the Southwest in El Nino years.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "R2_el_nino_vs_la_nina_by_region.png")


def chart_trends(series, trends):
    regs = list(REGIONS)
    fig, axes = new_fig(12, 8.2, ncols=2, nrows=4, squeeze=False, sharex=True)
    for ax, reg in zip(axes.ravel(), regs):
        style(ax, grid_axis="y")
        s = series[reg]
        ax.bar(s.index, s.pct - 100, bottom=100, color=[BLUE if v >= 100 else RED for v in s.pct], width=0.8,
               edgecolor=SURFACE, lw=0.5)
        ax.plot(s.index, s.pct.rolling(10, min_periods=5).mean(), color=INK, lw=2, label="10-season average")
        ax.axhline(100, color=INK2, lw=1)
        ax.axvspan(fe.TEST_WY[0] - 0.5, fe.TEST_WY[1] + 0.5, color=AQUA, alpha=0.10, lw=0)
        tr = trends[trends.region == reg].iloc[0]
        ax.set_title(f"{reg}   trend {tr.pct_per_decade:+.1f}% per decade" + (" (significant)" if tr.p < 0.05 else ""),
                     loc="left", fontsize=9.5, color=INK)
        ax.set_ylim(20, 200)
    axes.ravel()[-1].axis("off")
    axes.ravel()[0].legend(frameon=False, fontsize=8, loc="upper right")
    top = title(fig, "Snow years by region, 1982-2026",
                "Each bar is one season's average peak snowpack as % of normal (blue above, red below). Black line = "
                "10-season average. Shaded = the test seasons, which ran drier than the training years in most regions.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "R3_snow_years_by_region.png")


def chart_forecast(res):
    regs = list(REGIONS)
    fig, axes = new_fig(12, 5.2, ncols=2, sharey=True)
    floor = -60
    for ax, t in zip(axes, TARGETS):
        style(ax)
        y = np.arange(len(regs))[::-1]
        for k, (fam, c) in enumerate([("ridge", AQUA), ("gbm", BLUE)]):
            sub = res[(res.family == fam) & (res.target == t)].set_index("region").loc[regs]
            yy = y + (0.18 if k == 0 else -0.18)
            v = sub.test_skill.to_numpy() * 100
            vw = sub.test_skill_without_climate.to_numpy() * 100
            ax.barh(yy, np.maximum(v, floor), height=0.34, color=c, edgecolor=SURFACE, lw=1.2,
                    label=f"{fe.FAMILY_LABEL[fam]} (with climate)")
            ax.scatter(np.maximum(vw, floor), yy, marker="|", s=160, color=INK, lw=2, zorder=3,
                       label="Same model WITHOUT climate" if k == 0 else None)
            for yi, vi in zip(yy, v):
                ax.text(max(vi, floor) + (0.8 if vi >= 0 else -0.8), yi, f"{vi:+.0f}%", va="center",
                        ha="left" if vi >= 0 else "right", fontsize=7.5, color=INK2)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_xlim(floor - 8, max(20, res.test_skill.max() * 100 + 8))
        ax.set_yticks(y, regs, color=INK, fontsize=9)
        ax.set_title(fe.TARGET_LABEL[t], loc="left", fontsize=11, color=INK)
        ax.set_xlabel("% better than guessing each station's normal (test seasons 2018-19 to 2025-26)",
                      fontsize=8.5, color=INK2)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    top = title(fig, "Do region-specific forecast models do better?",
                "Each region gets its own models, tuned on its own validation seasons and graded once on the test "
                "seasons. Bars right of 0 beat 'expect a normal year'. The black tick shows the same model without the "
                "climate indices: bar to the right of its tick = climate helped.")
    fig.tight_layout(rect=(0, 0.07, 1, top))
    save(fig, "R4_regional_forecast_skill.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(exist_ok=True)
    df = fe.load()
    log("# PowderCast regional analysis")
    log("")
    log("Regions are fixed by state before looking at results, and all of them are reported:")
    for reg, st in REGIONS.items():
        log(f"- **{reg}**: {', '.join(st)} ({df[df.state.isin(st)].station.nunique()} stations)")
    log("")
    corr, enso, trends, series = part_a(df)
    res = part_b(df)
    c_res, c_preds = part_c(df)
    chart_el_nino_only(c_res, c_preds)
    chart_heatmap(corr)
    chart_enso(enso)
    chart_trends(series, trends)
    chart_forecast(res)
    (OUT / "regional_log.md").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
