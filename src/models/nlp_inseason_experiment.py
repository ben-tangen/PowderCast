"""Does forecast-discussion TEXT add skill to in-season snowpack forecasts?

On each forecast date (Dec 1, Jan 1, Feb 1, Mar 1) we attach the NWS Area Forecast Discussions written by the
station's forecast office in the 3 days before. Those discussions describe the coming ~7 days (storms, ridges,
snow levels). We then ask whether adding the text to the in-season models (src/models/inseason_experiment.py)
improves skill on the same untouched test seasons.

Text representations (all fitted on training text only):
  lexicon   rates per 1,000 words of weather word groups (snow, storm, cold, warm, dry/ridge, rain, heavy, ...)
  lsa       TF-IDF (1-2 word phrases) -> truncated SVD, 10 "topics"
  embed     transformer sentence embeddings (all-MiniLM-L6-v2, on the GPU), averaged per date -> PCA to 10
Every text feature is "office-normalised": we subtract that office's average for that forecast date over the
training seasons, so the model sees how unusual this week's discussion is, not each office's writing style.

Targets: April 1 SWE, peak SWE, melt-out date (as in the in-season report), plus the most direct test of text:
  swe_change_next_month   SWE on the next forecast date minus SWE now (e.g. Feb 1 -> Mar 1)

Seasons: text archive starts 2002, so training uses 2003-2018 only (validation blocks 2011-14 and 2015-18, each
predicted from earlier seasons), test is the same 2019-2026 seasons as every other report.

Usage:  .venv/Scripts/python src/models/nlp_inseason_experiment.py
Needs:  data/raw/afd_inseason_cache/ (src/data_parsing/build_afd_inseason.py) and data/processed/snotel_inseason.csv
Output: results/nlp_inseason/ (log, CSVs, charts/)
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inseason_core as C  # noqa: E402
from forecast_experiment import AQUA, BLUE, GRAY, INK, INK2, ORANGE, SURFACE, new_fig, style, title  # noqa: E402

ROOT = C.ROOT
CACHE = ROOT / "data" / "raw" / "afd_inseason_cache"
WFO = ROOT / "data" / "processed" / "snotel_station_wfo.csv"
OUT = ROOT / "results" / "nlp_inseason"
CHARTS = OUT / "charts"
YELLOW = "#eda100"
ISSUES = ["Dec 1", "Jan 1", "Feb 1", "Mar 1"]
NEXT = {"Dec 1": "Jan 1", "Jan 1": "Feb 1", "Feb 1": "Mar 1", "Mar 1": "Apr 1"}
TARGETS = ["swe_change_next_month", "swe_apr1_in", "peak_swe_in", "melt_out_day"]
TLABEL = {"swe_change_next_month": "Snowpack change\nover the next month", "swe_apr1_in": "April 1\nsnowpack",
          "peak_swe_in": "Peak\nsnowpack", "melt_out_day": "Melt-out date\n(end of season)"}
FOLDS = [(2011, 2014), (2015, 2018)]
FIRST_WY = 2003
LEXICON = {
    "snow": r"\b(?:snow|snowfall|snowpack|snowy|blizzard|flurries|accumulations?)\b",
    "heavy": r"\bheavy\b",
    "storm": r"\b(?:storms?|troughs?|upper lows?|cold fronts?|fronts?|systems?|atmospheric rivers?|moisture|"
             r"precipitation|precip|wet|active pattern)\b",
    "cold": r"\b(?:cold|colder|arctic|freezing|frigid|chilly)\b",
    "warm": r"\b(?:warm|warmer|warming|mild|above normal)\b",
    "dry": r"\b(?:dry|drier|ridges?|ridging|high pressure|inversions?|quiet|stable|benign)\b",
    "rain": r"\b(?:rain|rainfall|freezing rain)\b",
    "snow_level": r"\bsnow levels?\b",
}
REPS = ["none", "lexicon", "lsa", "embed", "all"]
REP_LABEL = {"none": "No text", "lexicon": "Weather-word rates", "lsa": "TF-IDF topics (LSA)",
             "embed": "Transformer embeddings", "all": "All three"}
LOG: list[str] = []


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


# ============================================================================ data
def load_texts() -> pd.DataFrame:
    rows = []
    for p in CACHE.glob("*_*_*.txt"):
        wfo, wy, iss = p.stem.split("_")
        d = json.loads(p.read_text())
        rows.append({"wfo": wfo, "wy": int(wy), "issue": iss[:3] + " 1", "text": d["text"].lower(),
                     "n_products": d["n_products"]})
    t = pd.DataFrame(rows)
    return t[(t.n_products > 0) & t.issue.isin(ISSUES)].reset_index(drop=True)


def lexicon_features(texts: pd.Series) -> pd.DataFrame:
    n = texts.str.split().str.len().clip(lower=1)
    return pd.DataFrame({f"lex_{k}": texts.str.count(rx) / n * 1000 for k, rx in LEXICON.items()})


def embed_all(texts: pd.Series) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(C.DEVICE))
    out = []
    for t in texts:
        words = t.split()
        chunks = [" ".join(words[i: i + 180]) for i in range(0, max(len(words), 1), 180)] or [""]
        out.append(model.encode(chunks, batch_size=128, show_progress_bar=False).mean(0))
    return np.vstack(out)


def build_table():
    df = C.load()
    # next-month snowpack change: SWE on the next forecast date minus SWE now
    nxt = df[["station", "wy", "issue", "swe_now_in"]].copy()
    nxt["issue"] = nxt.issue.map({v: k for k, v in NEXT.items()})
    df = df.merge(nxt.dropna(subset=["issue"]).rename(columns={"swe_now_in": "swe_next_in"}),
                  on=["station", "wy", "issue"], how="left")
    df["swe_change_next_month"] = df.swe_next_in - df.swe_now_in
    # keep all seasons from 1982 so station normals use the full history; only rows with text are modelled
    df = df[df.issue.isin(ISSUES)].dropna(subset=["swe_change_next_month"])
    df = df.merge(pd.read_csv(WFO), on="station", how="inner")
    texts = load_texts()
    log(f"- Forecast discussions: {len(texts):,} office-dates with text from {texts.wfo.nunique()} offices "
        f"(median {texts.text.str.split().str.len().median():.0f} words per date).")
    lex = lexicon_features(texts.text)
    t0 = time.time()
    emb = embed_all(texts.text)
    log(f"- Transformer embeddings computed on {C.DEVICE} in {time.time() - t0:.0f}s.")
    texts = pd.concat([texts, lex], axis=1)
    texts["emb_idx"] = np.arange(len(texts))
    df = df.merge(texts.drop(columns=["n_products"]), on=["wfo", "wy", "issue"], how="left").reset_index(drop=True)
    df["has_text"] = df.text.notna() & (df.wy >= FIRST_WY)
    return df, emb


# ============================================================================ features per fold
def add_normals(df, fit_mask):
    d = C.with_normals(df, fit_mask)
    nn = d[fit_mask].groupby(["station", "issue"]).swe_change_next_month.mean().rename("normal_swe_change_next_month")
    d = d.drop(columns=["normal_swe_change_next_month"], errors="ignore")
    return d.merge(nn, left_on=["station", "issue"], right_index=True, how="left")


def text_features(fit, ev, emb):
    """LSA + embedding PCA fitted on the fitting seasons' text; all text features office-normalised.
    Only rows that have text (2003 onward) are kept; normals were already computed from all seasons."""
    norm_cols = [f"normal_{t}" for t in TARGETS]
    fit = fit[fit.has_text].dropna(subset=norm_cols)
    ev = ev[ev.has_text].dropna(subset=norm_cols)
    fit = fit.assign(emb_idx=fit.emb_idx.astype(int))
    ev = ev.assign(emb_idx=ev.emb_idx.astype(int))
    docs_fit = fit.drop_duplicates(["wfo", "wy", "issue"])
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=30000, sublinear_tf=True,
                            stop_words="english", token_pattern=r"(?u)\b[a-z][a-z]+\b")
    svd = TruncatedSVD(10, random_state=C.SEED)
    svd.fit(tfidf.fit_transform(docs_fit.text))
    pca = PCA(10, random_state=C.SEED).fit(emb[docs_fit.emb_idx])
    out = []
    for d in (fit, ev):
        docs = d.drop_duplicates(["wfo", "wy", "issue"]).copy()
        lsa = svd.transform(tfidf.transform(docs.text))
        e = pca.transform(emb[docs.emb_idx])
        for k in range(10):
            docs[f"lsa_{k}"] = lsa[:, k]
            docs[f"emb_{k}"] = e[:, k]
        out.append(docs)
    cols = [c for c in out[0].columns if c.startswith(("lex_", "lsa_", "emb_"))]
    office_mean = out[0].groupby(["wfo", "issue"])[cols].mean()
    res = []
    for d, docs in zip((fit, ev), out):
        docs = docs.set_index(["wfo", "issue"])
        docs[cols] = docs[cols] - office_mean.reindex(docs.index).to_numpy()
        docs = docs.reset_index()[["wfo", "wy", "issue"] + cols]
        res.append(d.drop(columns=[c for c in cols if c in d], errors="ignore").merge(docs, on=["wfo", "wy", "issue"]))
    return res[0], res[1], cols


def rep_cols(cols, rep):
    pick = {"none": (), "lexicon": ("lex_",), "lsa": ("lsa_",), "embed": ("emb_",), "all": ("lex_", "lsa_", "emb_")}
    return [c for c in cols if c.startswith(pick[rep])] if rep != "none" else []


# ============================================================================ models
def fit_predict(fam, alpha, t, feats, fit, ev):
    y = fit[t] - fit[f"normal_{t}"]
    if fam == "ridge":
        pipe = make_pipeline(C.IssueInteractions(), SimpleImputer(strategy="median"), C.ClipToTrainingRange(),
                             StandardScaler(), Ridge(alpha=alpha))
    else:
        pipe = make_pipeline(SimpleImputer(strategy="median"), C.ClipToTrainingRange(),
                             HistGradientBoostingRegressor(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
                                                           max_iter=400, l2_regularization=1.0, random_state=C.SEED))
    pipe.fit(fit[feats], y)
    p = pipe.predict(ev[feats]) + ev[f"normal_{t}"].to_numpy()
    return np.clip(p, 0, 366) if t != "swe_change_next_month" else p


def skill(y, p, n):
    return 1 - np.mean((np.asarray(y) - p) ** 2) / np.mean((np.asarray(y) - np.asarray(n)) ** 2)


def paired_diff_ci(seasons, y, p_with, p_base, normal, n=2000):
    rng = np.random.default_rng(C.SEED)
    g = pd.DataFrame({"s": np.asarray(seasons), "w": (np.asarray(y) - p_with) ** 2,
                      "b": (np.asarray(y) - p_base) ** 2, "n": (np.asarray(y) - np.asarray(normal)) ** 2}).groupby("s").sum()
    idx = rng.integers(0, len(g), size=(n, len(g)))
    diff = (g.b.to_numpy()[idx].sum(1) - g.w.to_numpy()[idx].sum(1)) / g.n.to_numpy()[idx].sum(1)
    return np.percentile(diff, [2.5, 97.5]), float((diff > 0).mean())


# ============================================================================ charts
def save(fig, name):
    fig.savefig(CHARTS / name, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def chart_effect(res):
    reps = [r for r in REPS if r != "none"]
    fig, axes = new_fig(13, 4.8, ncols=len(TARGETS), sharey=True)
    for ax, t in zip(axes, TARGETS):
        style(ax)
        y = np.arange(len(reps))[::-1]
        for k, (fam, c) in enumerate([("ridge", AQUA), ("gbm", ORANGE)]):
            s = res[(res.family == fam) & (res.target == t)].set_index("rep").loc[reps]
            yy = y + (0.18 if k == 0 else -0.18)
            d = s.diff_pts.to_numpy()
            ax.barh(yy, d, height=0.34, color=c, edgecolor=SURFACE, lw=1, label="Ridge regression" if k == 0 else
                    "Gradient boosting")
            ax.errorbar(d, yy, xerr=[d - s.diff_lo.to_numpy(), s.diff_hi.to_numpy() - d], fmt="none", ecolor=INK2,
                        lw=1, capsize=2.5)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(y, [REP_LABEL[r] for r in reps], fontsize=9, color=INK)
        ax.set_title(TLABEL[t], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Skill change from adding text (pts)", fontsize=8.5, color=INK2)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=9, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    top = title(fig, "Does forecast-discussion text improve in-season forecasts?",
                "Test-season skill WITH each text representation minus skill WITHOUT text (same model, same rows, "
                "Dec 1 to Mar 1 forecasts). Right of 0 = the text helped. Whiskers = 95% range from resampling test seasons.")
    fig.tight_layout(rect=(0, 0.08, 1, top))
    save(fig, "N1_text_effect_by_representation.png")


def chart_by_issue(byiss, best_rep):
    fig, axes = new_fig(13, 4.2, ncols=len(TARGETS), sharey=True)
    for ax, t in zip(axes, TARGETS):
        style(ax, grid_axis="y")
        s = byiss[(byiss.target == t)].set_index("issue").loc[ISSUES]
        x = np.arange(len(ISSUES))
        ax.bar(x, s.diff_pts, color=[BLUE if v >= 0 else GRAY for v in s.diff_pts], width=0.6, edgecolor=SURFACE)
        for xi, v in zip(x, s.diff_pts):
            ax.text(xi, max(v, 0) + 0.3, f"{v:+.1f}", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x, [i.replace(" 1", "\n1") for i in ISSUES], fontsize=8.5)
        ax.set_title(TLABEL[t], loc="left", fontsize=10, color=INK)
    axes[0].set_ylabel("Skill change from text (pts)", fontsize=8.5, color=INK2)
    top = title(fig, f"Text effect by forecast date (Ridge + {REP_LABEL[best_rep].lower()})",
                "Same comparison split by forecast date. Blue = text helped that date, grey = text hurt.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "N2_text_effect_by_date.png")


def chart_words(corr):
    s = corr.sort_values("r")
    fig, ax = new_fig(8.5, 4.2)
    style(ax)
    ax.barh(s.label, s.r, color=[BLUE if v >= 0 else ORANGE for v in s.r], height=0.6, edgecolor=SURFACE)
    for yi, v in enumerate(s.r):
        ax.text(max(v, 0) + 0.004, yi, f"{v:+.2f}", va="center", ha="left", fontsize=8.5, color=INK2)
    ax.set_xlim(min(s.r.min(), 0) - 0.02, s.r.max() + 0.03)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Correlation with next month's snowpack gain vs. normal (training seasons)", fontsize=8.5,
                  color=INK2)
    top = title(fig, "Which words come before a snowy month?",
                "How often each word group appears in the discussions (vs. that office's usual), correlated with how much "
                "more snow than normal fell in the following month. Blue = more of these words, more snow.")
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, "N3_words_before_snowy_months.png")


# ============================================================================ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(exist_ok=True)
    t0 = time.time()
    log("# Forecast-discussion text in in-season forecasts: log")
    log("")
    df, emb = build_table()
    m = df[df.has_text]
    log(f"- {len(m):,} forecast snapshots (Dec 1 - Mar 1, seasons {m.season.min()} .. {m.season.max()}) from "
        f"{m.station.nunique()} stations / {m.wfo.nunique()} offices have matching text; station normals use all "
        f"seasons back to 1982 that are before each evaluation period.")
    log("")

    # ---------------------------------------------------------------- validation: choose alpha per (rep, target)
    folds = []
    for a, b in FOLDS:
        d = add_normals(df, df.wy < a)
        fit, ev, cols = text_features(d[d.wy < a], d[d.wy.between(a, b)], emb)
        folds.append((fit, ev))
    base_feats = C.NO_CLIMATE
    val, best_alpha = [], {}
    for t in TARGETS:
        for rep in REPS:
            scores = {}
            for alpha in [10, 100, 1000]:
                ys, ps, ns = [], [], []
                for fit, ev in folds:
                    ps.append(fit_predict("ridge", alpha, t, base_feats + rep_cols(cols, rep), fit, ev))
                    ys.append(ev[t]); ns.append(ev[f"normal_{t}"])
                scores[alpha] = skill(pd.concat(ys), np.concatenate(ps), pd.concat(ns))
            best_alpha[(rep, t)] = max(scores, key=scores.get)
            val.append({"target": t, "rep": rep, "alpha": best_alpha[(rep, t)], "val_skill": scores[best_alpha[(rep, t)]]})
    val = pd.DataFrame(val)
    chosen = {t: val[val.target == t].sort_values("val_skill").iloc[-1].rep for t in TARGETS}
    # gradient boosting: same validation, one fixed configuration (from the in-season tuning)
    gval = []
    for t in TARGETS:
        for rep in REPS:
            ys, ps, ns = [], [], []
            for fit, ev in folds:
                ps.append(fit_predict("gbm", None, t, base_feats + rep_cols(cols, rep), fit, ev))
                ys.append(ev[t]); ns.append(ev[f"normal_{t}"])
            gval.append({"target": t, "rep": rep, "val_skill": skill(pd.concat(ys), np.concatenate(ps), pd.concat(ns))})
    gval = pd.DataFrame(gval)
    gchosen = {t: gval[gval.target == t].sort_values("val_skill").iloc[-1].rep for t in TARGETS}
    pd.concat([val.assign(family="ridge"), gval.assign(family="gbm")]).to_csv(OUT / "validation.csv", index=False)
    log("## Validation (Ridge, blocks 2010-11..2013-14 and 2014-15..2017-18)")
    log("| Target | " + " | ".join(REP_LABEL[r] for r in REPS) + " | Chosen |")
    log("|---|" + "---|" * (len(REPS) + 1))
    for t in TARGETS:
        v = val[val.target == t].set_index("rep")
        log(f"| {t} | " + " | ".join(f"{v.loc[r, 'val_skill']:+.1%}" for r in REPS) + f" | {REP_LABEL[chosen[t]]} |")
    log("")
    log("## Validation (Gradient boosting, same blocks)")
    log("| Target | " + " | ".join(REP_LABEL[r] for r in REPS) + " | Chosen |")
    log("|---|" + "---|" * (len(REPS) + 1))
    for t in TARGETS:
        v = gval[gval.target == t].set_index("rep")
        log(f"| {t} | " + " | ".join(f"{v.loc[r, 'val_skill']:+.1%}" for r in REPS) + f" | {REP_LABEL[gchosen[t]]} |")
    log("")

    # ---------------------------------------------------------------- test
    d = add_normals(df, df.wy <= 2018)
    fit, te, cols = text_features(d[d.wy <= 2018], d[d.wy >= 2019].reset_index(drop=True), emb)
    rows, preds = [], {}
    for fam in ["ridge", "gbm"]:
        for t in TARGETS:
            for rep in REPS:
                preds[(fam, t, rep)] = fit_predict(fam, best_alpha[(rep, t)], t, base_feats + rep_cols(cols, rep), fit, te)
            for rep in REPS:
                sk = skill(te[t], preds[(fam, t, rep)], te[f"normal_{t}"])
                base = skill(te[t], preds[(fam, t, "none")], te[f"normal_{t}"])
                (lo, hi), share = paired_diff_ci(te.season, te[t], preds[(fam, t, rep)], preds[(fam, t, "none")],
                                                 te[f"normal_{t}"])
                rows.append({"family": fam, "target": t, "rep": rep, "test_skill": sk, "diff_pts": (sk - base) * 100,
                             "diff_lo": lo * 100, "diff_hi": hi * 100, "share_resamples_text_helped": share})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "test_results.csv", index=False)
    log("## Test seasons 2018-19 .. 2025-26: skill vs. guessing the normal, and change from adding text")
    for fam in ["ridge", "gbm"]:
        log(f"### {'Ridge regression' if fam == 'ridge' else 'Gradient boosting'}")
        log("| Target | No text | " + " | ".join(REP_LABEL[r] for r in REPS[1:]) + " |")
        log("|---|---|" + "---|" * (len(REPS) - 1))
        for t in TARGETS:
            s = res[(res.family == fam) & (res.target == t)].set_index("rep")
            log(f"| {t} | {s.loc['none', 'test_skill']:+.1%} | " + " | ".join(
                f"{s.loc[r, 'diff_pts']:+.1f} pts [{s.loc[r, 'diff_lo']:+.1f}, {s.loc[r, 'diff_hi']:+.1f}]"
                + (" **(val pick)**" if (chosen if fam == "ridge" else gchosen)[t] == r else "") for r in REPS[1:]) + " |")
        log("")

    # by issue for the representation chosen most often on validation (excluding none)
    reps_nonnone = [chosen[t] for t in TARGETS if chosen[t] != "none"]
    best_rep = max(set(reps_nonnone), key=reps_nonnone.count) if reps_nonnone else "all"
    byiss = []
    for t in TARGETS:
        for iss in ISSUES:
            k = (te.issue == iss).to_numpy()
            sk_w = skill(te[t][k], preds[("ridge", t, best_rep)][k], te[f"normal_{t}"][k])
            sk_b = skill(te[t][k], preds[("ridge", t, "none")][k], te[f"normal_{t}"][k])
            byiss.append({"target": t, "issue": iss, "skill_with_text": sk_w, "skill_without": sk_b,
                          "diff_pts": (sk_w - sk_b) * 100})
    byiss = pd.DataFrame(byiss)
    byiss.to_csv(OUT / "test_by_issue.csv", index=False)
    log(f"### By forecast date (Ridge, {REP_LABEL[best_rep]})")
    log("| Target | " + " | ".join(ISSUES) + " |")
    log("|---|" + "---|" * len(ISSUES))
    for t in TARGETS:
        s = byiss[byiss.target == t].set_index("issue")
        log(f"| {t} | " + " | ".join(f"{s.loc[i, 'skill_without']:+.0%} -> {s.loc[i, 'skill_with_text']:+.0%}"
                                     for i in ISSUES) + " |")
    log("")

    # which words precede snowy months (training seasons only)
    tr = fit.copy()
    tr["gain_anom"] = tr.swe_change_next_month - tr.normal_swe_change_next_month
    corr = pd.DataFrame([{"label": k.replace("_", " "), "r": tr[f"lex_{k}"].corr(tr.gain_anom)} for k in LEXICON])
    corr.to_csv(OUT / "word_group_correlations.csv", index=False)
    log("## Word groups vs. next month's snowpack gain (training seasons, office-normalised)")
    log(", ".join(f"{r.label} {r.r:+.2f}" for r in corr.sort_values("r", ascending=False).itertuples()))
    log("")

    chart_effect(res)
    chart_by_issue(byiss, best_rep)
    chart_words(corr)
    log(f"Total runtime: {(time.time() - t0) / 60:.1f} min")
    (OUT / "nlp_inseason_log.md").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
