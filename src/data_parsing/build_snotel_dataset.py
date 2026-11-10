"""Build a long-history station-season dataset from NRCS SNOTEL + the 5 climate indices.

Why: the resort dataset only has 3 seasons for most resorts, so the climate indices
(which are the same for everyone in a given year) can't be learned from it. SNOTEL
stations have daily snow-water data back to the early 1980s, giving ~40 seasons each.

For every long-running SNOTEL station (data from <= WY1987 and still active) we compute,
per water year (Oct 1 - Sep 30), a set of season summaries. Then each row is:

    features known by ~Nov 1 before the season            ->  targets for that season
    - station lat/lon/elevation                               - peak_swe_in    (how big a snow year; snowfall proxy)
    - LAST season's summaries at the station (prev_*)         - snow_days      (days with snow on ground; season-length proxy)
    - the 5 climate indices (Mar-Oct and Aug-Oct means,
      plus ONI trend) from the calendar year before the season

Stations within NEAR_RESORT_KM of a resort in the resort dataset are tagged with that resort.

Usage:
    .venv/Scripts/python src/data_parsing/build_snotel_dataset.py           # fetch (cached) + build
    .venv/Scripts/python src/data_parsing/build_snotel_dataset.py --offline # build from cache only

Outputs:
    data/processed/snotel_station_seasons.csv   one row per (station, season) with targets & lags
    data/processed/snotel_stations.csv          station metadata + nearest resort
    data/raw/snotel_cache/*.csv.gz              raw daily cache (git-ignored, ~40 MB)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_climate_indices import parse_oni, parse_pdo, parse_year_month_value  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
API = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1"
CACHE = ROOT / "data" / "raw" / "snotel_cache"
RESORTS = ROOT / "data" / "processed" / "all_resort_data_combined_with_climate.csv"
CLIMATE_DIR = ROOT / "data" / "raw" / "climate"
OUT_SEASONS = ROOT / "data" / "processed" / "snotel_station_seasons.csv"
OUT_STATIONS = ROOT / "data" / "processed" / "snotel_stations.csv"

FIRST_WY, LAST_WY = 1981, 2026
REQUIRE_BEGIN, REQUIRE_END = "1986-10-01", "2026-09-30"
NEAR_RESORT_KM = 40.0
BATCH = 5
SNOW_ON_GROUND_IN = 0.1   # SWE (in) that counts as "snow on the ground"
START_SWE_IN = 0.5        # SWE (in) that counts as the season having started


# --------------------------------------------------------------------------- stations
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def get_stations(offline: bool) -> pd.DataFrame:
    path = CACHE / "stations.csv"
    if offline or path.exists():
        st = pd.read_csv(path)
    else:
        r = requests.get(
            f"{API}/stations",
            params={
                "stationTriplets": "*:*:SNTL",
                "returnForecastPointMetadata": "false",
                "returnReservoirMetadata": "false",
                "returnStationElements": "false",
            },
            timeout=120,
        )
        r.raise_for_status()
        st = pd.DataFrame(r.json())[
            ["stationTriplet", "name", "stateCode", "elevation", "latitude", "longitude", "beginDate", "endDate"]
        ]
        st.to_csv(path, index=False)
    st = st[(st.beginDate <= REQUIRE_BEGIN) & (st.endDate >= REQUIRE_END)].copy()

    resorts = pd.read_csv(RESORTS).groupby("resort")[["latitude", "longitude"]].first()
    near, dist = [], []
    for _, s in st.iterrows():
        d = haversine_km(s.latitude, s.longitude, resorts.latitude.values, resorts.longitude.values)
        i = int(d.argmin())
        near.append(resorts.index[i] if d[i] <= NEAR_RESORT_KM else "")
        dist.append(round(float(d[i]), 1))
    st["nearest_resort"] = near
    st["nearest_resort_km"] = dist
    return st.reset_index(drop=True)


# --------------------------------------------------------------------------- daily data
def cache_path(triplet: str) -> Path:
    return CACHE / (triplet.replace(":", "_") + ".csv.gz")


def fetch_daily(triplets: list[str]) -> None:
    todo = [t for t in triplets if not cache_path(t).exists()]
    print(f"Fetching daily SNOTEL data for {len(todo)} stations ({len(triplets) - len(todo)} cached)")
    for i in range(0, len(todo), BATCH):
        batch = todo[i : i + BATCH]
        for attempt in range(3):
            try:
                r = requests.get(
                    f"{API}/data",
                    params={
                        "stationTriplets": ",".join(batch),
                        "elements": "WTEQ,PREC",
                        "duration": "DAILY",
                        "beginDate": f"{FIRST_WY - 1}-10-01",
                        "endDate": f"{LAST_WY}-09-30",
                    },
                    timeout=300,
                )
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print(f"  retry {attempt + 1} for batch {batch}: {e}")
                time.sleep(5 * (attempt + 1))
        else:
            print(f"  giving up on {batch}")
            continue
        got = {s["stationTriplet"]: s for s in r.json()}
        for t in batch:
            frames = []
            for el in got.get(t, {}).get("data", []):
                code = el["stationElement"]["elementCode"]
                v = pd.DataFrame(el["values"])
                if v.empty or "value" not in v:
                    continue
                frames.append(v.set_index("date")["value"].rename(code))
            df = pd.concat(frames, axis=1) if frames else pd.DataFrame(columns=["WTEQ", "PREC"])
            df.index.name = "date"
            df.to_csv(cache_path(t))
        print(f"  {min(i + BATCH, len(todo))}/{len(todo)}")


# --------------------------------------------------------------------------- season summaries
def summarize_station(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per water year with snow + precip summaries (NaN when data coverage is poor)."""
    daily = daily.copy()
    daily.index = pd.to_datetime(daily.index)
    for col in ("WTEQ", "PREC"):
        if col not in daily:
            daily[col] = np.nan
    full = pd.date_range(f"{FIRST_WY - 1}-10-01", f"{LAST_WY}-09-30", freq="D")
    daily = daily.reindex(full)
    daily["wy"] = daily.index.year + (daily.index.month >= 10)
    wy_start = pd.to_datetime((daily["wy"] - 1).astype(str) + "-10-01")
    daily["day"] = (daily.index.to_series() - wy_start).dt.days

    # PREC is accumulated precip since Oct 1; turn into daily increments, dropping resets/glitches.
    inc = daily["PREC"].diff()
    inc[(daily["day"] == 0) | (inc < 0) | (inc > 10)] = np.nan
    daily["prec_inc"] = inc

    rows = []
    for wy, g in daily.groupby("wy"):
        snow = g[g.index.month.isin([10, 11, 12, 1, 2, 3, 4, 5, 6, 7])]
        swe = snow["WTEQ"]
        row = {"wy": wy}
        if swe.notna().mean() >= 0.9:
            on = swe >= SNOW_ON_GROUND_IN
            started = swe >= START_SWE_IN
            peak_idx = swe.idxmax()
            row["peak_swe_in"] = float(swe.max())
            row["snow_days"] = int(on.sum())
            row["peak_day"] = int(snow.loc[peak_idx, "day"])
            row["start_day"] = int(snow.loc[started.idxmax(), "day"]) if started.any() else np.nan
            after = on[peak_idx:]
            row["melt_out_day"] = int(snow.loc[after[~after].index[0], "day"]) if (~after).any() else int(snow["day"].max())
            row["swe_apr1_in"] = float(g.loc[f"{wy}-04-01", "WTEQ"]) if f"{wy}-04-01" in g.index else np.nan
        pi = g["prec_inc"]
        oct_apr = pi[g.index.month.isin([10, 11, 12, 1, 2, 3, 4])]
        may_sep = pi[g.index.month.isin([5, 6, 7, 8, 9])]
        if oct_apr.notna().mean() >= 0.85:
            row["precip_oct_apr_in"] = float(oct_apr.sum())
        if may_sep.notna().mean() >= 0.85:
            row["precip_may_sep_in"] = float(may_sep.sum())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- climate indices
def climate_features() -> pd.DataFrame:
    """Per calendar year: Mar-Oct and Aug-Oct means of each index, plus ONI trend."""
    parsers = {"oni": parse_oni, "pdo": parse_pdo, "pna": parse_year_month_value,
               "ao": parse_year_month_value, "nao": parse_year_month_value}
    out = {}
    for name, parser in parsers.items():
        m = parser((CLIMATE_DIR / f"{name}.txt").read_text()).dropna(subset=["value"])
        for label, (a, b) in {"mar_oct": (3, 10), "aug_oct": (8, 10)}.items():
            w = m[m.month.between(a, b)].groupby("year")["value"].agg(["mean", "count"])
            out[f"{name}_{label}"] = w["mean"].where(w["count"] >= (b - a + 1) - 1)
        if name == "oni":
            spring = m[m.month.between(3, 5)].groupby("year")["value"].mean()
            fall = m[m.month.between(8, 10)].groupby("year")["value"].mean()
            out["oni_trend"] = fall - spring
    clim = pd.DataFrame(out).round(4)
    clim.index.name = "year"
    return clim


# --------------------------------------------------------------------------- main
def build(offline: bool) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    stations = get_stations(offline)
    print(f"{len(stations)} long-running SNOTEL stations; "
          f"{(stations.nearest_resort != '').sum()} within {NEAR_RESORT_KM:.0f} km of a resort")
    if not offline:
        fetch_daily(stations.stationTriplet.tolist())

    summaries = []
    for _, s in stations.iterrows():
        p = cache_path(s.stationTriplet)
        if not p.exists():
            continue
        summ = summarize_station(pd.read_csv(p, index_col="date"))
        summ.insert(0, "station", s.stationTriplet)
        summaries.append(summ)
    seasons = pd.concat(summaries, ignore_index=True)

    # lag features: last season's summaries at the same station
    lag_cols = ["peak_swe_in", "snow_days", "melt_out_day", "peak_day", "precip_oct_apr_in", "precip_may_sep_in"]
    prev = seasons[["station", "wy"] + lag_cols].copy()
    prev["wy"] += 1
    prev = prev.rename(columns={c: f"prev_{c}" for c in lag_cols})
    df = seasons.merge(prev, on=["station", "wy"], how="left")

    # climate indices from the calendar year the season starts in (e.g. 2023 for 2023-24)
    clim = climate_features()
    df["preseason_year"] = df["wy"] - 1
    df = df.merge(clim, left_on="preseason_year", right_index=True, how="left")

    meta = stations.rename(columns={"stationTriplet": "station", "name": "station_name", "stateCode": "state",
                                    "elevation": "elevation_ft"})
    df = df.merge(meta[["station", "station_name", "state", "latitude", "longitude", "elevation_ft",
                        "nearest_resort", "nearest_resort_km"]], on="station")
    df.insert(1, "season", (df["wy"] - 1).astype(str) + "-" + df["wy"].astype(str))
    df = df.sort_values(["station", "wy"]).reset_index(drop=True)

    meta.to_csv(OUT_STATIONS, index=False)
    df.to_csv(OUT_SEASONS, index=False)
    ok = df.dropna(subset=["peak_swe_in", "snow_days"])
    print(f"Wrote {OUT_SEASONS.name}: {len(df)} station-seasons, {len(ok)} with valid targets, "
          f"{ok.station.nunique()} stations, seasons {ok.season.min()} .. {ok.season.max()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="use cached data only")
    build(ap.parse_args().offline)
