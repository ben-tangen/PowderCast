"""Build the in-season (month-to-month) forecasting dataset from the cached daily SNOTEL data.

One row = one station x one season x one forecast ISSUE DATE (Nov 1, Dec 1, Jan 1, Feb 1, Mar 1, Apr 1).
Nov 1 is the "before the season" forecast, so skill can be compared month by month from the pre-season start.
Every feature uses only information available on the issue date, which is how NRCS water-supply forecasts are made.

Features (as of the issue date)
  swe_now_in            snow-water equivalent on the ground (in)
  swe_15d_ago_in, swe_30d_ago_in, swe_max_to_date_in
  precip_to_date_in     water-year precipitation since Oct 1 (in)
  precip_last30_in      precipitation in the 30 days before the issue date
  snow_days_to_date     days so far with >= 0.1 in SWE on the ground
  started_day           day of season (since Oct 1) the snowpack first reached 0.5 in (NaN if not yet)
  <index>_latest        latest monthly climate index value published by the issue date:
                        PDO/PNA/AO/NAO from the previous month, ONI from two months back (a 3-month mean
                        centred on month m needs month m+1's data)
Season-level context copied from snotel_station_seasons.csv: location, elevation, Aug-Oct climate indices.

Targets (from snotel_station_seasons.csv)
  swe_apr1_in   April 1 SWE (the classic NRCS target; only forecast from Dec-Mar issue dates)
  peak_swe_in   season peak SWE
  melt_out_day  day of season (since Oct 1) the snowpack melts out = "end of season"

Usage:   .venv/Scripts/python src/data_parsing/build_inseason_dataset.py
Needs:   data/raw/snotel_cache/ (created by build_snotel_dataset.py) and data/processed/snotel_station_seasons.csv
Output:  data/processed/snotel_inseason.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_climate_indices import parse_oni, parse_pdo, parse_year_month_value  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "raw" / "snotel_cache"
SEASONS = ROOT / "data" / "processed" / "snotel_station_seasons.csv"
CLIMATE_DIR = ROOT / "data" / "raw" / "climate"
OUT = ROOT / "data" / "processed" / "snotel_inseason.csv"

# issue date -> (month, day-of-season since Oct 1 in a non-leap year is computed per season)
ISSUES = {"Nov 1": 11, "Dec 1": 12, "Jan 1": 1, "Feb 1": 2, "Mar 1": 3, "Apr 1": 4}
SNOW_ON_GROUND_IN = 0.1
START_SWE_IN = 0.5


def monthly_indices() -> dict[str, pd.Series]:
    parsers = {"oni": parse_oni, "pdo": parse_pdo, "pna": parse_year_month_value,
               "ao": parse_year_month_value, "nao": parse_year_month_value}
    out = {}
    for name, parser in parsers.items():
        m = parser((CLIMATE_DIR / f"{name}.txt").read_text()).dropna(subset=["value"])
        out[name] = m.set_index(["year", "month"])["value"]
    return out


def latest_index(series: pd.Series, year: int, month: int, lag: int) -> float:
    """Index value for (year, month) minus `lag` months."""
    y, m = year, month - lag
    while m <= 0:
        m += 12
        y -= 1
    return float(series.get((y, m), np.nan))


def value_near(swe: pd.Series, date: pd.Timestamp, window: int = 3) -> float:
    """SWE on `date`, or the nearest non-missing value within +/- `window` days."""
    sub = swe.loc[date - pd.Timedelta(days=window): date + pd.Timedelta(days=window)].dropna()
    if sub.empty:
        return np.nan
    return float(sub.iloc[np.argmin(np.abs((sub.index - date).days))])


def station_rows(station: str, daily: pd.DataFrame, wys: list[int]) -> list[dict]:
    daily = daily.copy()
    daily.index = pd.to_datetime(daily.index)
    for col in ("WTEQ", "PREC"):
        if col not in daily:
            daily[col] = np.nan
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
    swe = daily["WTEQ"]
    # PREC is accumulated since Oct 1 -> daily increments, drop resets/glitches
    inc = daily["PREC"].diff()
    inc[(daily.index.month == 10) & (daily.index.day == 1)] = np.nan
    inc[(inc < 0) | (inc > 10)] = np.nan

    rows = []
    for wy in wys:
        start = pd.Timestamp(f"{wy - 1}-10-01")
        for label, month in ISSUES.items():
            issue = pd.Timestamp(f"{wy - 1 if month >= 10 else wy}-{month:02d}-01")
            if issue > swe.index.max() or start < swe.index.min():
                continue
            season = swe.loc[start: issue - pd.Timedelta(days=1)]
            pinc = inc.loc[start: issue - pd.Timedelta(days=1)]
            if season.notna().mean() < 0.85:
                continue
            now = value_near(swe, issue)
            if np.isnan(now):
                continue
            started = season[season >= START_SWE_IN]
            rows.append({
                "station": station, "wy": wy, "issue": label, "issue_day": (issue - start).days,
                "swe_now_in": now,
                "swe_15d_ago_in": value_near(swe, issue - pd.Timedelta(days=15)),
                "swe_30d_ago_in": value_near(swe, issue - pd.Timedelta(days=30)),
                "swe_max_to_date_in": float(np.nanmax([season.max(), now])),
                "precip_to_date_in": float(pinc.sum()) if pinc.notna().mean() >= 0.85 else np.nan,
                "precip_last30_in": float(pinc.iloc[-30:].sum()) if pinc.iloc[-30:].notna().mean() >= 0.8 else np.nan,
                "snow_days_to_date": int((season >= SNOW_ON_GROUND_IN).sum()),
                "started_day": float((started.index[0] - start).days) if len(started) else np.nan,
            })
    return rows


def main():
    seasons = pd.read_csv(SEASONS)
    stations = seasons.station.unique()
    idx = monthly_indices()
    all_rows = []
    for i, st in enumerate(stations):
        p = CACHE / (st.replace(":", "_") + ".csv.gz")
        if not p.exists():
            continue
        wys = sorted(seasons.loc[seasons.station == st, "wy"].unique())
        all_rows += station_rows(st, pd.read_csv(p, index_col="date"), wys)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(stations)} stations", flush=True)
    df = pd.DataFrame(all_rows)

    # latest published monthly index values (see module docstring for the lags)
    month_of = {label: m for label, m in ISSUES.items()}
    for name, lag in {"oni": 2, "pdo": 1, "pna": 1, "ao": 1, "nao": 1}.items():
        df[f"{name}_latest"] = [
            latest_index(idx[name], wy - 1 if month_of[iss] >= 10 else wy, month_of[iss], lag)
            for wy, iss in zip(df.wy, df.issue)
        ]

    keep = ["station", "wy", "season", "swe_apr1_in", "peak_swe_in", "melt_out_day", "snow_days", "peak_day",
            "oni_aug_oct", "pdo_aug_oct", "pna_aug_oct", "ao_aug_oct", "nao_aug_oct",
            "station_name", "state", "latitude", "longitude", "elevation_ft", "nearest_resort", "nearest_resort_km"]
    df = df.merge(seasons[keep], on=["station", "wy"], how="left")
    df = df.sort_values(["station", "wy", "issue_day"]).reset_index(drop=True)
    df.to_csv(OUT, index=False)
    ok = df.dropna(subset=["peak_swe_in"])
    print(f"Wrote {OUT.name}: {len(df):,} rows ({len(ok):,} with targets), {df.station.nunique()} stations, "
          f"issue dates {list(ISSUES)}")


if __name__ == "__main__":
    main()
