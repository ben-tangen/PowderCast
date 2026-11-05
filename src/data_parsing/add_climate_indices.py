#!/usr/bin/env python3
"""
add_climate_indices.py

Add pre-season climate columns (ONI, PDO, PNA, AO, NAO) to all_resort_data_combined.csv.

For every row, each index is the average of its monthly values over a window of months
(default March-November) of the season's START year. So the 2021-2022 season gets the
March-November 2021 average:

    oni_mar_nov, pdo_mar_nov, pna_mar_nov, ao_mar_nov, nao_mar_nov

Season year comes from the `season` column ("2021-2022" -> 2021), falling back to
`season_start_year` where `season` is missing.

Usage
-----
    python add_climate_indices.py                            # find the CSV, write *_with_climate.csv
    python add_climate_indices.py --input data/processed/all_resort_data_combined.csv
    python add_climate_indices.py --in-place                 # overwrite the input instead
    python add_climate_indices.py --start-month 3 --end-month 10
    python add_climate_indices.py --url nao=/path/to/nao.txt # use a local file / different URL
    python add_climate_indices.py --offline                  # use cached downloads only

Outputs
-------
    <input>_with_climate.csv                the resort table + 5 new columns
    data/processed/climate_indices_<window>.csv   the year-by-year averages (+ month counts)

Notes on the sources
--------------------
  ONI  is published as overlapping 3-month averages (DJF, JFM, ... NDJ). Each is assigned to
       its CENTER month (FMA -> March ... OND -> November), so "March-November" uses the
       FMA..OND values. (The OND value therefore includes December data.)
  PDO  one row per year, 12 monthly columns; a value of +/-99.99 means missing.
  PNA / AO / NAO   "year month value" rows. (The NAO URL in the original request was a
       copy of the PNA URL; the real NAO file is norm.nao.monthly.b5001.current.ascii.)
A year is only averaged if it has every month in the window (--min-months to relax), so an
in-progress year such as 2026 comes out empty rather than as a misleading partial average.

Requires: pandas, numpy, requests
"""
from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger("climate")

CACHE_DIR = Path("data/raw/climate")
PROCESSED_DIR = Path("data/processed")
INPUT_NAME = "all_resort_data_combined.csv"
INPUT_CANDIDATES = [Path("data/processed") / INPUT_NAME, Path("data") / INPUT_NAME,
                    Path(INPUT_NAME), Path("/data/processed") / INPUT_NAME,
                    Path("/data/raw") / INPUT_NAME]
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ski-dataset-builder/1.0; research use)"}

MONTH_ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MISSING_ABS = 90.0          # |value| >= 90 is a missing-data sentinel (99.99, -99.9, ...)
MIN_VALID_MONTHS = 24       # a parse that yields fewer values than this is treated as a failure


# --------------------------------------------------------------------------- #
# 1. Parsers -> DataFrame[year, month, value]
# --------------------------------------------------------------------------- #
def _num(token: str) -> float:
    """float() that also reads '0.56906E+00', and turns junk / sentinels into NaN."""
    try:
        value = float(token)
    except ValueError:
        return np.nan
    return np.nan if abs(value) >= MISSING_ABS else value


def _frame(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["year", "month", "value"])
    return df.drop_duplicates(["year", "month"], keep="last").reset_index(drop=True)


_YEAR = re.compile(r"\d{4}")
_MONTH = re.compile(r"\d{1,2}")
# 3-month ONI season -> its center month. YR in the file is the year of that center month
# (DJF 1950 is Dec 1949-Feb 1950, centered on Jan 1950; NDJ 1950 is centered on Dec 1950).
_ONI_CENTER = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
               "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}


def parse_oni(text: str) -> pd.DataFrame:
    """' SEAS  YR   TOTAL   ANOM' rows, e.g. '  MAM 2021  27.07  -0.56'. Uses the ANOM column."""
    rows = []
    for line in text.splitlines():
        p = line.split()
        if len(p) >= 4 and p[0].upper() in _ONI_CENTER and _YEAR.fullmatch(p[1]):
            rows.append((int(p[1]), _ONI_CENTER[p[0].upper()], _num(p[3])))
    return _frame(rows)


def parse_year_month_value(text: str) -> pd.DataFrame:
    """Headerless ' 1950    1   -2.3400' rows (PNA, AO, NAO). Handles 0.56906E+00 notation."""
    rows = []
    for line in text.splitlines():
        p = line.split()
        if (len(p) >= 3 and _YEAR.fullmatch(p[0]) and _MONTH.fullmatch(p[1])
                and 1 <= int(p[1]) <= 12):
            rows.append((int(p[0]), int(p[1]), _num(p[2])))
    return _frame(rows)


def parse_pdo(text: str) -> pd.DataFrame:
    """
    One row per year ('1854  -0.35  0.12 ...' with up to 12 monthly values; a partial last
    year just has fewer). Header/blank lines are skipped, extra columns past 12 ignored.
    A 'year month value' layout is also accepted, in case NOAA ever changes the file.
    """
    rows = []
    for line in text.splitlines():
        p = line.split()
        if not p or not _YEAR.fullmatch(p[0]) or len(p) < 2:
            continue
        year = int(p[0])
        if len(p) == 3 and _MONTH.fullmatch(p[1]) and 1 <= int(p[1]) <= 12:
            rows.append((year, int(p[1]), _num(p[2])))                  # long layout
            continue
        for month, token in enumerate(p[1:13], start=1):               # wide layout
            rows.append((year, month, _num(token)))
    return _frame(rows)


# name -> (default source, parser)
SOURCES = {
    "oni": ("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt", parse_oni),
    "pdo": ("https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat", parse_pdo),
    "pna": ("https://www.cpc.ncep.noaa.gov/products/precip/CWlink/pna/"
            "norm.pna.monthly.b5001.current.ascii", parse_year_month_value),
    "ao": ("https://www.cpc.ncep.noaa.gov/products/precip/CWlink/daily_ao_index/"
           "monthly.ao.index.b50.current.ascii", parse_year_month_value),
    "nao": ("https://www.cpc.ncep.noaa.gov/products/precip/CWlink/pna/"
            "norm.nao.monthly.b5001.current.ascii", parse_year_month_value),
}


# --------------------------------------------------------------------------- #
# 2. Download (with cache fallback) and load
# --------------------------------------------------------------------------- #
def fetch_text(source: str, cache_path: Path, offline: bool = False,
               session=None, timeout: int = 30) -> str:
    """
    `source` is a URL or a local file path. URLs are downloaded fresh (index files are
    updated monthly) and cached; if the download fails the cached copy is used instead.
    """
    if "://" not in source:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No such file: {source}")
        return path.read_text(encoding="utf-8", errors="replace")

    cache_path = Path(cache_path)
    if offline:
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8", errors="replace")
        raise FileNotFoundError(f"--offline was given but there is no cached copy at {cache_path}")

    session = session or requests.Session()
    error: Exception | None = None
    for attempt in range(3):
        try:
            resp = session.get(source, timeout=timeout, headers=HEADERS)
            resp.raise_for_status()
            text = resp.content.decode("utf-8", errors="replace")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(text, encoding="utf-8")
            return text
        except requests.RequestException as exc:
            error = exc
            time.sleep(2 ** attempt)
    if cache_path.exists():
        log.warning("Download failed (%s); using cached copy %s", error, cache_path)
        return cache_path.read_text(encoding="utf-8", errors="replace")
    raise RuntimeError(f"Couldn't download {source} ({error}) and there is no cached copy. "
                       "Check the URL, or download the file yourself and pass "
                       "--url NAME=/path/to/file.")


def load_index(name: str, source: str, parser, cache_dir: Path = CACHE_DIR,
               offline: bool = False, session=None) -> pd.DataFrame:
    text = fetch_text(source, Path(cache_dir) / f"{name}.txt", offline, session)
    monthly = parser(text)
    valid = int(monthly["value"].notna().sum())
    if valid < MIN_VALID_MONTHS:
        preview = " | ".join(text.strip().splitlines()[:3])[:200]
        raise ValueError(f"{name.upper()}: only {valid} monthly values could be parsed from "
                         f"{source}. The file format may have changed. Starts with: {preview!r}")
    log.info("%-3s %5d monthly values, %d-%02d to %d-%02d", name.upper(), valid,
             *monthly.dropna().iloc[[0, -1]][["year", "month"]].to_numpy().ravel().tolist())
    return monthly


# --------------------------------------------------------------------------- #
# 3. Window averages
# --------------------------------------------------------------------------- #
def column_name(index: str, start_month: int, end_month: int) -> str:
    return f"{index}_{MONTH_ABBR[start_month - 1]}_{MONTH_ABBR[end_month - 1]}"


def window_means(monthly: pd.DataFrame, start_month: int, end_month: int,
                 min_months: int) -> pd.DataFrame:
    """Per-year mean over the month window, NaN unless at least `min_months` months exist."""
    sub = monthly[monthly["month"].between(start_month, end_month)].dropna(subset=["value"])
    g = sub.groupby("year")["value"].agg(mean="mean", n="count")
    g.loc[g["n"] < min_months, "mean"] = np.nan
    return g


def build_annual_table(monthly_by_index: dict[str, pd.DataFrame], start_month: int = 3,
                       end_month: int = 11, min_months: int | None = None) -> pd.DataFrame:
    """Rows = year; columns = <index>_<win> (the average) and <index>_<win>_n (months used)."""
    if not 1 <= start_month <= end_month <= 12:
        raise ValueError("Need 1 <= start-month <= end-month <= 12 (the window can't wrap the year).")
    needed = end_month - start_month + 1 if min_months is None else min_months
    values, counts = {}, {}
    for name, monthly in monthly_by_index.items():
        col = column_name(name, start_month, end_month)
        g = window_means(monthly, start_month, end_month, needed)
        values[col] = g["mean"].round(4)
        counts[f"{col}_n"] = g["n"]
    annual = pd.DataFrame(values).join(pd.DataFrame(counts), how="outer")
    annual.index = annual.index.astype("int64")
    annual.index.name = "year"
    return annual.sort_index()


# --------------------------------------------------------------------------- #
# 4. Attach to the resort table
# --------------------------------------------------------------------------- #
_SEASON_RE = re.compile(r"^\s*(\d{4})\s*[-/\u2013]\s*(\d{2,4})\s*$")


def season_years(df: pd.DataFrame) -> pd.Series:
    """Start year of each row's season (2021 for '2021-2022'), as nullable Int64."""
    if "season" not in df.columns and "season_start_year" not in df.columns:
        raise ValueError("The input needs a 'season' column (e.g. '2021-2022') or a "
                         f"'season_start_year' column. Columns found: {list(df.columns)}")
    years = pd.Series(pd.NA, index=df.index, dtype="Int64")
    if "season" in df.columns:
        parsed = df["season"].astype("string").str.extract(_SEASON_RE)[0]
        years = pd.to_numeric(parsed, errors="coerce").astype("Int64")
    if "season_start_year" in df.columns:
        explicit = pd.to_numeric(df["season_start_year"], errors="coerce").astype("Int64")
        clash = years.notna() & explicit.notna() & (years != explicit)
        if clash.any():
            log.warning("%d row(s) have a season_start_year that disagrees with `season`; "
                        "using `season`", int(clash.sum()))
        years = years.fillna(explicit)
    if years.isna().any():
        log.warning("%d row(s) have no readable season year; their climate values will be empty",
                    int(years.isna().sum()))
    return years


def add_climate_columns(df: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    value_cols = [c for c in annual.columns if not c.endswith("_n")]
    out = df.drop(columns=[c for c in value_cols if c in df.columns])     # safe to re-run
    out = out.assign(_year=season_years(df))
    out = out.merge(annual[value_cols], left_on="_year", right_index=True,
                    how="left", validate="many_to_one").drop(columns="_year")
    out = out.reset_index(drop=True)
    if len(out) != len(df):
        raise RuntimeError("Row count changed during the merge - this should never happen.")

    years = season_years(df).reset_index(drop=True)
    for col in value_cols:
        missing = out[col].isna()
        if missing.any():
            bad_years = sorted({int(y) for y in years[missing].dropna()})
            log.warning("%s: no value for %d of %d rows (season start years: %s)",
                        col, int(missing.sum()), len(out), bad_years or "unreadable season")
    return out


# --------------------------------------------------------------------------- #
# 5. Orchestration + CLI
# --------------------------------------------------------------------------- #
def find_input(explicit: str | None = None) -> Path:
    candidates = [Path(explicit)] if explicit else INPUT_CANDIDATES
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Couldn't find {INPUT_NAME}. Tried: "
                            + ", ".join(map(str, candidates)) + ". Pass --input PATH.")


def run(input_path: Path, output_path: Path, start_month: int = 3, end_month: int = 11,
        min_months: int | None = None, sources: dict[str, str] | None = None,
        cache_dir: Path = CACHE_DIR, offline: bool = False, session=None,
        annual_path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(input_path)
    if "hemisphere" in df.columns and (df["hemisphere"] == "S").any():
        log.warning("The input has Southern Hemisphere rows. The %s-%s window assumes a "
                    "Northern Hemisphere season, so check those rows.",
                    MONTH_ABBR[start_month - 1], MONTH_ABBR[end_month - 1])

    monthly = {}
    for name, (default_url, parser) in SOURCES.items():
        source = (sources or {}).get(name, default_url)
        monthly[name] = load_index(name, source, parser, cache_dir, offline, session)

    annual = build_annual_table(monthly, start_month, end_month, min_months)
    out = add_climate_columns(df, annual)

    out.to_csv(output_path, index=False)
    n_cols = sum(not c.endswith("_n") for c in annual.columns)
    log.info("Wrote %s (%d rows, %d climate columns)", output_path, len(out), n_cols)
    if annual_path:
        Path(annual_path).parent.mkdir(parents=True, exist_ok=True)
        annual.to_csv(annual_path)
        log.info("Wrote %s", annual_path)
    return out, annual


def main() -> None:
    ap = argparse.ArgumentParser(description="Add ONI/PDO/PNA/AO/NAO window averages to the resort CSV.")
    ap.add_argument("--input", help=f"path to {INPUT_NAME} (default: searches data/processed/ etc.)")
    ap.add_argument("--output", help="where to write the result (default: <input>_with_climate.csv)")
    ap.add_argument("--in-place", action="store_true", help="overwrite the input file instead")
    ap.add_argument("--start-month", type=int, default=3, help="first month of the window (default 3 = March)")
    ap.add_argument("--end-month", type=int, default=11, help="last month of the window (default 11 = November)")
    ap.add_argument("--min-months", type=int, help="months required to average a year (default: whole window)")
    ap.add_argument("--url", action="append", default=[], metavar="NAME=URL_OR_PATH",
                    help="override a source, e.g. --url nao=https://... or --url pdo=./pdo.dat")
    ap.add_argument("--offline", action="store_true", help="use cached downloads only")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    overrides = {}
    for item in args.url:
        name, _, value = item.partition("=")
        if name.lower() not in SOURCES or not value:
            ap.error(f"--url expects NAME=URL_OR_PATH with NAME in {sorted(SOURCES)}; got {item!r}")
        overrides[name.lower()] = value

    src = find_input(args.input)
    dest = src if args.in_place else Path(args.output) if args.output else \
        src.with_name(src.stem + "_with_climate.csv")
    window = f"{MONTH_ABBR[args.start_month - 1]}_{MONTH_ABBR[args.end_month - 1]}"
    try:
        out, annual = run(src, dest, args.start_month, args.end_month, args.min_months,
                          overrides, offline=args.offline,
                          annual_path=PROCESSED_DIR / f"climate_indices_{window}.csv")
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"ERROR: {exc}")

    cols = [c for c in annual.columns if not c.endswith("_n")]
    print(f"\nAdded {cols} to {len(out)} rows -> {dest}")
    print(out[["season", *cols]].drop_duplicates("season").head(8).to_string(index=False)
          if "season" in out.columns else out[cols].head())


if __name__ == "__main__":
    main()
