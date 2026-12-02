"""Download NWS Area Forecast Discussions (AFDs) for the in-season NLP experiment.

For every SNOTEL station we find its NWS forecast office (WFO), then for each office, water year 2003-2026 and forecast
date (Dec 1, Jan 1, Feb 1, Mar 1) we collect every AFD issued in the 3 days BEFORE the forecast date. These describe
the weather expected over the next ~7 days (incoming storms, ridges, snow levels), which is information the snowpack
measurements on the forecast date do not contain yet.

Only the forecast narrative is kept: product headers, AVIATION / FIRE WEATHER / MARINE / HYDROLOGY / CLIMATE sections,
watch-warning lists and forecaster signatures are removed.

Usage:  .venv/Scripts/python src/data_parsing/build_afd_inseason.py
Output: data/processed/snotel_station_wfo.csv            station -> office
        data/raw/afd_inseason_cache/                     one cleaned text file per office x date (git-ignored)
        data/processed/afd_inseason_index.csv            office, wy, issue, n_products, n_words
"""

from __future__ import annotations

import io
import json
import re
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
STATIONS = ROOT / "data" / "processed" / "snotel_stations.csv"
CACHE = ROOT / "data" / "raw" / "afd_inseason_cache"
WFO_OUT = ROOT / "data" / "processed" / "snotel_station_wfo.csv"
INDEX_OUT = ROOT / "data" / "processed" / "afd_inseason_index.csv"
ARCHIVE = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
ISSUES = {"Dec 1": 12, "Jan 1": 1, "Feb 1": 2, "Mar 1": 3}
WYS = range(2003, 2027)
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "PowderCast-USU academic research project"

DROP_SECTIONS = re.compile(r"^(AVIATION|FIRE WEATHER|FIRE|MARINE|HYDROLOGY|CLIMATE|AIR QUALITY|EQUIPMENT|"
                           r"[A-Z]{3} WATCHES|WATCHES|.*WARNINGS|.*ADVISORIES|PRELIMINARY POINT|TIDES)", re.I)
SECTION = re.compile(r"^\s*\.([A-Z][^\n.]{1,80}?)\.{3}", re.M)  # e.g. ".SHORT TERM (Through 12Z Tuesday)..."


def get(url, **kw):
    for attempt in range(4):
        try:
            r = SESSION.get(url, timeout=60, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            return r
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def station_offices() -> pd.DataFrame:
    path = CACHE / "points.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    st = pd.read_csv(STATIONS)
    for i, r in enumerate(st.itertuples()):
        if r.station in cache:
            continue
        resp = get(f"https://api.weather.gov/points/{r.latitude:.4f},{r.longitude:.4f}")
        cache[r.station] = resp.json()["properties"]["gridId"] if resp.status_code == 200 else None
        time.sleep(0.2)
        if i % 50 == 0:
            path.write_text(json.dumps(cache))
            print(f"  offices: {i}/{len(st)}", flush=True)
    path.write_text(json.dumps(cache))
    st["wfo"] = st.station.map(cache)
    st[["station", "wfo"]].to_csv(WFO_OUT, index=False)
    return st


def clean(product: str) -> str:
    """Keep the forecast narrative of one AFD."""
    text = product.replace("\r", "")
    starts = list(SECTION.finditer(text))
    keep = []
    for i, m in enumerate(starts):
        name = m.group(1).strip()
        body = text[m.end(): starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        body = re.split(r"^\s*(?:&&|\$\$)\s*$", body, maxsplit=1, flags=re.M)[0]
        if DROP_SECTIONS.match(name):
            continue
        keep.append(body)
    out = " ".join(" ".join(keep).split())
    return re.sub(r"\b(?:issued at|updated at)\b[^.]*?\d{3,4} ?(?:am|pm) [a-z]{3}\b", " ", out, flags=re.I)


def fetch(wfo: str, wy: int, label: str, month: int):
    path = CACHE / f"{wfo}_{wy}_{label.replace(' ', '')}.txt"
    if path.exists():
        return path
    year = wy - 1 if month >= 10 else wy
    end = pd.Timestamp(f"{year}-{month:02d}-01")
    start = end - pd.Timedelta(days=3)
    r = get(ARCHIVE, params={"pil": f"AFD{wfo}", "fmt": "zip", "limit": 40, "order": "asc",
                             "sdate": start.strftime("%Y-%m-%dT00:00Z"), "edate": end.strftime("%Y-%m-%dT00:00Z")})
    time.sleep(0.5)
    texts = []
    if r.status_code == 200 and zipfile.is_zipfile(io.BytesIO(r.content)):
        z = zipfile.ZipFile(io.BytesIO(r.content))
        for name in sorted(z.namelist()):
            t = clean(z.read(name).decode("ascii", errors="replace"))
            if len(t.split()) >= 20:
                texts.append(t)
    path.write_text(json.dumps({"n_products": len(texts), "text": "\n".join(texts)}))
    return path


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    st = station_offices()
    offices = sorted(st.wfo.dropna().unique())
    print(f"{st.wfo.notna().sum()} stations mapped to {len(offices)} offices: {', '.join(offices)}", flush=True)
    rows, n, total = [], 0, len(offices) * len(WYS) * len(ISSUES)
    for wfo in offices:
        for wy in WYS:
            for label, month in ISSUES.items():
                d = json.loads(fetch(wfo, wy, label, month).read_text())
                rows.append({"wfo": wfo, "wy": wy, "issue": label, "n_products": d["n_products"],
                             "n_words": len(d["text"].split())})
                n += 1
                if n % 200 == 0:
                    print(f"  discussions: {n}/{total}", flush=True)
    idx = pd.DataFrame(rows)
    idx.to_csv(INDEX_OUT, index=False)
    print(f"Done: {len(idx)} office-dates, {(idx.n_products > 0).mean():.0%} with text, "
          f"median {idx.n_words.median():.0f} words")


if __name__ == "__main__":
    main()
