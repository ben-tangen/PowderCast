"""Add preseason NWS Area Forecast Discussion features to PowderCast's resort data."""
import argparse
import io
import json
import os
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import nltk
import pandas as pd
import requests
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed/all_resort_data_combined_with_climate.csv'
OUTPUT = ROOT / 'data/processed/all_resort_data_combined_with_nlp.csv'
CACHE = ROOT / 'data/raw/afd_cache'
ARCHIVE = 'https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py'
MONTHS = (7, 8, 9, 10)
RECENT = {'2021-2022', '2022-2023', '2023-2024'}
WORDS = {
    'snow': {'snow', 'snowfall', 'snowy', 'flurry', 'blizzard', 'snowpack', 'sleet'},
    'cold': {'cold', 'colder', 'coldest', 'cool', 'cooler', 'cooling', 'freeze', 'freezing', 'frozen', 'frost', 'arctic', 'chilly'},
    'precip': {'precipitation', 'precip', 'storm', 'moisture', 'wet', 'wetter', 'thunderstorm'},
    'warm': {'warm', 'warmer', 'warmest', 'warming', 'mild', 'heat', 'hot', 'hotter'},
    'rain': {'rain', 'rainfall', 'rainy', 'shower', 'drizzle'},
}
FEATURES = ['afd_' + name + '_score' for name in WORDS]
SESSION = requests.Session()
SESSION.headers['User-Agent'] = os.getenv('POWDERCAST_USER_AGENT', 'PowderCast-USU academic research project')


def get(url, **kwargs):
    """Retry temporary service/network errors; avoid hammering the archive."""
    for attempt in range(3):
        try:
            response = SESSION.get(url, timeout=45, **kwargs)
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError('Unexpected request failure')


def get_office(lat, lon):
    path = CACHE / f'point_{lat:.4f}_{lon:.4f}.json'
    if path.exists():
        return json.loads(path.read_text())['office']
    response = get(f'https://api.weather.gov/points/{lat:.4f},{lon:.4f}')
    if response.status_code == 404:
        office = None  # outside NWS service area, or no forecast grid for point
    else:
        response.raise_for_status()
        office = response.json()['properties']['gridId']
        if not re.fullmatch(r'[A-Z0-9]{3}', office):
            raise ValueError(f'Unexpected forecast office: {office!r}')
    path.write_text(json.dumps({'office': office}))
    return office


# NWS AFD section headings typically start with a dot and end with ... or /.
SECTION = re.compile(r'^\s*\.([A-Z][A-Z0-9 /&-]{1,50})(?:\.{2,}|/\s*$|:\s*$)', re.M)


def extract_summary(text):
    """Prefer an explicit summary; otherwise use the first forecast narrative."""
    text = text.replace('\r', '')
    matches = list(SECTION.finditer(text))
    sections = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end():end]
        body = re.split(r'^\s*(?:&&|\$\$)\s*$', body, maxsplit=1, flags=re.M)[0]
        # Remove leading issuance timestamps often embedded in AFD sections.
        body = re.sub(r'^\s*(?:Issued at|UPDATED at)[^\n]*\n', '', body, flags=re.I)
        body = ' '.join(body.split())
        if len(re.findall(r'[A-Za-z]+', body)) >= 8:
            sections.append((match.group(1).strip(), body))
    for preferred in ('KEY MESSAGES', 'SYNOPSIS', 'SUMMARY', 'OVERVIEW'):
        for name, body in sections:
            if name.startswith(preferred):
                return preferred, body
    for name, body in sections:
        if name.startswith(('SHORT TERM', 'DISCUSSION', 'NEAR TERM', 'UPDATE', 'LONG TERM')):
            # No labeled summary: use only the first paragraph-like excerpt.
            return 'FIRST FORECAST EXCERPT', ' '.join(body.split()[:120])
    return None, ''


def get_discussion(office, year, month):
    """Sample one discussion per office/month from the first three UTC days."""
    path = CACHE / f'AFD{office}_{year}_{month:02d}.json'
    if path.exists():
        return json.loads(path.read_text())
    start = f'{year}-{month:02d}-01T00:00Z'
    end = f'{year}-{month:02d}-04T00:00Z'
    # Fetch a handful in a zip so aviation-only updates can be skipped.
    try:
        response = get(ARCHIVE, params={
            'pil': 'AFD' + office, 'fmt': 'zip', 'sdate': start,
            'edate': end, 'limit': 12, 'order': 'asc',
        })
    finally:
        time.sleep(1.05)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    if not zipfile.is_zipfile(io.BytesIO(response.content)):
        if re.search(r'no (?:results|products|data|matching)', response.text, re.I):
            return None
        raise ValueError(f'IEM returned unexpected data: {response.text[:160]!r}')
    candidates = []
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for name in sorted(archive.namelist()):
            if name.endswith('/'):
                continue
            text = archive.read(name).decode('ascii', errors='replace')
            kind, summary = extract_summary(text)
            if summary:
                candidates.append({'source': name, 'kind': kind, 'summary': summary})
    if not candidates:
        return None
    # Prefer the first actual summary to a fallback narrative excerpt.
    chosen = next((x for x in candidates if x['kind'] != 'FIRST FORECAST EXCERPT'), candidates[0])
    path.write_text(json.dumps(chosen, indent=2))
    return chosen


def nlp_setup():
    for package, resource in [('stopwords', 'corpora/stopwords'), ('wordnet', 'corpora/wordnet')]:
        try:
            nltk.data.find(resource)
        except LookupError:
            # WordNet may be stored as a zip rather than an extracted directory.
            try:
                nltk.data.find(resource + '.zip')
            except LookupError:
                if not nltk.download(package, quiet=True):
                    raise RuntimeError(f'Could not download NLTK {package}')
    return set(stopwords.words('english')) - {'no', 'not', 'nor'}, WordNetLemmatizer()


def preprocess(text, stop_words, lemmatizer):
    tokens = re.findall(r'[a-z]+', text.lower())
    return [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]


def text_features(text, stop_words, lemmatizer):
    tokens = preprocess(text, stop_words, lemmatizer)
    counts = Counter(tokens)
    total = len(tokens)
    scores = {f'afd_{name}_score': sum(counts[w] for w in words) / total if total else None
              for name, words in WORDS.items()}
    return {**scores, 'afd_word_count': total, 'afd_clean_text': ' '.join(tokens)}


def collect(office, year, stop_words, lemmatizer):
    found = []
    missing = []
    for month in MONTHS:
        try:
            item = get_discussion(office, year, month)
        except (requests.RequestException, ValueError, zipfile.BadZipFile) as exc:
            print(f'  WARN AFD{office} {year}-{month:02d}: {exc}', flush=True)
            item = None
        if item:
            found.append((month, item))
        else:
            missing.append(month)
    result = {
        'afd_months_found': len(found),
        'afd_months': ','.join(str(m) for m, _ in found),
        'afd_sources': ';'.join(x['source'] for _, x in found),
        'afd_summary_types': ';'.join(x['kind'] for _, x in found),
        'afd_status': 'complete' if len(found) == len(MONTHS) else 'partial' if found else 'no_text',
    }
    if found:
        result.update(text_features(' '.join(x['summary'] for _, x in found), stop_words, lemmatizer))
    return result, found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='Try only Alta 2023-2024; do not write CSV')
    parser.add_argument('--all-years', action='store_true', help='Include historical seasons from 1999 onward')
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    stop_words, lemmatizer = nlp_setup()
    df = pd.read_csv(DATA)
    if args.test:
        row = df[(df.resort == 'Alta Ski Area') & (df.season == '2023-2024')].iloc[0]
        office = get_office(row.latitude, row.longitude)
        print(f'{row.resort}, {row.season}: {office}', flush=True)
        if not office:
            raise RuntimeError('No NWS office found for Alta')
        result, found = collect(office, 2023, stop_words, lemmatizer)
        for month, item in found:
            print(f"\nMonth {month}: {item['kind']} ({item['source']})\n{item['summary']}")
        print('\nFeatures:', {k: v for k, v in result.items() if k != 'afd_clean_text'})
        if result['afd_status'] != 'complete':
            raise RuntimeError('Test did not retrieve all four months; inspect warnings above')
        return

    offices = {}
    office_years = {}
    additions = []
    for i, row in enumerate(df.itertuples(index=False), 1):
        year = int(row.season[:4])
        result = {'afd_status': 'not_requested'}
        if row.season not in RECENT and not (args.all_years and year >= 1999):
            additions.append(result)
            continue
        point = (row.latitude, row.longitude)
        if point not in offices:
            try:
                offices[point] = get_office(*point)
            except (requests.RequestException, KeyError, ValueError) as exc:
                print(f'[{i}/{len(df)}] WARN {row.resort}: {exc}', flush=True)
                offices[point] = 'ERROR'
        office = offices[point]
        if office == 'ERROR':
            result = {'afd_status': 'office_error'}
        elif office is None:
            result = {'afd_status': 'no_nws_grid'}
        else:
            key = (office, year)
            if key not in office_years:
                office_years[key], _ = collect(office, year, stop_words, lemmatizer)
            result = {'afd_wfo': office, **office_years[key]}
        additions.append(result)
        print(f'[{i}/{len(df)}] {row.resort} {row.season} | {office} | {result["afd_status"]}', flush=True)

    extra = pd.DataFrame(additions, index=df.index)
    for column in FEATURES + ['afd_wfo', 'afd_word_count', 'afd_clean_text', 'afd_months_found']:
        if column not in extra:
            extra[column] = None
    augmented = pd.concat([df, extra], axis=1)
    augmented.to_csv(OUTPUT, index=False)
    print('\nCoverage:')
    print(augmented['afd_status'].value_counts().to_string())
    print(f'\nSaved {len(augmented)} rows to {OUTPUT}')
    if not (augmented.afd_status == 'complete').any():
        raise SystemExit('No complete NLP rows: check network and archive errors before training.')


if __name__ == '__main__':
    main()
