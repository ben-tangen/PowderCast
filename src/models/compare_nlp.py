"""Compare identical resort-model folds with and without NLP features."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed/all_resort_data_combined_with_nlp.csv'
OUT = ROOT / 'results/nlp_comparison.csv'
GEO = ['latitude', 'longitude', 'base_elevation_ft', 'top_elevation_ft', 'elevation_difference_ft']
CLIMATE = ['oni_mar_oct', 'pdo_mar_oct', 'pna_mar_oct', 'ao_mar_oct', 'nao_mar_oct']
NLP = ['afd_snow_score', 'afd_cold_score', 'afd_precip_score', 'afd_warm_score', 'afd_rain_score']
TARGETS = ['season_snowfall_in', 'season_length']
SEASONS = ['2021-2022', '2022-2023', '2023-2024']


def main():
    data = pd.read_csv(DATA)
    # Both variants must use exactly the same rows, with all four months present.
    data = data[data.season.isin(SEASONS) & (data.afd_status == 'complete')]
    data = data.dropna(subset=GEO + CLIMATE + NLP + TARGETS).reset_index(drop=True)
    if data.season.nunique() != len(SEASONS):
        raise SystemExit('Need complete NLP rows in all three recent seasons before comparing.')
    print(f'{len(data)} resort-seasons; {data.resort.nunique()} resorts; {data.afd_wfo.nunique()} forecast offices')
    print(data.groupby('season').size().to_string())
    results = []
    for target in TARGETS:
        for name, model in [('Linear Regression', LinearRegression()),
                            ('Ridge', RidgeCV(alphas=np.logspace(-3, 3, 25)))]:
            for label, features in [('geo+climate', GEO + CLIMATE), ('geo+climate+nlp', GEO + CLIMATE + NLP)]:
                prediction = cross_val_predict(make_pipeline(StandardScaler(), model),
                    data[features], data[target], cv=LeaveOneGroupOut(), groups=data.season)
                results.append({'target': target, 'model': name, 'features': label, 'n': len(data),
                    'split': 'leave-one-season-out', 'MAE': mean_absolute_error(data[target], prediction),
                    'RMSE': mean_squared_error(data[target], prediction) ** 0.5, 'R2': r2_score(data[target], prediction)})
    result = pd.DataFrame(results)
    OUT.parent.mkdir(exist_ok=True)
    result.to_csv(OUT, index=False)
    print('\n' + result.round(3).to_string(index=False))
    print(f'\nSaved {OUT}')


if __name__ == '__main__':
    main()
