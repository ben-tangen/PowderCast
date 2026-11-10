# PowderCast regional analysis

Regions are fixed by state before looking at results, and all of them are reported:
- **Pacific Northwest**: WA, OR (101 stations)
- **Sierra Nevada**: CA, NV (49 stations)
- **Northern Rockies**: ID, MT, WY (198 stations)
- **Utah & Colorado**: UT, CO (135 stations)
- **Southwest**: AZ, NM (24 stations)
- **Alaska**: AK (10 stations)
- **Mountain West (Census)**: ID, MT, WY, UT, CO, NV, AZ, NM (382 stations)

## Part A - how each region's snow years relate to the climate indices (1982-2026)
Each season gets ONE number per region: the average across its stations of peak snowpack as a % of that station's normal. Correlations use the 45 seasons (Aug-Oct index values, i.e. known before winter).
With 7 regions x 5 indices = 35 tests, about 1.8 would hit p<0.05 by pure chance, so we also mark the stricter Bonferroni threshold (p < 0.0014).

### Correlation of each index with the region's snow year (r; * p<0.05, ** Bonferroni-significant)
| Region | El Nino (ONI) | Pacific Decadal (PDO) | Pacific-N. American (PNA) | Arctic Osc. (AO) | N. Atlantic Osc. (NAO) |
|---|---|---|---|---|---|
| Pacific Northwest | -0.37* | -0.11 | +0.01 | +0.14 | +0.05 |
| Sierra Nevada | -0.06 | +0.08 | -0.01 | +0.14 | +0.15 |
| Northern Rockies | -0.37* | -0.02 | -0.05 | -0.01 | +0.07 |
| Utah & Colorado | -0.03 | +0.24 | -0.08 | +0.10 | +0.23 |
| Southwest | +0.37* | +0.45* | -0.24 | -0.04 | +0.25 |
| Alaska | -0.05 | -0.18 | -0.04 | +0.14 | +0.12 |
| Mountain West (Census) | -0.15 | +0.18 | -0.09 | +0.07 | +0.20 |

### Average snowpack (% of normal) by El Nino phase
| Region | La Nina (ONI <= -0.5) (n=10) | Neutral (n=23) | El Nino (ONI >= 0.5) (n=12) | Strong El Nino (ONI >= 1.5) (n=2) |
|---|---|---|---|---|
| Pacific Northwest | 122% | 99% | 86% | 101% |
| Sierra Nevada | 110% | 96% | 101% | 115% |
| Northern Rockies | 109% | 103% | 89% | 93% |
| Utah & Colorado | 103% | 99% | 103% | 102% |
| Southwest | 82% | 92% | 132% | 119% |
| Alaska | 103% | 101% | 94% | 93% |
| Mountain West (Census) | 105% | 101% | 97% | 99% |

Strong El Nino seasons in the data: 1997-98, 2015-16.

### Long-term trend in snowpack (% of normal per decade)
- Pacific Northwest: -5.6% per decade (p=0.113)
- Sierra Nevada: -5.4% per decade (p=0.246)
- Northern Rockies: -3.0% per decade (p=0.194)
- Utah & Colorado: -6.5% per decade (p=0.029)
- Southwest: -16.6% per decade (p=0.001)
- Alaska: +0.1% per decade (p=0.945)
- Mountain West (Census): -5.4% per decade (p=0.021)

## Part B - forecasting models trained on one region at a time
Same rules as the main experiment: train 1982-2002, rolling validation 2003-2018 (4 blocks) for every tuning choice, refit on 1982-2018, graded ONCE on 2019-2026. Skill = % better than guessing each station's normal. 'Without climate' = same tuned settings, climate indices removed.

| Region | Model | Target | Val skill | **Test skill** | Test 95% CI | Test skill without climate |
|---|---|---|---|---|---|---|
| Pacific Northwest | Ridge regression | peak_swe_in | +15.4% | **-58.1%** | [-79.7%, -17.4%] | -11.2% |
| Pacific Northwest | Ridge regression | snow_days | +14.3% | **-12.6%** | [-31.7%, +19.3%] | +0.2% |
| Pacific Northwest | Gradient boosting | peak_swe_in | +25.7% | **-25.0%** | [-49.4%, -5.0%] | -1.2% |
| Pacific Northwest | Gradient boosting | snow_days | +11.6% | **-18.8%** | [-36.8%, -1.2%] | -10.0% |
| Sierra Nevada | Ridge regression | peak_swe_in | +6.0% | **-7.1%** | [-18.4%, +3.6%] | +1.3% |
| Sierra Nevada | Ridge regression | snow_days | -0.3% | **-0.5%** | [-3.8%, +1.3%] | -0.2% |
| Sierra Nevada | Gradient boosting | peak_swe_in | +23.0% | **-12.2%** | [-42.5%, +53.8%] | +1.9% |
| Sierra Nevada | Gradient boosting | snow_days | +5.0% | **-3.1%** | [-63.0%, +24.9%] | -6.5% |
| Northern Rockies | Ridge regression | peak_swe_in | +19.1% | **-31.9%** | [-66.0%, -7.6%] | +2.9% |
| Northern Rockies | Ridge regression | snow_days | +3.7% | **-7.1%** | [-16.1%, +0.5%] | +1.3% |
| Northern Rockies | Gradient boosting | peak_swe_in | +31.7% | **-33.6%** | [-105.8%, +8.6%] | -2.1% |
| Northern Rockies | Gradient boosting | snow_days | -27.4% | **+4.1%** | [-38.0%, +21.2%] | -3.6% |
| Utah & Colorado | Ridge regression | peak_swe_in | +2.9% | **-17.3%** | [-68.3%, +1.2%] | -8.1% |
| Utah & Colorado | Ridge regression | snow_days | -2.7% | **+4.1%** | [-7.1%, +8.0%] | +0.1% |
| Utah & Colorado | Gradient boosting | peak_swe_in | +18.8% | **-25.4%** | [-89.1%, +42.5%] | -5.7% |
| Utah & Colorado | Gradient boosting | snow_days | -15.3% | **-10.2%** | [-144.9%, +31.1%] | -3.2% |
| Southwest | Ridge regression | peak_swe_in | +1.9% | **+7.7%** | [-0.8%, +15.5%] | +0.2% |
| Southwest | Ridge regression | snow_days | +1.4% | **+6.0%** | [+1.4%, +9.8%] | +1.2% |
| Southwest | Gradient boosting | peak_swe_in | +8.8% | **-3.0%** | [-54.8%, +43.7%] | -4.5% |
| Southwest | Gradient boosting | snow_days | +7.6% | **+22.1%** | [-7.3%, +34.2%] | +3.4% |
| Alaska | Ridge regression | peak_swe_in | +1.4% | **+0.9%** | [-10.4%, +7.4%] | +0.9% |
| Alaska | Ridge regression | snow_days | +8.8% | **-24.0%** | [-100.2%, +13.0%] | +2.2% |
| Alaska | Gradient boosting | peak_swe_in | +0.0% | **+0.0%** | [+0.0%, +0.0%] | +0.0% |
| Alaska | Gradient boosting | snow_days | +1.8% | **-12.2%** | [-29.2%, +6.3%] | -24.0% |
| Mountain West (Census) | Ridge regression | peak_swe_in | +12.1% | **-15.4%** | [-35.3%, -3.7%] | +1.2% |
| Mountain West (Census) | Ridge regression | snow_days | -0.8% | **+3.3%** | [-6.8%, +7.3%] | +0.7% |
| Mountain West (Census) | Gradient boosting | peak_swe_in | +8.8% | **-13.9%** | [-53.9%, +25.9%] | -0.0% |
| Mountain West (Census) | Gradient boosting | snow_days | -8.8% | **-3.5%** | [-59.5%, +17.1%] | +0.2% |

## Part C - the simplest possible El Nino model, per region
Snow year (% of normal) = a + b x El Nino strength (ONI, Aug-Oct). One input, two numbers to learn, so very little room to overfit. Fit on 1982-2018 (37 seasons), graded once on 2019-2026 (8 seasons) both for the region's average and for every individual station (station forecast = its normal x the regional %).

| Region | Learned effect (% of normal per +1 ONI) | Fit r (p) | Test skill, region average | Sensitivity: same, without 2025-26 | Test skill, stations | Above/below-normal calls right |
|---|---|---|---|---|---|---|
| Pacific Northwest | -15.5 | -0.42 (0.010) | -15.5% | +14.3% | -7.3% | 5/8 |
| Sierra Nevada | -4.0 | -0.09 (0.610) | -0.8% | +0.9% | -1.0% | 2/8 |
| Northern Rockies | -10.6 | -0.42 (0.009) | -36.1% | -32.4% | -16.7% | 3/8 |
| Utah & Colorado | -2.4 | -0.08 (0.628) | -3.7% | -1.1% | -3.0% | 1/8 |
| Southwest | +21.2 | +0.40 (0.016) | +0.3% | -11.6% | +0.4% | 5/8 |
| Alaska | -0.4 | -0.02 (0.913) | -0.3% | -0.3% | +0.7% | 5/8 |
| Mountain West (Census) | -5.3 | -0.22 (0.192) | -10.5% | -6.6% | -5.7% | 3/8 |

The 'without 2025-26' column is a sensitivity check only (2025-26 was an extreme western snow drought that no index anticipated); the headline result is the full 8-season test.

Test seasons and their ONI (Aug-Oct): 2018-19 +0.5, 2019-20 +0.3, 2020-21 -0.7, 2021-22 -0.6, 2022-23 -0.8, 2023-24 +1.5, 2024-25 -0.1, 2025-26 -0.4.
