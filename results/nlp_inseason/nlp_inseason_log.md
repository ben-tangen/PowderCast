# Forecast-discussion text in in-season forecasts: log

- Forecast discussions: 2,321 office-dates with text from 26 offices (median 5635 words per date).
- Transformer embeddings computed on cuda in 107s.
- 48,513 forecast snapshots (Dec 1 - Mar 1, seasons 2002-2003 .. 2025-2026) from 523 stations / 25 offices have matching text; station normals use all seasons back to 1982 that are before each evaluation period.

## Validation (Ridge, blocks 2010-11..2013-14 and 2014-15..2017-18)
| Target | No text | Weather-word rates | TF-IDF topics (LSA) | Transformer embeddings | All three | Chosen |
|---|---|---|---|---|---|---|
| swe_change_next_month | -7.5% | -8.9% | -9.8% | -9.6% | -11.9% | No text |
| swe_apr1_in | +43.9% | +39.7% | +39.1% | +39.9% | +35.1% | No text |
| peak_swe_in | +45.8% | +41.9% | +42.8% | +42.7% | +39.5% | No text |
| melt_out_day | +17.2% | +13.6% | +9.2% | +4.6% | +4.7% | No text |

## Validation (Gradient boosting, same blocks)
| Target | No text | Weather-word rates | TF-IDF topics (LSA) | Transformer embeddings | All three | Chosen |
|---|---|---|---|---|---|---|
| swe_change_next_month | -26.6% | -18.3% | -11.0% | -23.8% | -12.9% | TF-IDF topics (LSA) |
| swe_apr1_in | +38.6% | +36.8% | +35.8% | +30.1% | +31.8% | No text |
| peak_swe_in | +40.9% | +38.6% | +39.2% | +39.5% | +39.5% | No text |
| melt_out_day | +13.3% | +12.8% | +9.1% | +17.4% | +17.4% | All three |

## Test seasons 2018-19 .. 2025-26: skill vs. guessing the normal, and change from adding text
### Ridge regression
| Target | No text | Weather-word rates | TF-IDF topics (LSA) | Transformer embeddings | All three |
|---|---|---|---|---|---|
| swe_change_next_month | +1.5% | -1.2 pts [-6.8, +4.3] | -0.4 pts [-4.9, +3.5] | -1.1 pts [-3.4, +1.3] | -2.5 pts [-6.8, +1.7] |
| swe_apr1_in | +44.2% | +1.1 pts [-0.9, +3.8] | +2.9 pts [-0.7, +7.2] | +1.1 pts [-0.9, +3.8] | +2.2 pts [-1.2, +6.1] |
| peak_swe_in | +51.6% | +1.0 pts [-0.7, +2.7] | +2.0 pts [-2.4, +6.1] | +0.8 pts [-2.0, +3.4] | +1.4 pts [-3.1, +5.6] |
| melt_out_day | +26.2% | +0.3 pts [-2.8, +1.5] | +0.8 pts [-9.0, +4.1] | -0.7 pts [-22.4, +6.7] | -1.5 pts [-29.0, +8.0] |

### Gradient boosting
| Target | No text | Weather-word rates | TF-IDF topics (LSA) | Transformer embeddings | All three |
|---|---|---|---|---|---|
| swe_change_next_month | -11.3% | +0.0 pts [-12.8, +17.1] | +1.8 pts [-7.9, +13.8] **(val pick)** | +4.2 pts [-9.0, +22.5] | +4.0 pts [-9.8, +23.3] |
| swe_apr1_in | +31.8% | +5.6 pts [-1.0, +11.9] | +3.0 pts [+0.3, +6.4] | +4.1 pts [+0.6, +11.5] | +4.5 pts [+1.8, +10.8] |
| peak_swe_in | +37.6% | +6.0 pts [-0.9, +10.1] | +4.7 pts [+1.9, +7.1] | +3.4 pts [-1.5, +9.1] | +8.0 pts [+4.4, +11.8] |
| melt_out_day | +14.6% | +4.7 pts [+1.0, +11.6] | +3.2 pts [-12.0, +9.4] | +7.7 pts [+3.9, +18.4] | +6.7 pts [-0.4, +15.1] **(val pick)** |

### By forecast date (Ridge, All three)
| Target | Dec 1 | Jan 1 | Feb 1 | Mar 1 |
|---|---|---|---|---|
| swe_change_next_month | +5% -> +0% | -7% -> -13% | -3% -> +0% | +7% -> +3% |
| swe_apr1_in | +25% -> +30% | +23% -> +24% | +52% -> +54% | +77% -> +78% |
| peak_swe_in | +29% -> +33% | +32% -> +32% | +62% -> +63% | +83% -> +83% |
| melt_out_day | +14% -> +14% | +18% -> +18% | +31% -> +23% | +43% -> +44% |

## Word groups vs. next month's snowpack gain (training seasons, office-normalised)
snow level +0.11, rain +0.09, heavy +0.05, snow +0.04, cold +0.02, storm +0.02, warm +0.01, dry -0.07

Total runtime: 3.9 min