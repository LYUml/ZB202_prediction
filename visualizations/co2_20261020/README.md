# One-hour CO₂ forecast gallery

The frozen TCN ensemble achieved a mean absolute error of **6.57 ppm**, compared with **8.32 ppm** for persistence (21.1% lower MAE). The October 16–20 confirmation period contains 1,140 overlapping forecast windows and 61,370 observed labels. Concentrations ranged from about 280 to 721 ppm. These results describe this four-day period.

[Metrics by sensor and horizon](data/metrics.csv) · [Heatmap values](data/horizon_sensor_mae.csv) · [Observations](data/real_co2_confirmation.csv) · [Provenance](data/provenance.json)

## Observed CO₂

Five sensor traces on the five-minute grid. Gaps mark missing observations.

![Observed CO₂](figures/fig_co2_trend.png)

[PDF](figures/fig_co2_trend.pdf)

## Forecasts and observations

AM103_05, October 18, 12:00–15:00 UTC+8. The upper panel shows 30-minute forecasts and observations. The lower panel shows signed errors.

![Forecasts and observations](figures/fig_prediction_overlay.png)

[PDF](figures/fig_prediction_overlay.pdf)

## Error by forecast horizon

Both methods use the same observed labels at each horizon.

![Error by forecast horizon](figures/fig_horizon_error.png)

[PDF](figures/fig_horizon_error.pdf)

## Error by sensor

The TCN reduced MAE at four sites. AM308_01 had fewer observations and slightly higher MAE than persistence.

![Error by sensor](figures/fig_sensor_error.png)

[PDF](figures/fig_sensor_error.pdf)

## Sensor and horizon matrix

Cells show TCN MAE in ppm. Darker cells have larger errors.

![Sensor and horizon matrix](figures/fig_error_heatmap.png)

[PDF](figures/fig_error_heatmap.pdf)

## Signed errors

Negative values indicate underprediction. The distribution includes the full observed range.

![Signed errors](figures/fig_residual_distribution.png)

[PDF](figures/fig_residual_distribution.pdf)

## One-hour forecast agreement

Each point pairs an observation with a 60-minute forecast. The diagonal indicates exact agreement.

![One-hour forecast agreement](figures/fig_prediction_scatter.png)

[PDF](figures/fig_prediction_scatter.pdf)

## Reproduce the gallery

Install the [plotting dependencies](requirements.txt) and run `python generate.py` from this directory. The generator verifies the frozen prediction archive hash and recomputes the metrics before plotting. Restore the local confirmation run referenced in the provenance file before rendering. The CSV fraction within 10 ppm is a descriptive tolerance.

[Generator](generate.py) · [Figure scripts](scripts/) · [Original figure plan](PAPER_PLAN.md)
