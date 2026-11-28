# ZB202 room forecasting

Forecast CO₂, temperature and relative humidity at five indoor sensors every five minutes for the next 24 hours. The rolling forecast includes a point estimate and an empirically calibrated interval for each step. The first two hours use the verified mass-balance CO₂ model and temperature and humidity persistence. A separate simulator explores ventilation scenarios under assumed equipment settings.

## Documentation

- [Methodology](docs/methodology.md) — how the forecasts use measurements, physical balances, activity signals and uncertainty intervals.
- [Model performance](<reports/2026-11-28 report.md>) — candidate errors, interval coverage and performance after activity signals.

## Repository layout

```text
configs/           Experiment protocols and simulated equipment settings
data/              Raw snapshots, processed observations and synthetic data
docs/              Forecast methods, operating instructions and assumptions
reports/           Model performance comparisons
influxdb/          Snapshot export and verification tools
requirements/      Python environment specifications
scripts/           Prediction, simulation, training and verification entry points
src/zb202/         Forecasting models and simulation implementation
tests/             Regression tests
visualizations/    Historical figures, metrics and rendering scripts
artifacts/         Local model weights, predictions and verification records
```
