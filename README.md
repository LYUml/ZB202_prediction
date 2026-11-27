# ZB202 room forecasting

Forecast CO₂, temperature and relative humidity at five indoor sensors, every five minutes for the next two hours. The selected CO₂ model combines a mass balance with a learned residual. Temperature and humidity use persistence. The forecasts describe historical room operation. A separate simulator explores ventilation scenarios under assumed equipment settings.

## Documentation

- [Run a room forecast, rebuild the models, or reproduce the checks](docs/room-forecasting.md)
- [Joint prediction program](scripts/forecast_room.py) · [Training programs](scripts/experiments/) · [Verification programs](scripts/validation/)
- [Data sources and snapshot format](data/README.md) · [Processed observations](data/processed/zb202_iot/README.md) · [Simulation outputs](data/synthetic/README.md)
- [One-hour CO₂ model figures and metrics](visualizations/co2_20261020/README.md)
- Historical technical notes in Chinese: [Usage](docs/usage.md), [Architecture](docs/architecture.md), [Assumptions](docs/assumptions.md), [Validation](docs/forecasting-validation.md), [Ablations](docs/forecasting-ablation.md), [Robustness](docs/forecasting-robustness.md), [Method proposal](docs/method-proposal.md)
- [Project roadmap](docs/project/roadmap.md) · [Research handoff](docs/project/handoff.md) · [October progress report](<reports/2026-10-20 report.md>)

## Repository layout

```text
configs/           Experiment protocols and simulated equipment settings
data/              Raw snapshots, processed observations and synthetic data
docs/              Usage, methods and historical project notes
influxdb/          Snapshot export and verification tools
reports/           Dated progress reports
requirements/      Python environment specifications
scripts/           Prediction, simulation, training and verification entry points
src/zb202/         Forecasting models and simulation implementation
tests/             Regression tests
visualizations/    Historical figures, metrics and rendering scripts
artifacts/         Local model weights, predictions and verification records
```
