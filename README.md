# ZB202 room forecasting

Forecast CO₂, temperature and relative humidity at five indoor sensors, every five minutes for the next two hours. The selected CO₂ model combines a mass balance with a learned residual. Temperature and humidity use persistence. The forecasts describe historical room operation. A separate simulator explores ventilation scenarios under assumed equipment settings.

## Documentation

- [Run a room forecast, rebuild the models, or reproduce the checks](docs/room-forecasting.md)
- [Joint prediction program](scripts/forecast_room.py) · [Training programs](scripts/experiments/) · [Verification programs](scripts/validation/)
- [Data sources and snapshot format](data/README.md) · [Processed observations](data/processed/zb202_iot/README.md) · [Simulation outputs](data/synthetic/README.md)
- [Ventilation scenario assumptions](docs/assumptions.md)

## Repository layout

```text
configs/           Experiment protocols and simulated equipment settings
data/              Raw snapshots, processed observations and synthetic data
docs/              Room forecasting and ventilation assumptions
influxdb/          Snapshot export and verification tools
requirements/      Python environment specifications
scripts/           Prediction, simulation, training and verification entry points
src/zb202/         Forecasting models and simulation implementation
tests/             Regression tests
visualizations/    Historical figures, metrics and rendering scripts
artifacts/         Local model weights, predictions and verification records
```
