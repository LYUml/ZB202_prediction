# Run and verify a two-hour room forecast

The joint program uses one UTC forecast origin for five sensors. Each site has 24 values per variable, from 5 through 120 minutes ahead. Field names include the units: `co2_ppm`, `temperature_c` and `relative_humidity_pct`. Temperature and humidity may be null at a site with insufficient history. The CO₂ model requires valid current readings at all five sites.

## Existing workspace

Run from the repository root with the verified model directories present in local `artifacts/forecasting/`. Choose a new output filename on each run.

```sh
.venv/bin/python scripts/forecast_room.py --output artifacts/forecasting/room-forecast.json
```

## Rebuild from a checkout

The November 2 raw snapshot is tracked. The aligned arrays and trained weights are generated locally. The recorded environment uses Python 3.13 on macOS arm64. Run the following commands from the repository root, using new training directories.

```sh
python3 -m venv .venv
py=.venv/bin/python
"$py" -m pip install -r requirements/forecasting-lock.txt -r requirements/climate-forecasting-lock.txt
"$py" scripts/forecast.py prepare --config configs/forecasting/room-snapshot.json

runs=artifacts/forecasting
co2="$runs/co2-rebuild"
thermal="$runs/thermal-rebuild"
baseline="$runs/climate-rebuild"
processed=data/processed/zb202_iot/2026-11-02T13-25-47.919Z/causal-v1-7381ba7c18e8

"$py" scripts/experiments/climate_forecast.py train "$baseline"
"$py" scripts/experiments/co2_24.py "$co2"
"$py" scripts/experiments/thermohygro.py train "$thermal"
"$py" scripts/forecast_room.py --processed "$processed" --co2-run "$co2" --thermal-run "$thermal" --output "$co2/room.json"
```

## Verification

Using the variables above, generate the CO₂ replay input, verify both benchmarks and run the regression suite.

```sh
"$py" scripts/forecast.py predict --config "$co2/frozen.json" --processed "$processed" --output "$co2/example.json"
"$py" scripts/validation/verify_climate.py "$baseline"
"$py" scripts/validation/verify_room24.py "$co2" "$thermal" "$baseline"
PYTHONPATH=src "$py" -m unittest discover -s tests
```

## How the models were selected

Candidates were ranked by pooled mean absolute error at 120 minutes in a 14-day validation period. The following 14 days were reserved for evaluation in this comparison. Overlapping forecast windows share observations. Portions of the same snapshot appeared in earlier research.

| Variable | Selected method | Two-hour holdout MAE |
| --- | --- | ---: |
| CO₂ | Mass balance with a bounded residual source or sink | 14.32 ppm |
| Temperature | Persistence | 0.082 °C |
| Relative humidity | Persistence | 0.315 percentage points |

The CO₂ candidates use 48 five-minute history bins. The balance assumes outdoor CO₂ of 420 ppm and estimates effective exchange and generation from past observations. The hybrid freezes that balance and learns an additional tendency. The thermal candidates model temperature and humidity ratio, then convert humidity ratio to relative humidity using predicted temperature. Evaluating equipment commands and energy use requires synchronized actuator and power measurements.

[CO₂ comparison protocol](../configs/forecasting/co2_24.json) · [Mass balance implementation](../src/zb202/forecasting/mass_balance.py) · [Heat and moisture balance implementation](../scripts/experiments/thermohygro.py)
