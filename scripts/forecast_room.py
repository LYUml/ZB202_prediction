"""Predict 24 five-minute steps for CO2, temperature and RH at the same origin."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts/experiments')]
import climate_forecast as climate
from thermohygro import latest
from zb202.forecasting.inference import forecast_latest


def room_forecast(processed, co2_run, thermal_run):
    result = latest(processed, thermal_run)
    with TemporaryDirectory() as tmp:
        path = forecast_latest(ROOT, co2_run/'frozen.json', processed, Path(tmp)/'co2.json')
        co2 = json.loads(path.read_text())
    offsets = [t - co2['origin_unix_utc'] for t in co2['target_bin_end_unix_utc']]
    if co2['origin_utc'] != result['origin_utc'] or offsets != [60*m for m in result['minutes_ahead']]:
        raise ValueError('Forecast time axes differ')
    for i, site in enumerate(co2['target_names']):
        if result['sites'][site] is None:
            result['sites'][site] = dict(temperature_c=None, relative_humidity_pct=None)
        result['sites'][site]['co2_ppm'] = [row[i] for row in co2['predictions_ppm']]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, default=climate.DATA)
    parser.add_argument('--co2-run', type=Path, default=ROOT/'artifacts/forecasting/co2-24-20261127')
    parser.add_argument('--thermal-run', type=Path, default=ROOT/'artifacts/forecasting/thermohygro-24-20261127')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = room_forecast(args.processed, args.co2_run, args.thermal_run)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
