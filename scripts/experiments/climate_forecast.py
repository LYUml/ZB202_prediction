"""Five-minute ZB202 temperature and RH trajectory benchmark and frozen inference."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed/zb202_iot/2026-11-02T13-25-47.919Z/causal-v1-7381ba7c18e8'
FIELDS = ('temperature_c', 'relative_humidity_pct')
LAGS = (0, 1, 3, 6, 12, 24, 48)
STEPS = np.arange(1, 25)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(series, times, origins):
    history = series[origins[:, None] - LAGS]
    valid = np.isfinite(history).all(axis=(1, 2))
    phase = 2 * np.pi * (times[origins] % 86400) / 86400
    weekday = ((times[origins] + 8 * 3600) // 86400 + 3) % 7
    x = np.column_stack((history.reshape(len(origins), -1), np.cos(phase),
                         np.sin(phase), weekday >= 5))
    return x, valid


def predict(model, x, anchor):
    delta = np.zeros((len(anchor), len(STEPS)))
    if model is not None:
        for offset, estimator in enumerate(model):
            delta[:, offset::2] = estimator.predict(x)
    return anchor[:, None] + delta


def metrics(y, pred):
    err = pred - y
    def summary(a):
        finite = a[np.isfinite(a)]
        return dict(n=len(finite), mae=float(np.mean(abs(finite))),
                    rmse=float(np.sqrt(np.mean(finite**2))),
                    p95=float(np.quantile(abs(finite), .95)))
    return {str(5*k): summary(err[:, k-1]) for k in (6, 12, 24)}


def load_data(folder):
    meta = json.loads((folder / 'manifest.json').read_text())
    path = folder / 'aligned.npz'
    if digest(path) != meta['aligned_sha256']:
        raise ValueError('Aligned snapshot hash mismatch')
    with np.load(path) as d:
        times = d['timestamps']
        if np.any(np.diff(times) != 300):
            raise ValueError('Expected regular five-minute grid')
        values, ages = d['values'], d['ages']
    # Last partial bin can contain observations but was not complete at export.
    stop = json.loads((ROOT / meta['config']['snapshot'] / 'manifest.json').read_text())['stop']
    n = times.searchsorted(datetime.fromisoformat(stop).timestamp(), side='right')
    series = {}
    for site in meta['target_names']:
        cols = [meta['feature_names'].index(f'{site}/{field}') for field in FIELDS]
        age = ages[:n, cols]
        available = (age >= 0) & (age <= 900)
        history = np.column_stack((np.where(available, values[:n, cols], np.nan), age / 300))
        observed = np.where((age >= 0) & (age < 300), values[:n, cols], np.nan)
        series[site] = history, observed
    return times[:n], series, meta


def run(folder, out):
    times, series, meta = load_data(folder)
    out.mkdir(parents=True, exist_ok=False)
    end = len(times)
    test = end - 14 * 288
    val = test - 14 * 288
    report = dict(data=str(folder), aligned_sha256=meta['aligned_sha256'],
                  script_sha256=digest(Path(__file__)), raw_sha256=meta['raw_sha256'],
                  split_start_utc={k: datetime.fromtimestamp(int(times[i]), timezone.utc).isoformat()
                                   for k, i in [('train', 0), ('validation', val), ('test', test)]},
                  sources=['https://arxiv.org/abs/2205.13504',
                           'https://github.com/scikit-learn/scikit-learn'],
                  rule='minimum pooled validation 120-minute MAE, per target', targets={})
    bundle = {}
    for col, field in enumerate(FIELDS):
        archive = {}
        scores = {s: {} for s in ('validation', 'test')}
        models = {k: {} for k in ('persistence', 'ridge', 'extra_trees')}
        pooled = {}
        counts = {}
        for site, (values, observed) in series.items():
            origins = np.arange(max(LAGS), end - 24)
            x, valid = features(values, times, origins)
            origins, x = origins[valid], x[valid]
            y = observed[origins[:, None] + STEPS, col]
            anchor = values[origins, col]
            train = origins + 24 < val
            masks = [train & np.isfinite(y[:, offset::2]).all(axis=1) for offset in (0, 1)]
            counts[site] = [int(mask.sum()) for mask in masks]
            estimators = dict(persistence=None, ridge=make_pipeline(StandardScaler(), Ridge(alpha=10)),
                              extra_trees=ExtraTreesRegressor(n_estimators=48, min_samples_leaf=16,
                                                              max_features=.8, n_jobs=2, random_state=42))
            for name, model in estimators.items():
                if model is not None:
                    model = [clone(model).fit(x[mask], y[mask, offset::2] - anchor[mask, None])
                             for offset, mask in enumerate(masks)]
                models[name][site] = model
            for split, start, stop in [('validation', val, test), ('test', test, end)]:
                rows = (origins >= start) & (origins + 24 < stop)
                key = f'{split}_{site}'
                archive[key+'_utc'] = times[origins[rows]]
                archive[key+'_actual'] = y[rows]
                for name, model in estimators.items():
                    pred = predict(models[name][site], x[rows], anchor[rows])
                    scores[split].setdefault(name, {})[site] = metrics(y[rows], pred)
                    archive[key+'_'+name] = pred
                    pooled.setdefault((split, name), []).append(pred - y[rows])
        for (split, name), parts in pooled.items():
            err = np.concatenate(parts)
            scores[split][name]['pooled'] = metrics(np.zeros_like(err), err)
        winner = min(models, key=lambda k: scores['validation'][k]['pooled']['120']['mae'])
        bundle[field] = models[winner]
        report['targets'][field] = dict(winner=winner, training_origins=counts, scores=scores)
        np.savez_compressed(out / (field+'.npz'), **archive)
    (out/'metrics.json').write_text(json.dumps(report, indent=2))
    joblib.dump(bundle, out/'winners.joblib', compress=3)


def forecast(folder, bundle_path):
    times, series, _ = load_data(folder)
    bundle = joblib.load(bundle_path)
    result = {'origin_utc': datetime.fromtimestamp(int(times[-1]), timezone.utc).isoformat(),
              'minutes_ahead': (5*STEPS).tolist(), 'sites': {}}
    for site, (values, observed) in series.items():
        x, valid = features(values, times, np.array([len(times)-1]))
        result['sites'][site] = {field: predict(bundle[field][site], x, values[-1:, col])[0].tolist()
                                 for col, field in enumerate(FIELDS)} if valid[0] else None
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'predict'])
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    if args.command == 'train':
        run(args.data, args.run_dir)
    else:
        print(json.dumps(forecast(args.data, args.run_dir/'winners.joblib'), indent=2))
