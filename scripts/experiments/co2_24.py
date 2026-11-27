"""Train and validate direct two-hour ZB202 CO2 forecasts."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from zb202.forecasting.ablation import feature_columns
from zb202.forecasting.benchmark import build_model, fit_neural, fold_origins
from zb202.forecasting.data import SENSORS, digest, iso
from zb202.forecasting.features import build_inputs
from zb202.forecasting.inference import FrozenForecaster


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def assess(pred, actual, baseline):
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite prediction')
    err = pred - actual
    final = err[:, -1]
    return dict(mae_by_step=np.nanmean(abs(err), axis=(0, 2)).tolist(),
                n_by_step=np.isfinite(err).sum(axis=(0, 2)).tolist(),
                sensor_120_mae=dict(zip(SENSORS, np.nanmean(abs(final), axis=0).tolist())),
                rmse_120=float(np.sqrt(np.nanmean(final**2))),
                p95_120=float(np.nanquantile(abs(final), .95)),
                changed_20ppm_120_mae=float(np.abs(final[abs(actual[:, -1]-baseline)>20]).mean()),
                negative_predictions=int((pred<0).sum()))


def run(out):
    spec = json.loads((ROOT/'configs/forecasting/co2_24.json').read_text())
    folder = ROOT/spec['processed']
    meta = json.loads((folder/'manifest.json').read_text())
    cfg = dict(meta['config'], **spec['model_config'])
    raw = ROOT/cfg['snapshot']
    if digest(folder/'aligned.npz') != meta['aligned_sha256'] or digest(raw/'zb202_iot.csv.gz') != meta['raw_sha256']:
        raise ValueError('Data hash mismatch')
    stop = datetime.fromisoformat(json.loads((raw/'manifest.json').read_text())['stop']).timestamp()
    with np.load(folder/'aligned.npz') as aligned:
        end = aligned['timestamps'].searchsorted(stop, side='right')
        data = {k: aligned[k][:end] for k in aligned}
    test = end - 288 * spec['test_days']
    val = test - 288 * spec['validation_days']
    inner = val - 288 * spec['early_stopping_days']
    names = meta['feature_names']
    folds = fold_origins(data, names, cfg, [inner, val, test])
    test_origins = fold_origins(data, names, cfg, [val, test, end])['test']
    dev = {k: v[:test] for k, v in data.items()}
    cols = feature_columns(names, 'co2_only')
    x, current, y, norm = build_inputs(dev, names, inner, 'safe-v2')
    x = x[:, cols]
    out.mkdir(parents=True, exist_ok=False)
    report = dict(protocol=spec, model_config=cfg, processed_manifest_sha256=digest(folder/'manifest.json'),
                  raw_sha256=meta['raw_sha256'], aligned_sha256=meta['aligned_sha256'],
                  split_start_utc={k: iso(data['timestamps'][i]) for k, i in
                                   [('train',0),('early_stop',inner),('validation',val),('test',test)]},
                  versions={'torch':str(torch.__version__),'numpy':np.__version__},
                  history={}, validation={}, test={})
    checkpoints = {}
    physical_state = None
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    for kind in spec['models']:
        print('Fitting', kind, flush=True)
        if kind == 'persistence':
            model = build_model(kind, x.shape[1], len(SENSORS), cfg, norm)
        else:
            model, _, history = fit_neural(kind, x, current, y, folds, cfg, norm, cfg['seed'],
                                           balance_state=physical_state)
            report['history'][kind] = history
        if kind == 'balance':
            physical_state = model.state_dict()
        path = out/(kind+'.pt')
        torch.save(dict(state_dict=model.state_dict(), model=kind, config=cfg, normalization=norm,
                        feature_names=names, feature_columns=cols, input_features=x.shape[1]), path)
        checkpoints[kind] = FrozenForecaster([path], names, [digest(path)])
    for split, origins in [('validation',folds['test']),('test',test_origins)]:
        truth = data['targets'][origins[:,None]+np.arange(1,25)]
        base = data['values'][origins][:, [names.index(s+'/co2_ppm') for s in SENSORS]]
        arrays = dict(origin_utc=data['timestamps'][origins], actual_ppm=truth)
        for kind, model in checkpoints.items():
            pred = model.predict(data, names, origins)
            report[split][kind] = assess(pred, truth, base)
            arrays[kind] = pred
        np.savez_compressed(out/(split+'.npz'), **arrays)
        if split == 'validation':
            winner = min(checkpoints, key=lambda name: report[split][name]['mae_by_step'][-1])
            report['winner'] = winner
            path = str(out.resolve()/(winner+'.pt'))
            write(out/'frozen.json', dict(reference_run=str(out.resolve()), models=[path], sha256={path:digest(path)}))
        write(out/'manifest.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    run(parser.parse_args().run_dir)
