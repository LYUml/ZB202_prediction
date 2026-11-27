"""Coupled reduced zone heat/moisture balance, with optional learned forcing."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

import climate_forecast as climate

FIELDS = climate.FIELDS
MODELS = ('persistence', 'balance', 'balance_residual')
HOURS = climate.STEPS / 12
PRESSURE = 101.325  # kPa, assumed


def saturation(t):
    return .61094 * np.exp(17.625 * t / (t + 243.04))


def water(t, rh):
    vapor = saturation(t) * rh / 100
    return 621.98 * vapor / (PRESSURE - vapor)  # g/kg dry air


def humidity(t, w):
    return 100 * PRESSURE * w / ((621.98 + w) * saturation(t))


def states(values):
    return np.column_stack((values[:, 0], water(values[:, 0], values[:, 1])))


def fit_site(history, observed, ts, origins, train_end):
    x, ok = climate.features(history, ts, origins)
    ix = np.flatnonzero(ok & (origins + 24 < train_end))
    start = states(history[origins[ix]])
    end = states(observed[origins[ix]+24])
    parameters = []
    residuals = []
    for col in (0, 1):
        mask = np.isfinite(end[:, col])
        a, b = start[mask, col], end[mask, col]
        # dS/dt = k*(E-S), E is an effective boundary including mean loads.
        # Fit stable two-hour displacement (gain) and equilibrium on training only.
        low, high = (5., 45.) if col == 0 else (.1, 40.)
        def error(theta):
            fraction, equilibrium = theta
            return a + fraction * (equilibrium - a) - b
        fit = least_squares(error, [.1, np.median(a)], bounds=([.001, low], [.99, high]),
                            loss='soft_l1', f_scale=.15)
        fraction, eq = fit.x
        rate = -np.log1p(-fraction)/2
        parameters.append((rate, eq))
        # Residual is a constant extra load in degrees C/hour or (g/kg)/hour.
        desired = -error(fit.x)*rate/fraction
        learner = make_pipeline(StandardScaler(), HuberRegressor(max_iter=500, alpha=1.))
        learner.fit(x[ix][mask], desired)
        residuals.append(learner)
    return parameters, residuals


def forecast_site(model, history, times, origins):
    x, valid = climate.features(history, times, origins)
    idx = origins[valid]
    start = states(history[idx])
    base = []
    corrected = []
    parameters, learners = model
    for col, ((rate, equilibrium), learner) in enumerate(zip(parameters, learners)):
        gain = -np.expm1(-rate*HOURS)
        trajectory = start[:, col, None] + (equilibrium-start[:, col, None])*gain
        base.append(trajectory)
        # Bounded unresolved sensible/latent tendencies, fixed before scoring.
        limit = (2., 2.)[col]
        forcing = np.clip(learner.predict(x[valid]), -limit, limit) if valid.any() else np.array([])
        corrected.append(trajectory + forcing[:, None]*gain/rate)
    result = {'persistence': np.repeat(history[idx,None,:2], 24, axis=1)}
    for key, (t,w) in zip(MODELS[1:], (base,corrected)):
        result[key] = np.stack((t, humidity(t,w)), axis=-1)
    return idx, result


def run(folder, out):
    times, sites, meta = climate.load_data(folder)
    end = len(times)
    test = end-14*288
    val = test-14*288
    origins = np.arange(max(climate.LAGS), end-24)
    out.mkdir(parents=True, exist_ok=False)
    models = {s: fit_site(h, y, times, origins, val) for s,(h,y) in sites.items()}
    joblib.dump(models, out/'models.joblib')
    report = dict(data=str(folder), aligned_sha256=meta['aligned_sha256'], parameters={
        s: params for s,(params,_) in models.items()}, pressure_kpa=PRESSURE,
        split_start_utc={s:datetime.fromtimestamp(int(times[i]),timezone.utc).isoformat()
                         for s,i in [('train',0),('validation',val),('test',test)]},
        code_sha256=climate.digest(Path(__file__)), scores={}, winners={})
    for split, lo, hi in [('validation',val,test),('test',test,end)]:
        errors = {m:[] for m in MODELS}
        arr = {}
        for s,(history, actual) in sites.items():
            chosen = origins[(origins>=lo)&(origins+24<hi)]
            ix,preds = forecast_site(models[s], history, times, chosen)
            truth = actual[ix[:,None]+climate.STEPS, :2]
            arr[s+'_actual'] = truth
            arr[s+'_utc'] = times[ix]
            for m,pred in preds.items():
                if not np.isfinite(pred).all():
                    raise ValueError('Nonfinite prediction')
                errors[m].append(pred-truth)
                arr[s+'_'+m] = pred
        np.savez_compressed(out/(split+'.npz'), **arr)
        scores = {}
        for m, parts in errors.items():
            err = np.concatenate(parts)
            scores[m] = {field:climate.metrics(np.zeros_like(err[:,:,j]),err[:,:,j])
                         for j,field in enumerate(FIELDS)}
        report['scores'][split] = scores
        if split == 'validation':
            report['winners'] = {f:min(MODELS,key=lambda m:scores[m][f]['120']['mae']) for f in FIELDS}
        (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


def latest(folder,out):
    ts, sites, _ = climate.load_data(folder)
    models = joblib.load(out/'models.joblib')
    winners = json.loads((out/'metrics.json').read_text())['winners']
    result = dict(origin_utc=datetime.fromtimestamp(int(ts[-1]),timezone.utc).isoformat(),
                  minutes_ahead=(climate.STEPS*5).tolist(),sites={})
    for site,(history,_) in sites.items():
        ix,pred = forecast_site(models[site],history,ts,np.array([len(ts)-1]))
        result['sites'][site] = {f:pred[winners[f]][0,:,j].tolist() for j,f in enumerate(FIELDS)} if len(ix) else None
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['train','predict'])
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--data',type=Path,default=climate.DATA)
    args = parser.parse_args()
    if args.action == 'train':
        run(args.data,args.run_dir)
    else:
        print(json.dumps(latest(args.data,args.run_dir),indent=2))
