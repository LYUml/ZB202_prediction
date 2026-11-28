"""Fit, select, calibrate and backtest 288-step room forecasts."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from zb202.forecasting.day import (FIELDS, METHODS, SENSORS, STEPS, FrozenForecaster,
                                  digest, load_snapshot, observations, paths, prefixes, train_ridge)

RUNS = ROOT/'artifacts/forecasting'
DEFAULT_DATA = ROOT/json.loads((ROOT/'configs/forecasting/co2_24.json').read_text())['processed']


def calibrate(errors):
    n = np.isfinite(errors).sum(axis=0)
    rank = np.ceil((n+1)*.90).astype(int)
    if (rank>n).any():
        raise ValueError('Too few calibration observations')
    return np.sort(abs(errors),axis=0)[rank-1,np.arange(len(n))]


def run(args):
    torch.set_num_threads(3)
    d,meta = load_snapshot(args.data,ROOT)
    names,ts = meta['feature_names'],d['timestamps']
    v,y = observations(d,names)
    n = len(ts)
    test,cal,val = n-7*288,n-14*288,n-28*288
    co2meta = json.loads((args.co2/'manifest.json').read_text())
    hmeta = json.loads((args.climate/'metrics.json').read_text())
    if any(hmeta['winners'][f]!='persistence' for f in FIELDS[1:]):
        raise ValueError('This near-term adapter expects the verified persistence thermal models')
    for report in (co2meta,hmeta):
        if (report['aligned_sha256'] != meta['aligned_sha256'] or
            datetime.fromisoformat(report['split_start_utc']['test']).timestamp()!=ts[cal]):
            raise ValueError('Near-term model snapshot or development boundary differs')
    frozen = json.loads((args.co2/'frozen.json').read_text())
    src = args.co2/Path(frozen['models'][0]).name
    ckhash = frozen['sha256'][frozen['models'][0]]
    co2 = FrozenForecaster([src],names,[ckhash])
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(src,out/'near.pt')
    models = {(s,field):train_ridge(v[:,j,f],y[:,j,f],ts,val)
              for j,s in enumerate(SENSORS) for f,field in enumerate(FIELDS)}
    report = dict(raw_sha256=meta['raw_sha256'],aligned_sha256=meta['aligned_sha256'],
                  calibration_level=.90, near_checkpoint_sha256=ckhash,
                  selection='pooled observed-label MAE at steps 25 through 288',
                  boundaries_utc={k:datetime.fromtimestamp(int(ts[i]),timezone.utc).isoformat()
                                  for k,i in [('train',0),('validation',val),('calibration',cal),('test',test),('last_bin',n-1)]},
                  candidates={},test={},near_comparison={})
    winners,radii = {},{}
    for split,start,stop in [('validation',val,cal),('calibration',cal,test),('test',test,n)]:
        origins = np.arange(start,stop-288)
        near = prefixes(d,names,v,origins,co2)
        totals = {f:{m:np.zeros((5,288)) for m in METHODS} for f in FIELDS}
        counts = {}
        per_site = {}
        for j,s in enumerate(SENSORS):
            saved = {}
            for f,field in enumerate(FIELDS):
                good = np.isfinite(near[:,-1,j,f])
                ix = origins[good]
                actual = y[ix[:,None]+STEPS,j,f]
                pred = paths(v[:,j,f],ts,ix,near[good,:,j,f],models[s,field])
                counts[s,field] = len(ix)
                if split=='test':
                    saved[field+'_origin'] = ts[ix]
                    saved[field+'_truth'] = actual
                for m,p in pred.items():
                    if not np.isfinite(p).all(): raise ValueError('Invalid forecast')
                    err = p-actual
                    total = totals[field][m]
                    mask = np.isfinite(err)
                    total[0] += mask.sum(axis=0)
                    total[1] += np.nansum(abs(err),axis=0)
                    total[2] += np.nansum(err**2,axis=0)
                    if split=='calibration':
                        radii[s,field,m] = calibrate(err)
                    if split=='test':
                        radius = radii[s,field,m]
                        hits = (abs(err)<=radius).sum(axis=0)
                        total[3] += hits
                        total[4] += mask.sum(axis=0)*2*radius
                        per_site[s+'_'+field+'_'+m] = dict(n=mask.sum(axis=0).tolist(),
                            coverage=(hits/mask.sum(axis=0)).tolist(),width=(2*radius).tolist(),
                            mae=np.nanmean(abs(err),axis=0).tolist())
                        if m==winners[field]:
                            saved[field+'_point'] = p
                            saved[field+'_radius'] = radius
            if split=='test':
                np.savez_compressed(out/(s+'.npz'),**saved)
        if split=='validation':
            for field,methods in totals.items():
                loss = {m:float(a[1,24:].sum()/a[0,24:].sum()) for m,a in methods.items()}
                report['candidates'][field] = loss
                winners[field] = min(loss,key=loss.get)
            report['winners'] = winners
        if split=='calibration':
            joblib.dump(dict(models=models,radii=radii,winners=winners,names=names,checkpoint_sha256=ckhash),out/'day.joblib',compress=3)
        if split=='test':
            (out/'site-metrics.json').write_text(json.dumps(per_site,allow_nan=False))
            for field,methods in totals.items():
                report['test'][field] = {m:dict(n=a[0].astype(int).tolist(),mae=(a[1]/a[0]).tolist(),
                    rmse=np.sqrt(a[2]/a[0]).tolist(),coverage=(a[3]/a[0]).tolist(),width=(a[4]/a[0]).tolist())
                    for m,a in methods.items()}
            # Pair the entire short prefix with independently saved, earlier forecasts.
            with np.load(args.co2/'test.npz') as old_c, np.load(args.climate/'test.npz') as old_h:
                for f,field in enumerate(FIELDS):
                    pairs = 0
                    maxdiff = 0.
                    for j,s in enumerate(SENSORS):
                        with np.load(out/(s+'.npz')) as a:
                            origins_utc = a[field+'_origin']
                            ref_ts = old_c['origin_utc'] if f==0 else old_h[s+'_utc']
                            pos = ref_ts.searchsorted(origins_utc)
                            np.testing.assert_array_equal(ref_ts[pos],origins_utc)
                            ref = old_c[co2meta['winner']][pos,:,j] if f==0 else old_h[s+'_persistence'][pos,:,f-1]
                            truth = old_c['actual_ppm'][pos,:,j] if f==0 else old_h[s+'_actual'][pos,:,f-1]
                            np.testing.assert_array_equal(truth,a[field+'_truth'][:,:24])
                            maxdiff = max(maxdiff,float(abs(a[field+'_point'][:,:24]-ref).max()))
                            pairs += int(np.isfinite(truth).sum())
                    if maxdiff>.002: raise ValueError('Near-term replay mismatch')
                    report['near_comparison'][field] = dict(observed_pairs=pairs,max_abs_prediction_difference=maxdiff)
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--co2',type=Path,default=RUNS/'co2-24-20261127')
    p.add_argument('--climate',type=Path,default=RUNS/'thermohygro-24-20261127')
    p.add_argument('--data',type=Path,default=DEFAULT_DATA)
    run(p.parse_args())
