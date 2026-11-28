"""Paired retrospective ablation of target-time work hours and past event bins."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from day_forecast import DEFAULT_DATA, ROOT, RUNS
from zb202.forecasting.day import FIELDS, SENSORS, design, load_snapshot, observations


def calendar(target):
    local = target+8*3600
    weekday = (local//86400+3)%7
    hour = local%86400/3600
    work = (weekday<5)&(hour>=9)&(hour<18)
    phase = 2*np.pi*hour/24
    return np.column_stack((weekday[:,None]==np.arange(7),work,
                            (weekday<5)*np.sin(phase),(weekday<5)*np.cos(phase))),work


def event_history(data,names):
    columns = []
    counts = {}
    for suffix in ('last_occupancy_event','last_magnet_event'):
        ix = [i for i,name in enumerate(names) if name.endswith('/'+suffix)]
        values = data['values'][:,ix]
        ages = data['ages'][:,ix]
        fresh = np.isfinite(values)&(ages>=0)&(ages<300)
        counts[suffix] = {'reporting_sensor_bins':int(fresh.sum()),'active_bins':int(fresh.any(axis=1).sum())}
        for state in (0,1):
            reports = (fresh&(values==state)).sum(axis=1)
            summed = np.r_[0,reports.cumsum()]
            for window in (1,12):
                end = np.arange(1,len(summed))
                columns.append(summed[end]-summed[np.maximum(0,end-window)])
    return np.column_stack(columns),counts


def run(baseline,out):
    data,meta = load_snapshot(DEFAULT_DATA,ROOT)
    ts = data['timestamps']
    vals,truth = observations(data,meta['feature_names'])
    event,counts = event_history(data,meta['feature_names'])
    end_train = len(ts)-28*288
    report = dict(aligned_sha256=meta['aligned_sha256'],event_counts=counts,
                  training_event_bins_with_reports=int(np.any(event[:end_train,::2]>0,axis=1).sum()),
                  proxy='Mon-Fri [09:00,18:00) UTC+8, no holiday adjustment',results={})
    for f,field in enumerate(FIELDS):
        rows = {}
        for h in (6,24,48,96,288):
            sums = {}
            for j,site in enumerate(SENSORS):
                v = vals[:,j,f]
                train = np.arange(48,end_train-288)
                train = train[np.isfinite(v[train])&np.isfinite(truth[train+h,j,f])]
                with np.load(baseline/(site+'.npz')) as a:
                    ix = ts.searchsorted(a[field+'_origin'])
                    valid = np.isfinite(a[field+'_truth'][:,h-1])
                    ix = ix[valid]
                    current = a[field+'_point'][valid,h-1]
                joined = np.r_[train,ix]
                base = design(v,ts,joined)
                extra,work = calendar(ts[joined]+h*300)
                predictions = {'current':current}
                for name,x in [('ridge',base),('calendar',np.column_stack((base,extra))),
                               ('calendar_events',np.column_stack((base,extra,event[joined])))]:
                    model = make_pipeline(StandardScaler(),Ridge(alpha=30))
                    model.fit(x[:len(train)],truth[train+h,j,f]-v[train])
                    predictions[name] = v[ix]+model.predict(x[len(train):])
                for name,p in predictions.items():
                    error = abs(p-truth[ix+h,j,f])
                    for group,mask in [('all',np.ones(len(ix),bool)),('work',work[len(train):]),('off',~work[len(train):])]:
                        sums.setdefault((name,group),np.zeros(2))[:] += (error[mask].sum(),mask.sum())
            rows[str(5*h)] = {name:{group:float(sums[name,group][0]/sums[name,group][1]) for group in ('all','work','off')} for name in predictions}
        report['results'][field] = rows
    out.mkdir(parents=True,exist_ok=False)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--baseline',type=Path,default=RUNS/'day-20261127')
    args=p.parse_args()
    r=run(args.baseline,args.output)
    print(r['event_counts'],r['training_event_bins_with_reports'])
    for f,rows in r['results'].items():
        for h,metrics in rows.items():
            print(f,h,[round(v['all'],4) for v in metrics.values()])
