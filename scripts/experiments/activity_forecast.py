"""Fit event corrections, select their strength, calibrate and replay paired forecasts."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import Ridge

from day_forecast import ROOT, RUNS, DEFAULT_DATA, calibrate
from zb202.forecasting.activity import activity_features
from zb202.forecasting.day import FIELDS,SENSORS,RollingRoom,digest,load_snapshot,observations,prefixes


def summary(p,y,r):
    err=p-y
    valid=np.isfinite(err)
    stats={}
    for label,indices in [('all',slice(None)),('30',5),('60',11),('120',23)]:
        e=err[:,indices,:]
        mask=valid[:,indices,:]
        radius=r[None,indices,:]
        stats[label]=dict(n=int(mask.sum()),mae=float(np.nanmean(abs(e))),
                          coverage=float(((abs(e)<=radius)&mask).sum()/mask.sum()))
    return stats


def run(day,out):
    torch.set_num_threads(3)
    room=RollingRoom(day)
    d,meta=load_snapshot(DEFAULT_DATA,ROOT)
    vals,labels=observations(d,room.names)
    x,active,signal,onset=activity_features(d,room.names)
    n=len(x)
    splits={'fit':(n-28*288,n-14*288),'select':(n-14*288,n-10*288),
            'calibrate':(n-10*288,n-7*288),'test':(n-7*288,n)}
    batches={}
    for name,(start,stop) in splits.items():
        ix=np.flatnonzero(active & (np.arange(n)>=start)&(np.arange(n)+24<stop))
        p=prefixes(d,room.names,vals,ix,room.co2)
        y=labels[ix[:,None]+np.arange(1,25)]
        y=np.where(np.isfinite(p),y,np.nan)
        batches[name]=(ix,p,y)
    coefficients=np.zeros((len(FIELDS),len(SENSORS),24,x.shape[1]))
    scales={}
    radii={}
    report=dict(aligned_sha256=meta['aligned_sha256'],day_sha256=digest(day/'day.joblib'),
                splits={k:[int(d['timestamps'][lo]),int(d['timestamps'][hi-1])] for k,(lo,hi) in splits.items()},
                validation={},test={},groups={})
    out.mkdir(parents=True,exist_ok=False)
    saved={}
    for f,field in enumerate(FIELDS):
        ix,p,y=batches['fit']
        for j in range(len(SENSORS)):
            for h in range(24):
                delta=y[:,h,j,f]-p[:,h,j,f]
                ok=np.isfinite(delta)
                low,high=np.quantile(delta[ok],[.05,.95])
                coefficients[f,j,h]=Ridge(alpha=50,fit_intercept=False).fit(x[ix[ok]],np.clip(delta[ok],low,high)).coef_
        corrected={}
        for split,(ix,p,y) in batches.items():
            corrected[split]=np.einsum('ox,jhx->ohj',x[ix],coefficients[f])
        ix,p,y=batches['select']
        scores={s:float(np.nanmean(abs(p[:,:,:,f]+s*corrected['select']-y[:,:,:,f]))) for s in (0,.5,1.)}
        scale=min(scores,key=scores.get)
        scales[field]=scale
        report['validation'][field]=scores
        ix,p,y=batches['calibrate']
        ix2,base,truth=batches['test']
        old_method=room.bundle['winners'][field]
        original_radius=np.stack([room.bundle['radii'][s,field,old_method][:24] for s in SENSORS],axis=-1)
        report['test'][field]={}
        for method,amplitude in [('baseline',0),('event_full',1.),('selected',scale)]:
            radius=original_radius
            if amplitude:
                residual=p[:,:,:,f]+amplitude*corrected['calibrate']-y[:,:,:,f]
                radius=np.stack([calibrate(residual[:,:,j]) for j in range(len(SENSORS))],axis=-1)
            radii[field,method]=radius
            pred=base[:,:,:,f]+amplitude*corrected['test']
            groups={'recent_activity':np.ones(len(ix2),bool),'first_signal':onset[ix2],
                    'repeated_signal':signal[ix2]&~onset[ix2],'signal_bin':signal[ix2]}
            report['groups']={k:int(v.sum()) for k,v in groups.items()}
            report['test'][field][method]={k:summary(pred[group],truth[group,:,:,f],radius) for k,group in groups.items()}
            saved[field+'_'+method]=pred
        saved[field+'_actual']=truth[:,:,:,f]
    report['scales']=scales
    saved.update(origin_utc=d['timestamps'][ix2],first_signal=onset[ix2],signal=signal[ix2])
    np.savez_compressed(out/'paired.npz',**saved)
    joblib.dump(dict(base_sha256=report['day_sha256'],scales=scales,coefficients=coefficients,radii=radii),out/'activity.joblib')
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(scales,report['groups'])
    for f in FIELDS:
        for g in report['groups']:
            print(f,g,[[round(report['test'][f][m][g][h]['mae'],3) for h in ('all','120')] for m in ('baseline','event_full','selected')])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--day',type=Path,default=RUNS/'day-20261127')
    a=p.parse_args()
    run(a.day,a.out)
