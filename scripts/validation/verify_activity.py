"""Replay a measured onset with and without its event reports at the same clock time."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/experiments'))
from day_forecast import DEFAULT_DATA,RUNS
from zb202.forecasting.day import FIELDS,SENSORS,RollingRoom,load_snapshot


def verify(day,activity):
    d,meta=load_snapshot(DEFAULT_DATA,ROOT)
    room=RollingRoom(day,activity/'activity.joblib')
    report=json.loads((activity/'metrics.json').read_text())
    names=meta['feature_names']
    checked=0
    suppressed=0
    with np.load(activity/'paired.npz') as a:
        for k in np.flatnonzero(a['first_signal']):
            ts=int(a['origin_utc'][k])
            ix=d['timestamps'].searchsorted(ts)
            obs={}
            for col,name in enumerate(names):
                if name.rsplit('/',1)[-1] not in (*FIELDS,'last_magnet_event','last_occupancy_event'):
                    continue
                age=d['ages'][ix,col]
                if 0<=age<300 and np.isfinite(d['values'][ix,col]):
                    obs[name]=dict(value=float(d['values'][ix,col]),event_unix_utc=ts-float(age))
            prior={name:series[:ix] for name,series in d.items()}
            for with_events in (True,False):
                room.prime(prior)
                readings=obs if with_events else {n:v for n,v in obs.items() if '/last_' not in n}
                r=room.update(dict(bin_end_unix_utc=ts,observations=readings))
                method='selected' if with_events else 'baseline'
                if not with_events:
                    assert r['activity_adjusted_fields']==[]
                    suppressed+=1
                for j,s in enumerate(SENSORS):
                    for field in FIELDS:
                        result=r['sites'][s][field]
                        if result is not None:
                            np.testing.assert_allclose(result['point'][:24],a[field+'_'+method][k,:,j],rtol=0,atol=.002)
            checked+=1
        for field in FIELDS:
            e=abs(a[field+'_selected']-a[field+'_actual'])
            np.testing.assert_allclose(np.nanmean(e),report['test'][field]['selected']['recent_activity']['all']['mae'])
    return dict(status='passed',observed_onsets_replayed=checked,same_time_event_withholding_replays=suppressed)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('activity',type=Path)
    p.add_argument('--day',type=Path,default=RUNS/'day-20261127')
    args=p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(verify(args.day,args.activity),indent=2))
