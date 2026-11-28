"""Audit held-out errors and interval coverage, then replay incoming observation bins."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from zb202.forecasting.day import FIELDS, SENSORS, STEPS, RollingRoom, load_snapshot, observations


def verify(run,folder):
    d,meta = load_snapshot(folder,ROOT)
    room = RollingRoom(run)
    report = json.loads((run/'metrics.json').read_text())
    assert meta['aligned_sha256']==report['aligned_sha256']
    ts = d['timestamps']
    _,actual = observations(d,room.names)
    test = datetime.fromisoformat(report['boundaries_utc']['test']).timestamp()
    for f,field in enumerate(FIELDS):
        winner = report['winners'][field]
        assert winner==min(report['candidates'][field], key=report['candidates'][field].get)
        count,abs_err,hits,width = np.zeros((4,288))
        for j,s in enumerate(SENSORS):
            with np.load(run/(s+'.npz')) as a:
                origins = a[field+'_origin']
                ix = ts.searchsorted(origins)
                assert origins.min()>=test and origins.max()+86400<=ts[-1]
                truth = actual[ix[:,None]+STEPS,j,f]
                np.testing.assert_array_equal(truth,a[field+'_truth'])
                p = a[field+'_point']
                r = a[field+'_radius']
                assert np.isfinite(p).all() and (r>=0).all()
                valid = np.isfinite(truth)
                count += valid.sum(axis=0)
                abs_err += np.nansum(abs(truth-p),axis=0)
                hits += ((truth>=p-r)&(truth<=p+r)).sum(axis=0)
                width += 2*r*valid.sum(axis=0)
        metrics = report['test'][field][winner]
        for key,values in [('mae',abs_err/count),('coverage',hits/count),('width',width/count),('n',count)]:
            np.testing.assert_allclose(values,metrics[key])
    # Replay actual raw observations, including AM308 bins without a report.
    start = len(ts)-400
    room.prime({k:v[:start] for k,v in d.items()})
    batch = RollingRoom(run)
    for ix in range(start,start+12):
        end = int(ts[ix])
        msg = dict(bin_end_unix_utc=end,observations={})
        for j,s in enumerate(SENSORS):
            for f,field in enumerate(FIELDS):
                if np.isfinite(actual[ix,j,f]):
                    name = s+'/'+field
                    age = d['ages'][ix,room.names.index(name)]
                    msg['observations'][name] = dict(value=float(actual[ix,j,f]),event_unix_utc=end-float(age))
        fresh = room.update(msg)
        batch.prime({k:v[:ix+1] for k,v in d.items()})
        expected = batch.predict()
        assert fresh['origin_utc']==expected['origin_utc'] and fresh['minutes_ahead']==(5*STEPS).tolist()
        for site in SENSORS:
            for field in FIELDS:
                observed = fresh['sites'][site][field]
                target = expected['sites'][site][field]
                if target is None:
                    assert observed is None
                else:
                    for k in ('point','lower','upper'):
                        np.testing.assert_allclose(observed[k],target[k],atol=.002,rtol=0)
        if ix==start:
            with np.load(run/(SENSORS[0]+'.npz')) as a:
                for field in FIELDS:
                    pos = np.flatnonzero(a[field+'_origin']==end)
                    assert len(pos)==1
                    np.testing.assert_allclose(fresh['sites'][SENSORS[0]][field]['point'],
                                               a[field+'_point'][pos[0]],atol=.002,rtol=0)
    try:
        room.update(msg)
    except ValueError:
        pass
    else:
        raise AssertionError('Duplicate bin was accepted')
    gap = room.update(dict(bin_end_unix_utc=end+3600,observations={}))
    assert all(x is None for fields in gap['sites'].values() for x in fields.values())
    return dict(status='passed',horizons_recomputed=288,variables=3,sites=5,stream_updates_replayed=12,
                duplicate_rejected=True,stale_gap_suppressed=True,near_comparison=report['near_comparison'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--data',type=Path,default=ROOT/json.loads((ROOT/'configs/forecasting/co2_24.json').read_text())['processed'])
    args=p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(verify(args.run,args.data),indent=2))
