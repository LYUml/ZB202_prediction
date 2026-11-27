"""Audit the three two-hour benchmarks using raw aligned labels and historical replay."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts/experiments')]
import climate_forecast as climate
import thermohygro
from zb202.forecasting.inference import FrozenForecaster
from zb202.forecasting.data import digest


def verify(co2, thermal, climate_run):
    c = json.loads((co2/'manifest.json').read_text())
    h = json.loads((thermal/'metrics.json').read_text())
    folder = ROOT/c['protocol']['processed']
    ts, sites, meta = climate.load_data(folder)
    assert meta['aligned_sha256'] == c['aligned_sha256'] == h['aligned_sha256']
    assert c['winner'] == min(c['validation'],key=lambda k:c['validation'][k]['mae_by_step'][23])
    models = joblib.load(thermal/'models.joblib')
    assert digest(Path(thermohygro.__file__)) == h['code_sha256']
    with np.load(folder/'aligned.npz') as d:
        data = {k:d[k][:len(ts)] for k in d}
    frozen = json.loads((co2/'frozen.json').read_text())
    assert Path(frozen['models'][0]).stem == c['winner']
    names = meta['feature_names']
    predictor = FrozenForecaster(frozen['models'],names,[frozen['sha256'][p] for p in frozen['models']])
    physical = torch.load(co2/'balance.pt',weights_only=True)['state_dict']
    residual = torch.load(co2/'balance_residual.pt',weights_only=True)['state_dict']
    for key, value in physical.items():
        torch.testing.assert_close(value,residual['base.'+key],rtol=0,atol=0)
    for split in ('validation','test'):
        lo = datetime.fromisoformat(h['split_start_utc'][split]).timestamp()
        hi = ts[-1]+300 if split=='test' else datetime.fromisoformat(h['split_start_utc']['test']).timestamp()
        assert c['split_start_utc'][split] == h['split_start_utc'][split]
        with np.load(co2/(split+'.npz')) as a:
            utc = a['origin_utc']
            assert utc.min()>=lo and utc.max()+7200<hi
            origins = ts.searchsorted(utc)
            truth = data['targets'][origins[:,None]+climate.STEPS]
            np.testing.assert_array_equal(a['actual_ppm'],truth)
            for model,score in c[split].items():
                pred = a[model]
                assert pred.shape == (len(origins),24,5) and np.isfinite(pred).all()
                np.testing.assert_allclose(np.nanmean(abs(pred-truth),axis=(0,2)),score['mae_by_step'])
            for i in (0,len(origins)//2,-1):
                idx = origins[i]
                history = {k:data[k][idx-47:idx+1] for k in ('timestamps','values','ages')}
                replay = predictor.predict(history,names,np.array([47]))
                np.testing.assert_allclose(replay[0],a[c['winner']][i],atol=.002)
        with np.load(thermal/(split+'.npz')) as a:
            for col,field in enumerate(climate.FIELDS):
                errors = {m:[] for m in thermohygro.MODELS}
                with np.load(climate_run/(field+'.npz')) as prior:
                    for site,(history,obs) in sites.items():
                        key = f'{split}_{site}'
                        utc = a[site+'_utc']
                        assert utc.min()>=lo and utc.max()+7200<hi
                        np.testing.assert_array_equal(utc,prior[key+'_utc'])
                        ix = ts.searchsorted(utc)
                        truth = obs[ix[:,None]+climate.STEPS,col]
                        np.testing.assert_array_equal(truth,prior[key+'_actual'])
                        np.testing.assert_array_equal(truth,a[site+'_actual'][:,:,col])
                        mid = len(ix)//2
                        _,replay = thermohygro.forecast_site(models[site],history[:ix[mid]+1],ts[:ix[mid]+1],ix[mid:mid+1])
                        for m in errors:
                            pred = a[site+'_'+m][:,:,col]
                            assert pred.shape == truth.shape and np.isfinite(pred).all()
                            np.testing.assert_allclose(pred[mid],replay[m][0,:,col],atol=.0001)
                            errors[m].extend(pred[:,-1]-truth[:,-1])
                for m,err in errors.items():
                    np.testing.assert_allclose(np.nanmean(abs(np.array(err))),h['scores'][split][m][field]['120']['mae'])
                assert h['winners'][field] == min(errors,key=lambda m:h['scores']['validation'][m][field]['120']['mae'])
    ex = json.loads((co2/'example.json').read_text())
    hx = thermohygro.latest(folder,thermal)
    assert hx['origin_utc'] == ex['origin_utc']
    np.testing.assert_array_equal(np.array(ex['target_bin_end_unix_utc'])-ex['origin_unix_utc'],
                                  np.array(hx['minutes_ahead'])*60)
    for i,site in enumerate(ex['target_names']):
        hx['sites'][site]['co2_ppm'] = np.array(ex['predictions_ppm'])[:,i].tolist()
    (co2/'room-example.json').write_text(json.dumps(hx,indent=2,allow_nan=False))
    return dict(status='passed',aligned_sha256=meta['aligned_sha256'],steps=24,minutes_per_step=5,
                sites=len(sites),co2_winner=c['winner'],thermal_winners=h['winners'],
                checks=['all CO2 horizon scores','raw label and split boundaries','frozen physical backbone',
                        'history-only replay','paired temperature/RH baseline labels','common forecast timestamps'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('co2','thermal','climate'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.co2,args.thermal,args.climate),indent=2))
