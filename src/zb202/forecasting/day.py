"""Rolling five-minute room forecasts with a frozen two-hour prefix."""
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .activity import activity_features
from .data import SENSORS, digest
from .inference import FrozenForecaster
from .lab_use import compile_notices, use_at_origin

FIELDS = ('co2_ppm', 'temperature_c', 'relative_humidity_pct')
STEPS = np.arange(1, 289)
KNOTS = np.array([36, 48, 72, 96, 144, 216, 288])
LAGS = np.array([0, 1, 3, 6, 12, 24, 48])
METHODS = ('hold', 'previous_day', 'ridge')


def load_snapshot(folder, root):
    meta = json.loads((folder/'manifest.json').read_text())
    path = folder/'aligned.npz'
    if digest(path) != meta['aligned_sha256']:
        raise ValueError('Snapshot hash mismatch')
    stop = json.loads((root/meta['config']['snapshot']/'manifest.json').read_text())['stop']
    with np.load(path) as a:
        n = a['timestamps'].searchsorted(datetime.fromisoformat(stop).timestamp(), side='right')
        data = {k:a[k][:n] for k in ('values','ages','timestamps')}
    if np.any(np.diff(data['timestamps']) != 300):
        raise ValueError('Expected a regular five-minute snapshot')
    return data, meta


def observations(data, names):
    cols = [[names.index(f'{site}/{field}') for field in FIELDS] for site in SENSORS]
    age = data['ages'][:,cols]
    v = data['values'][:,cols]
    return np.where((age>=0)&(age<=900),v,np.nan), np.where((age>=0)&(age<300),v,np.nan)


def design(values, times, origins):
    anchor = values[origins, None]
    lagged = values[origins[:, None]-LAGS]
    present = np.isfinite(lagged)
    local = times[origins]+8*3600
    phase = local * (2*np.pi/86400)
    return np.column_stack((np.where(present,lagged,anchor), present, np.sin(phase),
                            np.cos(phase), (local//86400+3)%7 >= 5))


def train_ridge(values, labels, times, stop):
    ix = np.arange(48,stop-288)
    ix = ix[np.isfinite(values[ix])]
    x = design(values,times,ix)
    models = []
    for step in KNOTS:
        delta = labels[ix+step]-values[ix]
        valid = np.isfinite(delta)
        models.append(make_pipeline(StandardScaler(),Ridge(alpha=30)).fit(x[valid],delta[valid]))
    return models


def paths(values, times, ix, prefix, models, methods=METHODS):
    """Extend each eligible origin using recorded values at or before that origin."""
    terminal = prefix[:,-1:]
    tail = STEPS[24:]
    result = {}
    for method in methods:
        if method == 'hold':
            future = np.broadcast_to(terminal,(len(ix),len(tail)))
        elif method == 'previous_day':
            indices = ix[:,None]+tail-288
            prior = values[np.maximum(indices,0)]
            prior = np.where((indices>=0)&np.isfinite(prior),prior,terminal)
            blend = np.minimum((tail-24)/12,1)
            future = terminal + (prior-terminal)*blend
        elif method == 'ridge':
            x = design(values,times,ix)
            anchors = np.column_stack([terminal]+[values[ix]+m.predict(x) for m in models])
            knots = np.r_[24,KNOTS]
            right = knots.searchsorted(tail)
            frac = (tail-knots[right-1])/(knots[right]-knots[right-1])
            future = anchors[:,right-1]*(1-frac)+anchors[:,right]*frac
        else:
            raise ValueError('Unknown extension '+method)
        result[method] = np.column_stack((prefix,future))
    return result


def prefixes(data, names, vals, origins, co2):
    result = np.full((len(origins),24,len(SENSORS),len(FIELDS)),np.nan)
    history = vals[origins[:,None]-np.arange(48),:,0]
    ok = np.isfinite(history).mean(axis=(1,2))>=co2.cfg['minimum_co2_input_coverage']
    ok &= np.isfinite(vals[origins,:,0]).all(axis=1)
    if ok.any():
        result[ok,:,:,0] = co2.predict(data,names,origins[ok])
    for j in range(len(SENSORS)):
        ok = np.isfinite(vals[origins[:,None]-LAGS,j,1:]).all(axis=(1,2))
        result[ok,:,j,1:] = vals[origins[ok],None,j,1:]
    return result


class RollingRoom:
    """Update from finalized UTC bins. Empty bins represent a gap in observations."""
    def __init__(self, run, activity_model=None):
        self.bundle = joblib.load(run/'day.joblib')
        self.names = self.bundle['names']
        self.co2 = FrozenForecaster([run/'near.pt'],self.names,[self.bundle['checkpoint_sha256']])
        self.data = None
        self.notices = []
        self.activity_model = joblib.load(activity_model) if activity_model else None
        if self.activity_model and self.activity_model['base_sha256'] != digest(run/'day.joblib'):
            raise ValueError('Activity model was calibrated against a different day model')

    def add_notices(self, entries):
        self.notices = sorted(self.notices + compile_notices(entries),key=lambda x:x[0])

    def prime(self, data):
        if len(data['timestamps'])<49 or np.any(np.diff(data['timestamps'])!=300):
            raise ValueError('Require at least 49 consecutive five-minute history bins')
        self.data = {k:data[k][-289:].copy() for k in ('values','ages','timestamps')}

    def predict(self):
        d = self.data
        ix = np.array([len(d['timestamps'])-1])
        vals,_ = observations(d,self.names)
        near = prefixes(d,self.names,vals,ix,self.co2)
        correction = None
        if self.activity_model:
            event_x, active, _, _ = activity_features(d,self.names)
            if active[-1]:
                correction = self.activity_model['coefficients'] @ event_x[-1]
        result = dict(origin_utc=datetime.fromtimestamp(int(d['timestamps'][-1]),timezone.utc).isoformat(),
                      minutes_ahead=(STEPS*5).tolist(),nominal_coverage=.90,sites={})
        for j,s in enumerate(SENSORS):
            result['sites'][s] = {}
            for f,field in enumerate(FIELDS):
                prefix = near[:,:,j,f]
                if not np.isfinite(prefix).all():
                    result['sites'][s][field] = None
                    continue
                method = self.bundle['winners'][field]
                p = paths(vals[:,j,f],d['timestamps'],ix,prefix,self.bundle['models'][s,field],[method])[method][0]
                radius = self.bundle['radii'][s,field,method]
                if correction is not None and self.activity_model['scales'][field]:
                    p[:24] += self.activity_model['scales'][field]*correction[f,j]
                    radius = radius.copy()
                    radius[:24] = self.activity_model['radii'][field,'selected'][:,j]
                result['sites'][s][field] = dict(point=p.tolist(),lower=(p-radius).tolist(),upper=(p+radius).tolist())
        result['activity_adjusted_fields'] = [
            field for field in FIELDS if correction is not None and self.activity_model['scales'][field]
            and any(site[field] is not None for site in result['sites'].values())]
        result['lab_uses'] = use_at_origin(self.notices,result)
        reports = []
        for col,name in enumerate(self.names):
            if name.endswith(('/last_occupancy_event','/last_magnet_event')):
                age = d['ages'][-1,col]
                value = d['values'][-1,col]
                if np.isfinite(value) and 0<=age<=1800:
                    reports.append(dict(sensor=name,value=int(value),age_seconds=float(age)))
        result['recent_activity_reports'] = reports
        return result

    def update(self, message):
        """Accept one finalized bin with readings and their actual event timestamps."""
        if 'lab_uses' in message and 'bin_end_unix_utc' not in message:
            self.add_notices(message['lab_uses'])
            return self.predict()
        notices = compile_notices(message.get('lab_uses',[]))
        end = message['bin_end_unix_utc']
        prev = int(self.data['timestamps'][-1])
        if not isinstance(end,int) or end<=prev or (end-prev)%300:
            raise ValueError('New bin must advance the five-minute grid')
        names = [f'{site}/{field}' for site in SENSORS for field in FIELDS]
        names += [name for name in self.names if name.endswith(('/last_occupancy_event','/last_magnet_event'))]
        readings = {}
        for name,obs in message['observations'].items():
            if name not in names or not np.isfinite(obs['value']) or not end-300<obs['event_unix_utc']<=end:
                raise ValueError('Invalid observation '+name)
            if name.endswith(('/last_occupancy_event','/last_magnet_event')) and obs['value'] not in (0,1):
                raise ValueError('Expected a binary event')
            readings[self.names.index(name)] = obs
        times = np.arange(max(prev+300,end-288*300),end+1,300)
        age = self.data['ages'][-1]+(times-prev)[:,None]
        ttl = np.array([1800 if name.endswith(('/last_occupancy_event','/last_magnet_event')) else 900 for name in self.names])
        values = np.where(age<=ttl,self.data['values'][-1],np.nan)
        for col,obs in readings.items():
            values[-1,col] = obs['value']
            age[-1,col] = end-obs['event_unix_utc']
        for k,v in [('timestamps',times),('values',values),('ages',age)]:
            self.data[k] = np.concatenate([self.data[k],v])[-289:]
        self.notices = sorted(self.notices+notices,key=lambda x:x[0])
        return self.predict()
