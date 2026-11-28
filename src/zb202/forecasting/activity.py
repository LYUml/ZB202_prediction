"""Event-only residual features for the verified two-hour room forecast."""
import numpy as np


def activity_features(data, names):
    counts = []
    triggers = []
    for suffix in ('/last_occupancy_event','/last_magnet_event'):
        cols = [i for i,name in enumerate(names) if name.endswith(suffix)]
        value = data['values'][:,cols]
        age = data['ages'][:,cols]
        fresh = (age>=0)&(age<300)&np.isfinite(value)
        for state in (0,1):
            counts.append((fresh&(value==state)).sum(axis=1))
        positive = fresh&(value==1)
        if suffix=='/last_magnet_event':
            previous = np.roll(value,1,axis=0)
            previous[0] = np.nan
            positive |= fresh&np.isfinite(previous)&(previous!=value)
        triggers.append(positive.any(axis=1))
    signal = np.any(triggers,axis=0)
    ends = np.arange(1,len(signal)+1)
    cumulative = np.r_[0,signal.cumsum()]
    previous_count = cumulative[ends-1]-cumulative[np.maximum(0,ends-7)]
    active = cumulative[ends]-cumulative[np.maximum(0,ends-6)]>0
    onset = signal&(previous_count==0)
    features = []
    for count in counts:
        c = np.r_[0,count.cumsum()]
        for bins in (1,3,6):
            features.append(np.log1p(c[ends]-c[np.maximum(0,ends-bins)]))
    features.extend([onset, active])
    return np.column_stack(features), active, signal, onset
