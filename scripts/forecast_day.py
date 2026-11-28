"""Emit a 24-hour forecast, then optionally update on finalized five-minute JSON lines."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from zb202.forecasting.day import RollingRoom, load_snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'artifacts/forecasting/day-20261127')
    p.add_argument('--processed',type=Path,default=ROOT/json.loads((ROOT/'configs/forecasting/co2_24.json').read_text())['processed'])
    p.add_argument('--origin',help='Initial completed bin, ISO timestamp with timezone; defaults to the latest.')
    activity = p.add_mutually_exclusive_group()
    activity.add_argument('--activity-model',type=Path,help='Calibrated event correction for this day run')
    activity.add_argument('--baseline',action='store_true',help='Replay the original day model without event corrections')
    p.add_argument('--lab-uses',type=Path,help='JSON array of timestamped lab-use notices')
    p.add_argument('--use-in-minutes',type=float,help='Announce a lab visit this many minutes after the initial origin')
    p.add_argument('--stream',action='store_true',help='Read finalized bins from stdin and flush a forecast for each.')
    args = p.parse_args()
    torch.set_num_threads(2)
    activity_model = args.activity_model
    if not args.baseline and activity_model is None and args.run.resolve()==(ROOT/'artifacts/forecasting/day-20261127').resolve():
        activity_model = ROOT/'artifacts/forecasting/activity-20261127/activity.joblib'
    room = RollingRoom(args.run,activity_model)
    d,meta = load_snapshot(args.processed,ROOT)
    if meta['feature_names']!=room.names:
        p.error('Input schema differs from the frozen schema')
    stop = len(d['timestamps'])
    if args.origin:
        dt = datetime.fromisoformat(args.origin)
        if dt.tzinfo is None: p.error('Timezone required')
        matches = np.flatnonzero(d['timestamps']==dt.timestamp())
        if len(matches)!=1: p.error('Origin must match a completed bin')
        stop = int(matches[0]+1)
    room.prime({k:v[:stop] for k,v in d.items()})
    if args.lab_uses:
        room.add_notices(json.loads(args.lab_uses.read_text()))
    if args.use_in_minutes is not None:
        from datetime import timezone
        when = datetime.fromtimestamp(int(d['timestamps'][stop-1]),timezone.utc).isoformat()
        room.add_notices([dict(id='manual',known_at=when,in_minutes=args.use_in_minutes)])
    print(json.dumps(room.predict(),allow_nan=False),flush=True)
    if args.stream:
        for line in sys.stdin:
            if line.strip():
                print(json.dumps(room.update(json.loads(line)),allow_nan=False),flush=True)


if __name__=='__main__':
    main()
