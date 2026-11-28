"""Timestamped lab-use notices and arrival-time readings from a room forecast."""
from datetime import datetime, timedelta, timezone
import math


def instant(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError('A lab-use timestamp needs a UTC offset')
    return parsed.astimezone(timezone.utc)


def compile_notices(entries):
    notices = []
    for entry in entries:
        key = entry['id']
        if not isinstance(key,str) or not key.strip():
            raise ValueError('A nonempty lab-use ID is required')
        known = instant(entry['known_at'])
        if entry.get('cancelled', False) is True:
            notices.append((known,key,None,None))
            continue
        if ('start' in entry) == ('in_minutes' in entry):
            raise ValueError('Supply either start or in_minutes')
        if 'start' in entry:
            start = instant(entry['start'])
        else:
            minutes = entry['in_minutes']
            if isinstance(minutes,bool) or not isinstance(minutes,(int,float)) or not math.isfinite(minutes) or minutes<0:
                raise ValueError('in_minutes must be finite and nonnegative')
            start = known + timedelta(minutes=minutes)
        end = instant(entry['end']) if 'end' in entry else None
        if end is not None and end<=start:
            raise ValueError('End must follow start')
        notices.append((known,key,start,end))
    return sorted(notices,key=lambda x:x[0])


def use_at_origin(notices, forecast):
    origin = instant(forecast['origin_utc'])
    current = {}
    for known,key,start,end in notices:
        if known>origin:
            break
        current[key] = (start,end)
    uses = []
    for key,(start,end) in current.items():
        if start is None or (end is None and start<origin) or (end is not None and end<=origin):
            continue
        minutes = (start-origin).total_seconds()/60
        step = math.ceil(minutes/5)
        info = dict(id=key,start=start.isoformat(),end=end.isoformat() if end else None,
                    minutes_until_start=minutes,arrival_forecast=None)
        if 1<=step<=len(forecast['minutes_ahead']):
            info['forecast_time_utc'] = (origin+timedelta(minutes=step*5)).isoformat()
            info['arrival_forecast'] = {
                site:{field:({k:series[step-1] for k,series in bands.items()} if bands else None)
                      for field,bands in fields.items()} for site,fields in forecast['sites'].items()}
        uses.append(info)
    return sorted(uses,key=lambda x:x['start'])
