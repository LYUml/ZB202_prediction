import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from zb202.forecasting.lab_use import compile_notices, use_at_origin


class LabUseTests(unittest.TestCase):
    def test_revision_visibility_and_cancellation(self):
        first = '2026-11-07T23:35:00+08:00'
        change = '2026-11-07T23:40:00+08:00'
        notices = compile_notices([
            dict(id='A', known_at=change, in_minutes=31),
            dict(id='A', known_at=first, in_minutes=120),
            dict(id='A', known_at='2026-11-07T23:45:00+08:00', cancelled=True)])
        f = dict(origin_utc=first,minutes_ahead=list(range(5,1441,5)),sites={'site':{'co2_ppm':{'point':list(range(288))}}})
        self.assertEqual(use_at_origin(notices,f)[0]['arrival_forecast']['site']['co2_ppm']['point'],23)
        f['origin_utc'] = change
        self.assertEqual(use_at_origin(notices,f)[0]['arrival_forecast']['site']['co2_ppm']['point'],6)
        f['origin_utc'] = '2026-11-07T23:45:00+08:00'
        self.assertEqual(use_at_origin(notices,f),[])
