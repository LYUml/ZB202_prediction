"""Replay the frozen climate models against saved predictions and audit timestamps."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import climate_forecast as climate


def verify(run):
    report = json.loads((run/'metrics.json').read_text())
    times, sites, meta = climate.load_data(Path(report['data']))
    assert meta['aligned_sha256'] == report['aligned_sha256']
    assert climate.digest(Path(climate.__file__)) == report['script_sha256']
    bundle = joblib.load(run/'winners.joblib')
    result = {}
    for col, field in enumerate(climate.FIELDS):
        target = report['targets'][field]
        winner = min(target['scores']['validation'],
                     key=lambda name: target['scores']['validation'][name]['pooled']['120']['mae'])
        assert target['winner'] == winner
        with np.load(run/(field+'.npz')) as archive:
            for split in ('validation', 'test'):
                start = datetime.fromisoformat(report['split_start_utc'][split]).timestamp()
                stop = times[-1]+300 if split == 'test' else datetime.fromisoformat(
                    report['split_start_utc']['test']).timestamp()
                errors = []
                for site, (values, observed) in sites.items():
                    key = f'{split}_{site}'
                    ts = archive[key+'_utc']
                    assert ts.min() >= start and ts.max()+7200 < stop
                    origins = times.searchsorted(ts)
                    truth = observed[origins[:, None]+climate.STEPS, col]
                    np.testing.assert_array_equal(truth, archive[key+'_actual'])
                    pred = archive[key+'_'+winner]
                    errors.append(pred[:, -1]-truth[:, -1])
                    idx = len(origins)//2
                    origin = origins[idx]
                    # Only the prefix is available to the reloaded model.
                    x, ok = climate.features(values[:origin+1], times[:origin+1], origins[idx:idx+1])
                    assert ok[0]
                    replay = climate.predict(bundle[field][site], x, values[origin:origin+1, col])
                    np.testing.assert_allclose(replay[0], pred[idx], atol=1e-8)
                mae = np.nanmean(abs(np.concatenate(errors)))
                np.testing.assert_allclose(mae, target['scores'][split][winner]['pooled']['120']['mae'])
                result[field+'_'+split] = float(mae)
    print(json.dumps(dict(status='passed', replayed_120min_mae=result), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    verify(parser.parse_args().run_dir)
