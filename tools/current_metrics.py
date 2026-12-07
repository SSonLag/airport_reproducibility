"""Replay the current manuscript's weekly MinT-S comparisons."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / 'supplementary_results_20261130/evaluation'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--forecast-root', type=Path, default=ROOT / 'project/outputs/atm_full_period_all11_2026Sep_v1')
args = parser.parse_args()
source = args.forecast_root

def load(path):
    with path.open('rb') as stream:
        if stream.read(42).startswith(b'version https://git-lfs.github.com/spec/'):
            raise SystemExit(f'LFS object not hydrated: {path}. Run git lfs pull with repository access.')
    return np.load(path)

with load(EVALUATION / 'evaluation_masks.npz') as archive:
    ids = archive['ids']
    masks = {'primary': archive['primary_mask'], 'subsequent': archive['followup_mask']}
assert len(ids) == 192 and not (masks['primary'] & masks['subsequent']).any()
assert [int(mask.sum()) for mask in masks.values()] == [153, 35]
with load(source / 'hierarchy.npz') as archive:
    levels = archive['levels']
with load(source / 'actuals.npz') as archive:
    actual = archive['actual']
    if 'ids' in archive:
        np.testing.assert_array_equal(archive['ids'], ids)
with (EVALUATION / 'metrics.csv').open() as stream:
    expected = {
        (row['model'], row['structure'], row['level'], row['period']): float(row['wape_pct'])
        for row in csv.DictReader(stream) if row['method'] == 'MinT-S'
    }
assert len(expected) == 176 and len({key[0] for key in expected}) == 11
count = 0
for model in sorted({key[0] for key in expected}):
    with load(source / 'base' / model / 'forecasts.npz') as archive:
        base = archive['prediction']
        np.testing.assert_array_equal(archive['ids'], ids)
    for structure in ('2', '3-state', '3-region', '4'):
        with load(source / model / 'weekly' / structure / 'projection.npz') as archive:
            projection, indices = archive['P'], archive['node_indices']
        for period, mask in masks.items():
            y = actual[mask][:, :, indices]
            forecast = base[mask][:, :, indices] @ projection.T
            airport = levels[indices] == 'airport'
            total = levels[indices] == 'europe'
            np.testing.assert_allclose(forecast[:, :, airport].sum(axis=2), forecast[:, :, total][:, :, 0], atol=1e-5)
            for name, select in [('airport', airport), ('europe', total)]:
                observed = y[:, :, select]
                value = 100 * np.abs(forecast[:, :, select] - observed).sum() / observed.sum()
                np.testing.assert_allclose(value, expected[model, structure, name, period], rtol=0, atol=1e-9)
                count += 1
print(json.dumps({'status': 'passed', 'primary_origins': 153, 'subsequent_origins': 35,
                  'wape_points_checked': count}, indent=2))
