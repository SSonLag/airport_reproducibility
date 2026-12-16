"""Replay the current manuscript's weekly MinT-S comparisons."""
import argparse
import csv
import json
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EVALUATION = ROOT / 'results'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--forecast-root', type=Path, default=ROOT / 'data')
parser.add_argument('--output', type=Path, default=ROOT / 'work' / 'mint_s_wape.csv')
args = parser.parse_args()
for name, expected_hash in json.loads((ROOT / 'checksums.json').read_text()).items():
    path = ROOT / name
    with path.open('rb') as stream:
        actual_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual_hash != expected_hash:
        raise SystemExit(f'Input checksum mismatch: {name}. Run git lfs pull.')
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
rows = []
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
                rows.append({
                    'model': model, 'composition': structure,
                    'level': 'total' if name == 'europe' else name,
                    'period': period, 'wape_pct': value,
                })

args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps({'status': 'passed', 'primary_origins': 153, 'subsequent_origins': 35,
                  'wape_points_checked': len(rows)}, indent=2))
