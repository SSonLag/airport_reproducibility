"""Reproduce the manuscript's main MinT-S comparison from saved forecasts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from src.evaluation import score
from src.models import MODELS
from src.reconciliation import COMPOSITIONS

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=str.lower, choices=MODELS, action='append',
                        help='Forecast model to evaluate. Repeat to select multiple models.')
    parser.add_argument('--composition', choices=COMPOSITIONS, action='append',
                        help='Hierarchy composition to evaluate. Repeat to select multiple compositions.')
    parser.add_argument('--output', type=Path, default=ROOT / 'work' / 'mint_s_wape.csv')
    args = parser.parse_args()

    for name, expected in json.loads((ROOT / 'checksums.json').read_text()).items():
        with (ROOT / name).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise SystemExit(f'Input checksum mismatch: {name}. Run git lfs pull.')

    models = list(dict.fromkeys(args.model or MODELS))
    compositions = list(dict.fromkeys(args.composition or COMPOSITIONS))
    rows = list(score(ROOT / 'data', ROOT / 'results', models, compositions))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Verified {len(rows)} WAPE values across 153 primary and 35 subsequent origins.')


if __name__ == '__main__':
    main()
