#!/usr/bin/env python3
"""Compare Lasso/ExtraTrees residual heads and jointly trained direct inputs."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir', type=Path, default=ROOT/'outputs/prospective_2026-11-04')
    p.add_argument('--output-dir', type=Path, default=ROOT/'outputs/information_methods_2026-11-04')
    p.add_argument('--stage', choices=['preflight', 'all', 'select', 'final', 'calibrate', 'evaluate'], default='preflight')
    p.add_argument('--methods', nargs='+', choices=['lasso', 'extra_trees', 'direct'], default=['lasso', 'extra_trees', 'direct'])
    p.add_argument('--models', nargs='+', help='Subset of completed source models; default all source models')
    p.add_argument('--direct-models', nargs='+', help='Neural subset for direct input; default all source neural models')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--device', default='auto')
    p.add_argument('--lasso-alphas', nargs=3, type=float, default=[.0001, .001, .01])
    p.add_argument('--trees', type=int, default=100)
    p.add_argument('--direct-budget', type=int, choices=range(1, 11), default=10,
                   help='Default 10 matches residual Validation evaluations; smaller values are smoke runs')
    p.add_argument('--direct-epochs', type=int, help='Override source epoch cap for direct models')
    p.add_argument('--bootstrap-reps', type=int, help='Default source replication count')
    a = p.parse_args()
    if min(a.workers, a.trees) < 1 or min(a.lasso_alphas) <= 0:
        p.error('workers/trees/alpha must be positive')
    if len(set(a.methods)) != len(a.methods) or (a.models and len(set(a.models)) != len(a.models)):
        p.error('Duplicate methods/models')
    if a.direct_epochs is not None and a.direct_epochs < 1:
        p.error('direct-epochs must be positive')
    if a.bootstrap_reps is not None and a.bootstrap_reps < 0:
        p.error('bootstrap-reps must be nonnegative')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = str(a.workers)
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/airport-information-methods-mpl')
    from src.information_methods import run_comparison
    run_comparison(a)


if __name__ == '__main__':
    main()
