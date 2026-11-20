#!/usr/bin/env python3
"""Leakage-controlled OOF / selection / calibration / evaluation entry point."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['preflight', 'all', 'oof', 'select', 'final', 'calibrate', 'evaluate'], default='preflight')
    p.add_argument('--legacy-root', type=Path, default=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'))
    p.add_argument('--data-panel', type=Path, help='Optional portable raw hierarchy NPZ; see run guide')
    p.add_argument('--economic-dir', type=Path, default=ROOT/'dataset/economic_2026-11-02')
    p.add_argument('--output-dir', type=Path, default=ROOT/'outputs/prospective_2026-11-04')
    p.add_argument('--models', nargs='+', default=['seasonal_naive_364', 'dlinear', 'olinear', 'resnet18'],
                   help='Model names, all (18), or remaining (14 excluding the completed four)')
    p.add_argument('--candidate-grid', type=Path, help='JSON: model -> list of {params, learning_rate}')
    p.add_argument('--seeds', nargs='+', type=int, default=[2021, 2022, 2023])
    p.add_argument('--device', default='auto')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--inner-days', type=int, default=90)
    p.add_argument('--train-stride', type=int, default=7)
    p.add_argument('--refit-months', type=int, default=1)
    p.add_argument('--alphas', nargs='+', type=float, default=[1., 100., 10000.])
    p.add_argument('--strengths', nargs='+', type=float, default=[0., .25, .5, 1.])
    p.add_argument('--buffer-days', type=int, default=14)
    p.add_argument('--bootstrap-reps', type=int, default=2000)
    p.add_argument('--block-origins', type=int, default=4)
    p.add_argument('--test-end', default='2026-03-31')
    a = p.parse_args()
    from src.module import MODELS
    if a.models == ['all']:
        a.models = list(MODELS)
    elif a.models == ['remaining']:
        completed = {'seasonal_naive_364', 'dlinear', 'olinear', 'resnet18'}
        a.models = [m for m in MODELS if m not in completed]
    if set(a.models)-set(MODELS):
        p.error(f'Unknown models: {set(a.models)-set(MODELS)}')
    if len(set(a.models)) != len(a.models) or len(set(a.seeds)) != len(a.seeds):
        p.error('Duplicate models/seeds')
    if min(a.workers, a.epochs, a.patience, a.batch_size, a.inner_days, a.train_stride, a.refit_months, a.block_origins) < 1:
        p.error('Counts and intervals must be positive')
    if a.bootstrap_reps < 0 or min(a.alphas) <= 0 or min(a.strengths) < 0 or 0 not in a.strengths or a.buffer_days < 0:
        p.error('Require alpha>0, strengths>=0 including zero, buffer>=0, bootstrap>=0')
    return a


def main():
    args = parse_args()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = str(args.workers)
    from src.prospective_experiment import Experiment
    experiment = Experiment(args)
    experiment.run(args.stage)


if __name__ == '__main__':
    main()
