#!/usr/bin/env python3
"""Run the remaining corrected forecasters, then hierarchy/event analysis.

--dry-run prints commands only; it does not import models, fit, or evaluate.
"""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.module import MODELS
from src.atm_selected_models import SELECTED_12, REUSED_3, NEW_9
from src.checkpoint_storage import POLICY as STORAGE_POLICY

COMPLETED = {'seasonal_naive_364', 'dlinear', 'olinear', 'resnet18'}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['all','forecast','merge','analysis','verify'], default='all')
    p.add_argument('--preset', choices=['remaining','selected12'], default='remaining',
                   help='selected12 reuses three completed models and fits only the other nine')
    p.add_argument('--models', nargs='+', default=['remaining'],
                   help='remaining (14), all (18), or explicit names')
    p.add_argument('--forecast-dir', type=Path)
    p.add_argument('--analysis-dir', type=Path)
    p.add_argument('--reuse-dir', type=Path, default=ROOT/'outputs/prospective_2026-11-04')
    p.add_argument('--combined-dir', type=Path, default=ROOT/'outputs/prospective_atm_selected_12_combined')
    p.add_argument('--legacy-root', type=Path,
                   default=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'))
    p.add_argument('--data-panel', type=Path)
    p.add_argument('--economic-dir', type=Path, default=ROOT/'dataset/economic_2026-11-02')
    p.add_argument('--candidate-grid', type=Path)
    p.add_argument('--device', default='auto')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    if a.preset == 'selected12':
        if a.models != ['remaining']:
            p.error('selected12 fixes the requested 12 models; do not combine it with --models')
        a.models = list(NEW_9)
    if a.phase == 'merge' and a.preset != 'selected12':
        p.error('merge requires --preset selected12')
    if a.models == ['remaining']:
        a.models = [m for m in MODELS if m not in COMPLETED]
    elif a.models == ['all']:
        a.models = list(MODELS)
    if not a.models or set(a.models)-set(MODELS) or len(a.models)!=len(set(a.models)):
        p.error('Require unique known model names')
    if min(a.workers,a.epochs,a.patience,a.batch_size) < 1:
        p.error('Counts must be positive')
    a.forecast_dir = (a.forecast_dir or ROOT/('outputs/prospective_atm_selected_9_v2'
        if a.preset=='selected12' else 'outputs/prospective_atm_remaining_14_v2')).resolve()
    a.analysis_dir = (a.analysis_dir or ROOT/('outputs/atm_structure_events_selected_12_v2'
        if a.preset=='selected12' else 'outputs/atm_structure_events_remaining_14_v2')).resolve()
    a.reuse_dir, a.combined_dir = a.reuse_dir.resolve(), a.combined_dir.resolve()
    if a.forecast_dir == a.analysis_dir:
        p.error('Forecast and analysis directories must differ')
    # Existing four-model results have protocol hashes and must remain intact.
    preserved = {ROOT/'outputs/prospective_2026-11-04',ROOT/'outputs/atm_structure_events_2026-11-06'}
    if a.forecast_dir in preserved or a.analysis_dir in preserved:
        p.error('Choose new directories; the completed four-model outputs are preserved')
    if a.preset=='selected12' and len({a.forecast_dir,a.analysis_dir,a.reuse_dir,a.combined_dir})!=4:
        p.error('Reuse, new forecasts, combined inputs, and analysis require distinct directories')
    return a


def commands(a):
    python = sys.executable
    forecast = [python,str(ROOT/'scripts/run_prospective_experiment.py'),
        '--stage','all','--models',*a.models,'--output-dir',str(a.forecast_dir),
        '--legacy-root',str(a.legacy_root),'--economic-dir',str(a.economic_dir),
        '--device',a.device,'--workers',str(a.workers),'--epochs',str(a.epochs),
        '--patience',str(a.patience),'--batch-size',str(a.batch_size)]
    analysis = [python,str(ROOT/'scripts/run_atm_structure_and_event_experiments.py'),
        '--models',*(SELECTED_12 if a.preset=='selected12' else a.models),
        '--source-dir',str(a.combined_dir if a.preset=='selected12' else a.forecast_dir),
        '--output-dir',str(a.analysis_dir),'--legacy-root',str(a.legacy_root)]
    if a.data_panel:
        forecast += ['--data-panel',str(a.data_panel)]
        analysis += ['--data-panel',str(a.data_panel)]
    if a.candidate_grid:
        forecast += ['--candidate-grid',str(a.candidate_grid)]
    verify = [python,str(ROOT/'scripts/verify_atm_structure_events.py'),
              '--output-dir',str(a.analysis_dir)]
    plans = {'forecast':forecast}
    if a.preset=='selected12':
        plans['merge'] = [python,str(ROOT/'scripts/merge_atm_selected_forecasts.py'),
            '--reuse-source',str(a.reuse_dir),'--new-source',str(a.forecast_dir),
            '--output-dir',str(a.combined_dir)]
    plans.update(analysis=analysis,verify=verify)
    return [(name,cmd) for name,cmd in plans.items() if a.phase=='all' or name==a.phase]


def main():
    args = parse_args()
    print(f'Storage: {STORAGE_POLICY} (model blobs retired after verified prediction saves)',flush=True)
    print(f'Models ({len(args.models)}): '+', '.join(args.models),flush=True)
    if args.preset=='selected12':
        print('Reused (no training): '+', '.join(REUSED_3),flush=True)
    for name,cmd in commands(args):
        print(f'[{name}] {shlex.join(cmd)}',flush=True)
        if not args.dry_run:
            try:
                subprocess.run(cmd,cwd=ROOT,check=True)
            except subprocess.CalledProcessError as exc:
                print(f'[{name}] failed (exit {exc.returncode}). Later stages were not run. '
                      'See the preceding model error and node failure JSON, if present.',file=sys.stderr)
                raise SystemExit(exc.returncode) from None


if __name__=='__main__':
    main()
