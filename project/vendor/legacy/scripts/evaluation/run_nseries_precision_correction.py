#!/usr/bin/env python3
"""Recompute NSeries and its downstream Phase-B analyses without training.

The original Phase-B directory is read-only input. Other methods' forecasts
and diagnostics are reused exactly; corrected NSeries uses covariance diag(S1)
and precision diag(1/(S1)). Outputs are isolated in a dated revision directory.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = ROOT / 'outputs/tables/phase_b'
DEFAULT_OUTPUT = ROOT / 'outputs/tables/phase_b_nseries_precision_2026-10-02'
LEGACY_COLUMNS = {'Calibration NAM': 'Calibration MSESS',
                  'Positive NAM Windows': 'Positive MSESS Windows',
                  'Window Mean NAM': 'Window Mean MSESS',
                  'Window Minimum NAM': 'Window Minimum MSESS'}
LEGACY_POLICIES = {'Best Gain': 'CLES', 'S3 Alignment-only': 'SAS', 'Oracle-best': 'OMS'}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def replace_rows(path: Path, replacement: pd.DataFrame) -> None:
    """Replace only NSeries rows for the recomputed forecasters."""
    previous = pd.read_csv(path)
    models = replacement['Base Forecaster'].unique()
    keep = ~(previous['Reconciliation'].eq('NSeries') & previous['Base Forecaster'].isin(models))
    result = pd.concat([previous.loc[keep], replacement], ignore_index=True)
    assert len(result) == len(previous), (path, len(previous), len(result))
    result.to_csv(path, index=False)


def recompute(args: argparse.Namespace) -> None:
    if args.output_root.resolve() == args.baseline.resolve():
        raise ValueError('Output must differ from the historical baseline.')
    detail = load('nseries_corrected_detail', ROOT / 'scripts/evaluation/run_phase_b_detailed_analysis.py')
    sup = detail.SUP
    oracle = load('nseries_corrected_oracle', ROOT / 'scripts/evaluation/run_phase_b_oracle_comparison.py')
    driver_args = SimpleNamespace(output_dir=args.output_root / 'detailed_analysis',
        phase_dir=args.output_root, bootstrap_reps=1000,
        interaction_bootstrap_reps=200, block_length=4, seed=20260829,
        target_condition_number=1e10, benchmark_repeats=1)
    run_args = detail.supplement_args(driver_args)
    # Fail before any regeneration could trigger ETS/SARIMA fitting.
    for key in sup.STATISTICAL_MODELS:
        for filename in ('audit.json', 'panel.npz', 'sample_index.csv'):
            if not (run_args.statistical_cache_dir / key / filename).is_file():
                raise FileNotFoundError(f'Saved statistical forecast required: {key}/{filename}')
    baseline_diagnostic = args.baseline / 'detailed_analysis/diagnostic_panel_forecaster_horizon_method.csv'
    diagnostic = pd.read_csv(baseline_diagnostic).rename(columns=LEGACY_COLUMNS)
    old_diagnostic = diagnostic.copy()
    origin = pd.read_csv(args.baseline / 'detailed_analysis/origin_level_airport_performance.csv')
    old_origin = origin.copy()
    hierarchy = sup.load_original_hierarchy(run_args)
    for key in sup.STATISTICAL_MODELS:
        if sup.load_statistical_cache(run_args, hierarchy, key) is None:
            raise ValueError(f'Statistical cache contract mismatch; refusing refit: {key}')
    s = hierarchy['summing_matrix']
    corrected, counts = sup.nseries_projection(s)
    legacy, _ = sup.MATRIX.LOW_RANK.reconcile_mint(s, np.diag(counts))
    np.testing.assert_allclose(corrected @ s, s, atol=1e-11)
    projection_gap = float(np.max(np.abs(corrected - legacy)))
    frames = {name: [] for name in ('relative_accuracy_by_series', 'average_relative_accuracy',
        'absolute_metrics_by_level', 'coherence_audit', 'average_relative_accuracy_by_origin')}
    audits = []
    for model_key in detail.MODEL_KEYS:
        model = sup.DISPLAY_MODELS[model_key]
        print(f'nseries_start model={model_key}', flush=True)
        panel, _ = sup.build_panel(run_args, hierarchy, model_key)
        cal_mask, test_mask, _ = sup.MATRIX.CORE.temporal_masks(panel.sample_index)
        cal_index = panel.sample_index.loc[cal_mask].reset_index(drop=True)
        test_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
        ca, cb = panel.actual[cal_mask], panel.base_forecast[cal_mask]
        ta, tb = panel.actual[test_mask], panel.base_forecast[test_mask]
        cf, tf = cb @ corrected.T, tb @ corrected.T
        old_tf = tb @ legacy.T
        a_slice = panel.airport_slice
        maximum_coherence_gap = float(np.max(np.abs(tf - tf[:, a_slice] @ s.T)))
        assert maximum_coherence_gap < 1e-7
        replay_gap = 0.
        for h in range(1, 29):
            cs, ts = cal_index['lead'].eq(h).to_numpy(), test_index['lead'].eq(h).to_numpy()
            row_mask = diagnostic['Base Forecaster'].eq(model) & diagnostic['Horizon'].eq(h) & diagnostic['Reconciliation'].eq('NSeries')
            assert int(row_mask.sum()) == 1
            previous = old_diagnostic.loc[row_mask].iloc[0]
            b_abs, den, b_wape = detail.wape_components(ta[ts, a_slice], tb[ts, a_slice])
            _, _, old_wape = detail.wape_components(ta[ts, a_slice], old_tf[ts, a_slice])
            replay_gap = max(replay_gap, abs(old_wape - previous['Future Airport WAPE']))
            np.testing.assert_allclose(b_abs, previous['Test Base Airport Absolute Error'], rtol=1e-9, atol=1e-5)
            np.testing.assert_allclose(den, previous['Test Airport Absolute Actual'], rtol=1e-12)
            alignment = detail.correction_alignment(ca[cs, a_slice], cb[cs, a_slice], cf[cs, a_slice])
            windows = detail.window_statistics(cal_index.loc[cs].reset_index(drop=True), ca[cs], cb[cs], cf[cs], a_slice)
            bootstrap = detail.bootstrap_wape_gain(
                np.abs(cb[cs, a_slice] - ca[cs, a_slice]).sum(axis=1),
                np.abs(cf[cs, a_slice] - ca[cs, a_slice]).sum(axis=1),
                np.abs(ca[cs, a_slice]).sum(axis=1), 1000, 4,
                detail.deterministic_seed(20260829, model, h, 'NSeries', 'calibration'))
            r_abs, _, r_wape = detail.wape_components(ta[ts, a_slice], tf[ts, a_slice])
            o_abs, _, o_wape = detail.wape_components(ta[ts], tf[ts])
            values = {**alignment, **windows, **bootstrap,
                'Test Reconciled Airport Absolute Error': r_abs,
                'Future Airport WAPE': r_wape, 'Future Airport WAPE Gain': b_wape - r_wape,
                'Test Reconciled Overall Absolute Error': o_abs,
                'Future Overall WAPE': o_wape,
                'Future Overall WAPE Gain': float(previous['Test Base Overall WAPE']) - o_wape,
                **{f'Future AveRel{metric}': detail.series_relative_geomean(ta[ts], tb[ts], tf[ts], metric)
                   for metric in ('MAE', 'RMSE', 'MAPE')}}
            for column, value in values.items():
                diagnostic.loc[row_mask, column] = value
        assert replay_gap < 1e-9, (model, replay_gap)
        for date in test_index['origin_date'].drop_duplicates():
            selected = test_index['origin_date'].eq(date).to_numpy()
            date_string = str(pd.Timestamp(date).date())
            mask = origin['Base Forecaster'].eq(model) & origin['Origin Date'].eq(date_string) & origin['Reconciliation'].eq('NSeries')
            assert mask.sum() == 1
            r_abs, den, r_wape = detail.wape_components(ta[selected, a_slice], tf[selected, a_slice])
            b_abs = float(np.abs(tb[selected, a_slice] - ta[selected, a_slice]).sum())
            for column, value in {'Reconciled Absolute Error': r_abs, 'Airport WAPE': r_wape,
                'Airport WAPE Gain': (b_abs - r_abs) / den}.items():
                origin.loc[mask, column] = value
        forecasts = {'Base': tb, 'NSeries': tf}
        rel, avg, absolute, coherence = sup.evaluate_relative(model_key, panel, ta, forecasts)
        by_origin = sup.origin_relative_metrics(model_key, panel, test_index, ta, forecasts)
        for name, frame in zip(frames, (rel, avg, absolute, coherence, by_origin), strict=True):
            frames[name].append(frame.loc[frame['Reconciliation'].eq('NSeries')])
        audits.append({'Model Key': model_key, 'Base Forecaster': model,
            'Legacy NSeries WAPE replay maximum difference': replay_gap,
            'Corrected maximum coherence gap': maximum_coherence_gap,
            'Calibration Rows': int(cal_mask.sum()), 'Test Rows': int(test_mask.sum())})
        print(f'nseries_done model={model_key} replay_gap={replay_gap:.3g} coherence_gap={maximum_coherence_gap:.3g}', flush=True)
    # Methods other than NSeries are reused exactly, including historical choices
    # about AveRel zero handling and selector boundaries (separate future steps).
    unchanged = ~diagnostic['Reconciliation'].eq('NSeries')
    pd.testing.assert_frame_equal(diagnostic.loc[unchanged], old_diagnostic.loc[unchanged])
    unchanged_origins = ~origin['Reconciliation'].eq('NSeries')
    pd.testing.assert_frame_equal(origin.loc[unchanged_origins], old_origin.loc[unchanged_origins])
    args.output_root.mkdir(parents=True, exist_ok=True)
    for name in ('benchmark_fast', 'benchmark_sarima'):
        destination = args.output_root / name
        destination.mkdir(exist_ok=True)
        for path in (args.baseline / name).iterdir():
            if path.suffix in ('.csv', '.json'):
                shutil.copy2(path, destination / path.name)
        models = pd.read_csv(destination / 'absolute_metrics_by_level.csv')['Base Forecaster'].unique()
        for stem, pieces in frames.items():
            replacement = pd.concat(pieces, ignore_index=True)
            replacement = replacement.loc[replacement['Base Forecaster'].isin(models)]
            replace_rows(destination / f'{stem}.csv', replacement)
        avg = pd.read_csv(destination / 'average_relative_accuracy.csv')
        avg.loc[avg['Level'].eq('Overall')].to_csv(destination / 'average_relative_accuracy_overall.csv', index=False)
        airport = pd.read_csv(destination / 'absolute_metrics_by_level.csv')
        airport = airport.loc[airport['Level'].eq('Airport')]
        model_order = list(pd.read_csv(args.baseline / name / 'matrix_airport_wape.csv').iloc[:, 0])
        matrix = airport.pivot(index='Base Forecaster', columns='Reconciliation', values='WAPE').reindex(index=model_order, columns=sup.METHODS)
        matrix.to_csv(destination / 'matrix_airport_wape.csv')
        matrix.rsub(matrix['Base'], axis=0).to_csv(destination / 'matrix_airport_wape_gain.csv')
        for metric in ('AveRelMAE', 'AveRelRMSE', 'AveRelMAPE'):
            avg.loc[avg['Level'].eq('Overall')].pivot(index='Base Forecaster', columns='Reconciliation', values=metric).reindex(index=model_order, columns=sup.METHODS).to_csv(destination / f'matrix_{metric.lower()}.csv')
        pd.DataFrame(sup.METHOD_CATALOG, columns=['Method', 'Family', 'Definition']).to_csv(destination / 'method_catalog.csv', index=False)
        config_path = destination / 'run_config.json'
        config = json.loads(config_path.read_text())
        config.update(nseries_precision='diag(1 / (S @ ones(bottom_count)))',
            correction_date='2026-10-02', correction_scope='NSeries only; other methods copied from baseline',
            method_catalog=[dict(method=m, family=f, definition=d) for m,f,d in sup.METHOD_CATALOG])
        config_path.write_text(json.dumps(config, indent=2) + '\n')
    matrix = pd.read_csv(args.baseline / 'phase_b_matrix_long.csv')
    rel = pd.concat(frames['average_relative_accuracy'], ignore_index=True)
    abs_metrics = pd.concat(frames['absolute_metrics_by_level'], ignore_index=True)
    for model in rel['Base Forecaster'].unique():
        mask = matrix['Base Forecaster'].eq(model) & matrix['Reconciliation'].eq('NSeries')
        assert mask.sum() == 1
        a = abs_metrics.loc[abs_metrics['Base Forecaster'].eq(model) & abs_metrics['Level'].eq('Airport')].iloc[0]
        r = rel.loc[rel['Base Forecaster'].eq(model) & rel['Level'].eq('Overall')].iloc[0]
        for col in ('MAE','RMSE','MAPE','WAPE'):
            matrix.loc[mask, col] = a[col]
        for col in ('AveRelMAE','AveRelRMSE','AveRelMAPE'):
            matrix.loc[mask, col] = r[col]
        matrix.loc[mask, 'Source'] = 'NSeries corrected precision 2026-10-02'
    original_matrix = pd.read_csv(args.baseline / 'phase_b_matrix_long.csv')
    stable = ~matrix['Reconciliation'].eq('NSeries')
    pd.testing.assert_frame_equal(matrix.loc[stable], original_matrix.loc[stable])
    matrix.to_csv(args.output_root / 'phase_b_matrix_long.csv', index=False)
    pd.DataFrame(audits).to_csv(args.output_root / 'nseries_forecast_replay_audit.csv', index=False)
    before = old_diagnostic.loc[old_diagnostic['Reconciliation'].eq('NSeries')]
    after = diagnostic.loc[diagnostic['Reconciliation'].eq('NSeries')]
    comparison = before.merge(after, on=['Base Forecaster','Horizon'], suffixes=(' Before',' After'))
    comparison.to_csv(args.output_root / 'nseries_condition_before_after.csv', index=False)
    detail_dir = driver_args.output_dir
    detail_dir.mkdir(exist_ok=True)
    diagnostic.to_csv(detail_dir / 'diagnostic_panel_forecaster_horizon_method.csv', index=False)
    origin.to_csv(detail_dir / 'origin_level_airport_performance.csv', index=False)
    print('Recomputing downstream inference, reports and figures', flush=True)
    performance, best, wins = detail.performance_summaries(args.output_root)
    for stem,frame in [('performance_matrix_enriched',performance),('best_reconciliation_by_forecaster',best),('method_win_counts',wins)]:
        frame.to_csv(detail_dir / f'{stem}.csv', index=False)
    detail.holm_bootstrap_inference(origin,1000,4,20260829).to_csv(detail_dir / 'moving_block_bootstrap_airport_wape.csv',index=False)
    friedman, ranks, nemenyi = detail.friedman_nemenyi(args.output_root)
    for stem,frame in [('friedman_tests',friedman),('nemenyi_average_ranks',ranks),('nemenyi_pairwise',nemenyi)]:
        frame.to_csv(detail_dir / f'{stem}.csv',index=False)
    interaction, interaction_boot = detail.interaction_tests(diagnostic,200,20260829)
    interaction.to_csv(detail_dir / 'forecaster_method_interaction.csv',index=False)
    interaction_boot.to_csv(detail_dir / 'forecaster_method_interaction_horizon_bootstrap.csv',index=False)
    correlations = detail.correlation_hypotheses(diagnostic)
    correlations.to_csv(detail_dir / 'mechanism_hypothesis_correlations.csv',index=False)
    decisions, summary, distribution = detail.select_policies(diagnostic)
    for stem,frame in [('selective_policy_decisions',decisions),('selective_policy_summary',summary),('selective_policy_method_distribution',distribution)]:
        frame.to_csv(detail_dir / f'{stem}.csv',index=False)
    detail.make_figures(detail_dir,performance,diagnostic,summary)
    detail.write_report(driver_args,performance,best,wins,interaction,correlations,friedman,summary)
    report_path = detail_dir / 'analysis_report.md'
    report_path.write_text(report_path.read_text().replace(
        'python scripts/evaluation/run_phase_b_detailed_analysis.py',
        'python scripts/evaluation/run_nseries_precision_correction.py'))
    analysis_manifest = {
        'analysis': 'phase_b_detailed_analysis_nseries_corrected', 'date': '2026-10-02',
        'forecaster_count': 12, 'condition_rows': len(diagnostic), 'origin_rows': len(origin),
        'reconciliation_methods': list(detail.METHODS), 'training_performed': False,
        'statistical_refitting_performed': False, 'correction_scope': 'NSeries precision only',
        'bootstrap_repetitions': 1000, 'interaction_bootstrap_repetitions': 200,
        'block_length_origins': 4, 'baseline': str(args.baseline),
        'outputs': sorted(path.name for path in detail_dir.iterdir())}
    (detail_dir / 'analysis_manifest.json').write_text(json.dumps(analysis_manifest, indent=2) + '\n')
    oracle_args = SimpleNamespace(output_dir=args.output_root / 'oracle_comparison',
        diagnostic_panel=detail_dir / 'diagnostic_panel_forecaster_horizon_method.csv',
        tie_tolerance=1e-10, bootstrap_reps=2000, seed=20260902,
        reference_tolerance=5e-6, strict_reference_check=False, plots=True)
    oracle_decisions = oracle.build_decisions(diagnostic,1e-10)
    oracle.save_outputs(oracle_args,oracle.validate_panel(diagnostic),oracle_decisions)
    old_policy = pd.read_csv(args.baseline / 'oracle_comparison/oracle_policy_summary.csv')
    old_policy['Policy'] = old_policy['Policy'].replace(LEGACY_POLICIES)
    old_policy = old_policy.rename(columns={'Oracle Airport WAPE Gain':'OMS Airport WAPE Gain','Oracle Regret':'OMS Regret'})
    new_policy = oracle.policy_summary(oracle_decisions)
    old_policy.merge(new_policy,on='Policy',suffixes=(' Before',' After')).to_csv(args.output_root / 'policy_before_after.csv',index=False)
    old_decisions = pd.read_csv(args.baseline / 'oracle_comparison/oracle_condition_decisions.csv')
    old_decisions['Policy'] = old_decisions['Policy'].replace(LEGACY_POLICIES)
    changed = old_decisions[['Policy','Base Forecaster','Horizon','Selected Method']].merge(
        oracle_decisions[['Policy','Base Forecaster','Horizon','Selected Method']],
        on=['Policy','Base Forecaster','Horizon'],suffixes=(' Before',' After'),validate='one_to_one')
    changed['Action Changed'] = changed['Selected Method Before'] != changed['Selected Method After']
    changed.to_csv(args.output_root / 'policy_action_before_after.csv',index=False)
    (args.output_root / 'correction_manifest.json').write_text(json.dumps({
        'correction':'NSeries covariance/precision inversion', 'date':'2026-10-02',
        'baseline':str(args.baseline),'output':str(args.output_root),
        'covariance':'diag(S @ ones(71))', 'precision_before':'diag(S @ ones(71))',
        'precision_after':'diag(1 / (S @ ones(71)))',
        'maximum_projection_difference':projection_gap,
        'training_performed':False,'statistical_refitting_performed':False,
        'other_method_diagnostics_unchanged':True,'other_method_origin_metrics_unchanged':True,
        'historical_reference_guard':'disabled deliberately: corrected candidate set can change policy gains; historical reference comparison retained',
        'diagnostic_rows':len(diagnostic),'conditions':336,'methods':11,
        'diagnostic_baseline_sha256':hashlib.sha256(baseline_diagnostic.read_bytes()).hexdigest(),
        'action_changes':changed.groupby('Policy')['Action Changed'].sum().astype(int).to_dict(),
        'bootstrap':{'calibration':1000,'moving_block':1000,'interaction':200,'OMS_horizon':2000},
        'remaining_steps':'selector unification, WAPE zero denominator, AveRel zero ratio, legacy artifact mapping, PDF compilation and manuscript version matching are not changed in this stage'
    },indent=2)+'\n')
    print(new_policy[['Policy','Policy Airport WAPE Gain','OMS Regret','Applied Conditions']].to_string(index=False),flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=DEFAULT_BASELINE)
    parser.add_argument('--output-root',type=Path,default=DEFAULT_OUTPUT)
    recompute(parser.parse_args())


if __name__ == '__main__':
    main()
