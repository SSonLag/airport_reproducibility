#!/usr/bin/env python3
"""Audit shared selectors on historical and NSeries-corrected saved panels.

No forecasts, covariance matrices, or diagnostic values are regenerated.
Both analysis pipelines are executed on identical saved diagnostic inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from types import FunctionType

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / 'outputs/tables/phase_b'
CORRECTED = ROOT / 'outputs/tables/phase_b_nseries_precision_2026-10-02'
DEFAULT_OUTPUT = ROOT / 'outputs/tables/phase_b_selector_contract_2026-10-02'
LEGACY_COLUMNS = {'Calibration NAM':'Calibration MSESS',
    'Positive NAM Windows':'Positive MSESS Windows','Window Mean NAM':'Window Mean MSESS',
    'Window Minimum NAM':'Window Minimum MSESS'}
LEGACY_POLICIES = {'Best Gain':'CLES','Calibration-best':'CLES',
    'S3 Alignment-only':'SAS','Oracle-best':'OMS'}
POLICIES = ['CLES','SAS','OMS']
KEYS = ['Policy','Base Forecaster','Horizon']


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts/evaluation' / filename)
    assert spec is not None and spec.loader is not None
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def canonical(frame):
    frame=frame.copy();frame['Policy']=frame['Policy'].replace(LEGACY_POLICIES)
    return frame.loc[frame.Policy.isin(POLICIES), KEYS+['Selected Method']]


def compare(left, right):
    joined=canonical(left).merge(canonical(right),on=KEYS,suffixes=(' Before',' After'),validate='one_to_one')
    assert len(joined)==1008
    joined['Action Changed']=joined['Selected Method Before']!=joined['Selected Method After']
    return joined


def pre_unification_on_same_input(detail, panel):
    """Replay former primary selection rules on the identical serialized input."""
    def old_tied_actions(condition, gain_column, tolerance):
        winner=condition.sort_values(gain_column,ascending=False).iloc[0]
        method=winner['Reconciliation'] if winner[gain_column]>tolerance else 'Base'
        return method,(method,),0.0

    def old_choose_sas(condition,tolerance):
        eligible=condition.loc[(condition['Calibration MSESS']>0)
            & (condition['Calibration Airport WAPE Gain']>0)
            & (condition['Positive MSESS Windows']>=3)
            & (condition['Positive WAPE Windows']>=3)]
        if eligible.empty:
            return 'Base',float('nan')
        winner=eligible.sort_values('Alignment Percentile',ascending=False).iloc[0]
        return winner['Reconciliation'],winner['Alignment Percentile']

    globals_copy=detail.select_policies.__globals__.copy()
    globals_copy.update(tied_actions=old_tied_actions,choose_sas=old_choose_sas)
    replay=FunctionType(detail.select_policies.__code__,globals_copy,
        argdefs=detail.select_policies.__defaults__)
    return replay(panel)[0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    if args.output_root.resolve() in (BASELINE.resolve(),CORRECTED.resolve()):
        raise ValueError('Do not overwrite previous-stage results')
    detail=load('selector_audit_detail','run_phase_b_detailed_analysis.py')
    oracle=load('selector_audit_oracle','run_phase_b_oracle_comparison.py')
    assert detail.choose_sas is oracle.choose_sas
    assert detail.tied_actions is oracle.tied_actions
    assert detail.add_alignment_percentile is oracle.add_alignment_percentile
    args.output_root.mkdir(parents=True,exist_ok=True)
    results=[]
    for label,source in [('historical',BASELINE),('nseries_corrected',CORRECTED)]:
        destination=args.output_root/label;destination.mkdir(exist_ok=True)
        diagnostic_path=source/'detailed_analysis/diagnostic_panel_forecaster_horizon_method.csv'
        raw=diagnostic_path.read_bytes();panel=pd.read_csv(diagnostic_path).rename(columns=LEGACY_COLUMNS)
        panel_audit=oracle.validate_panel(panel)
        detailed,summary,distribution=detail.select_policies(panel)
        replay=pre_unification_on_same_input(detail,panel)
        same_input_changes=compare(replay,detailed)
        same_input_changes.to_csv(destination/'same_input_before_after.csv',index=False)
        for policy in ('C1 Two-stage','I5 Joint score'):
            old=replay.loc[replay.Policy.eq(policy),['Base Forecaster','Horizon','Selected Method']]
            new=detailed.loc[detailed.Policy.eq(policy),['Base Forecaster','Horizon','Selected Method']]
            pd.testing.assert_frame_equal(old,new)
        canonical_decisions=oracle.build_decisions(panel,1e-10)
        agreement=compare(detailed,canonical_decisions)
        assert not agreement['Action Changed'].any()
        agreement.to_csv(destination/'pipeline_agreement.csv',index=False)
        before_detail=pd.read_csv(source/'detailed_analysis/selective_policy_decisions.csv')
        before_oracle=pd.read_csv(source/'oracle_comparison/oracle_condition_decisions.csv')
        change_detail=compare(before_detail,detailed);change_oracle=compare(before_oracle,canonical_decisions)
        change_detail.to_csv(destination/'detailed_before_after.csv',index=False)
        change_oracle.to_csv(destination/'canonical_before_after.csv',index=False)
        boundary=change_detail.loc[change_detail['Action Changed']].rename(columns={'Selected Method Before':'Reconciliation'})
        boundary=boundary.merge(panel,on=['Base Forecaster','Horizon','Reconciliation'])
        boundary['Old Selection Gain']=boundary.apply(lambda row:
            row['Future Airport WAPE Gain'] if row.Policy=='OMS' else row['Calibration Airport WAPE Gain'],axis=1)
        boundary[['Policy','Base Forecaster','Horizon','Reconciliation','Selected Method After',
                  'Old Selection Gain']].to_csv(destination/'detailed_boundary_change_reasons.csv',index=False)
        shuffled_changes=[]
        for seed in (17,29,43):
            shuffled=panel.sample(frac=1,random_state=seed)
            sd=detail.select_policies(shuffled)[0];so=oracle.build_decisions(shuffled,1e-10)
            assert not compare(detailed,sd)['Action Changed'].any()
            assert not compare(canonical_decisions,so)['Action Changed'].any()
            assert not compare(sd,so)['Action Changed'].any()
            shuffled_changes.append({'seed':seed,'detailed_changed':0,'canonical_changed':0,'pipeline_mismatches':0})
        detailed.to_csv(destination/'selective_policy_decisions.csv',index=False)
        summary.to_csv(destination/'selective_policy_summary.csv',index=False)
        distribution.to_csv(destination/'selective_policy_method_distribution.csv',index=False)
        canonical_decisions.to_csv(destination/'oracle_condition_decisions.csv',index=False)
        canonical_summary=oracle.policy_summary(canonical_decisions)
        canonical_summary.to_csv(destination/'oracle_policy_summary.csv',index=False)
        oracle.regret_decomposition(canonical_decisions).to_csv(destination/'oracle_regret_decomposition.csv',index=False)
        old_summary=pd.read_csv(source/'oracle_comparison/oracle_policy_summary.csv')
        old_summary['Policy']=old_summary['Policy'].replace(LEGACY_POLICIES)
        old_summary=old_summary.rename(columns={'Oracle Airport WAPE Gain':'OMS Airport WAPE Gain','Oracle Regret':'OMS Regret'})
        current_summary=canonical_summary.copy()
        current_summary['Policy']=current_summary['Policy'].astype(str)
        shared=['Policy Airport WAPE','Policy Airport WAPE Gain','OMS Regret','Applied Conditions','Coverage']
        pd.testing.assert_frame_equal(old_summary.set_index('Policy')[shared].sort_index(),
            current_summary.set_index('Policy')[shared].sort_index(),check_exact=False,rtol=1e-13,atol=1e-14)
        assert raw==diagnostic_path.read_bytes()
        if label=='nseries_corrected':
            performance=pd.read_csv(source/'detailed_analysis/performance_matrix_enriched.csv')
            best=pd.read_csv(source/'detailed_analysis/best_reconciliation_by_forecaster.csv')
            wins=pd.read_csv(source/'detailed_analysis/method_win_counts.csv')
            interaction=pd.read_csv(source/'detailed_analysis/forecaster_method_interaction.csv')
            correlations=pd.read_csv(source/'detailed_analysis/mechanism_hypothesis_correlations.csv')
            friedman=pd.read_csv(source/'detailed_analysis/friedman_tests.csv')
            detail.make_figures(destination,performance,panel,summary)
            detail.write_report(SimpleNamespace(output_dir=destination),
                performance,best,wins,interaction,correlations,friedman,summary)
            report=destination/'analysis_report.md'
            report.write_text(report.read_text().replace(
                'python scripts/evaluation/run_phase_b_detailed_analysis.py',
                'python scripts/evaluation/run_selector_contract_audit.py'))
            oracle.save_outputs(SimpleNamespace(output_dir=destination/'oracle_comparison',
                diagnostic_panel=diagnostic_path,tie_tolerance=1e-10,bootstrap_reps=2000,
                seed=20260902,reference_tolerance=5e-6,strict_reference_check=True,plots=True),
                panel_audit,canonical_decisions)
        results.append({'dataset':label,'source':str(source),'diagnostic_sha256':hashlib.sha256(raw).hexdigest(),
            **panel_audit,'pipeline_mismatches':int(agreement['Action Changed'].sum()),
            'detailed_action_changes':change_detail.groupby('Policy')['Action Changed'].sum().astype(int).to_dict(),
            'canonical_action_changes':change_oracle.groupby('Policy')['Action Changed'].sum().astype(int).to_dict(),
            'same_input_pre_unification_changes':same_input_changes.groupby('Policy')['Action Changed'].sum().astype(int).to_dict(),
            'experimental_C1_I5_same_input_choices_unchanged':True,
            'shuffle_tests':shuffled_changes,'canonical_summary_unchanged':True})
        print(json.dumps(results[-1],ensure_ascii=False),flush=True)
    manifest={'date':'2026-10-02','stage':'selector boundary and tie contract unification',
        'shared_module':'src/evaluation/reconciliation_selection.py',
        'shared_function_identity_verified':True,'wape_tolerance':1e-10,'score_tolerance':1e-15,
        'methods_order':list(oracle.METHOD_ORDER),'pipelines':['detailed_analysis','oracle_comparison'],
        'policies':POLICIES,'datasets':results,'training_performed':False,
        'forecasts_rebuilt':False,'diagnostics_recomputed':False,
        'experimental_C1_I5_contract_changed':False,
        'MSESS_NaN_contract':'allowed by panel validation; excluded from SAS, CLES/OMS use finite WAPE',
        'remaining_steps':'WAPE zero denominator, AveRel zero ratio, artifact naming, PDF and latest manuscript matching'}
    (args.output_root/'selector_contract_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
