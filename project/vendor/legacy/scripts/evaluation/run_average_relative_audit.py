#!/usr/bin/env python3
"""Recalculate Appendix-B AveRel from saved Base forecasts, without model fitting."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/evaluation')]
import run_selector_contract_audit as audit
from src.evaluation.average_relative import geometric_mean,relative_ratios
SOURCE=audit.CORRECTED
PREVIOUS=ROOT/'outputs/tables/phase_b_wape_zero_denominator_2026-10-02/nseries_corrected'
OUT=ROOT/'outputs/tables/phase_b_average_relative_2026-10-02'
METRICS=('MAE','RMSE','MAPE')

def changed_count(left,right):
    a,b=np.asarray(left,float),np.asarray(right,float)
    return int((~np.isclose(a,b,rtol=1e-9,atol=1e-12,equal_nan=True)).sum())

def legacy_metric_vector(actual,forecast):
    error=forecast-actual; valid=np.abs(actual)>1e-12
    mape=np.full(actual.shape[1],np.nan)
    for col in range(actual.shape[1]):
        if valid[:,col].any():mape[col]=np.abs(error[valid[:,col],col]/actual[valid[:,col],col]).mean()
    return {'MAE':np.abs(error).mean(axis=0),'RMSE':np.sqrt(np.square(error).mean(axis=0)),'MAPE':mape}

def legacy_ratios(candidate,base):
    return np.divide(candidate,base,out=np.full_like(candidate,np.nan),where=np.isfinite(base)&(base>1e-12))

def legacy_geomean(values):
    array=np.asarray(list(values),float);valid=np.isfinite(array)&(array>0)
    return (float(np.exp(np.log(array[valid]).mean())) if valid.any() else np.nan,int(valid.sum()),int((~valid).sum()))

def metric_differences(left,right,columns):
    return {c:{'changed_at_1e-12':int((~np.isclose(left[c],right[c],rtol=1e-12,atol=1e-12,equal_nan=True)).sum()),
        'maximum_absolute_difference':float(np.abs(left[c]-right[c]).max())} for c in columns}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    detail=audit.load('average_relative_detail','run_phase_b_detailed_analysis.py');sup=detail.SUP
    oracle=audit.load('average_relative_oracle','run_phase_b_oracle_comparison.py')
    args=detail.supplement_args(SimpleNamespace(output_dir=OUT,benchmark_repeats=1,target_condition_number=1e10))
    hierarchy=sup.load_original_hierarchy(args);fixed=detail.fixed_projections(hierarchy)
    cached={}
    for key in sup.STATISTICAL_MODELS:
        result=sup.load_statistical_cache(args,hierarchy,key)
        if result is None:raise ValueError(f'Saved cache required; refusing fit: {key}')
        cached[key]=result[0]
    diag_path=SOURCE/'detailed_analysis/diagnostic_panel_forecaster_horizon_method.csv'
    raw=diag_path.read_bytes();diagnostic=pd.read_csv(diag_path)
    original=diagnostic.copy();series_all=[];average_all=[];origin_all=[];counts=[]
    for key in detail.MODEL_KEYS:
        model=sup.DISPLAY_MODELS[key];print('averel_start model='+key,flush=True)
        panel=cached[key] if key in cached else sup.build_panel(args,hierarchy,key)[0]
        cal,test,_=sup.MATRIX.CORE.temporal_masks(panel.sample_index)
        optimal,_=sup.grouped_optimal_projections(args,panel,cal)
        index,actual,forecasts,_=sup.method_forecasts(args,panel,test,optimal,fixed)
        series,average,_,_=sup.evaluate_relative(key,panel,actual,forecasts)
        origins=sup.origin_relative_metrics(key,panel,index,actual,forecasts)
        with patch.multiple(sup,metric_vector=legacy_metric_vector,relative_ratios=legacy_ratios,geometric_mean=legacy_geomean):
            old_series,old_average,_,_=sup.evaluate_relative(key,panel,actual,forecasts)
            old_origins=sup.origin_relative_metrics(key,panel,index,actual,forecasts)
        causal={'node_metrics':metric_differences(old_series,series,['Rel'+m for m in METRICS]),
            'level_metrics':metric_differences(old_average,average,['AveRel'+m for m in METRICS]),
            'origin_metrics':metric_differences(old_origins,origins,['AveRel'+m for m in METRICS])}
        assert all(v['changed_at_1e-12']==0 for section in causal.values() for v in section.values())
        series_all.append(series);average_all.append(average);origin_all.append(origins)
        baseline=sup.metric_vector(actual,forecasts['Base'])
        record={'model':model,'same_forecast_before_after':causal,'origin_zero_groups':{m:int((origins['AveRel'+m]==0).sum()) for m in METRICS},'actual_zero_count':int((actual==0).sum()),'aggregate_zero_rec_ratios':{m:int((series['Rel'+m]==0).sum()) for m in METRICS},'aggregate_undefined_ratios':{m:int(series['Rel'+m].isna().sum()) for m in METRICS},'minimum_base':{m:float(baseline[m].min()) for m in METRICS},'origin_undefined_groups':{m:int(origins['AveRel'+m].isna().sum()) for m in METRICS},'horizon_zero_ratios':{m:0 for m in METRICS},'horizon_undefined_ratios':{m:0 for m in METRICS},'horizon_small_positive_base':{m:0 for m in METRICS}}
        for h in range(1,29):
            selected=index.lead.eq(h).to_numpy();a=actual[selected];b=forecasts['Base'][selected]
            bm=sup.metric_vector(a,b)
            for m in METRICS:record['horizon_small_positive_base'][m]+=int(((bm[m]>0)&(bm[m]<=1e-12)).sum())
            for method in sup.METHODS:
                if method=='Base':continue
                candidate=sup.metric_vector(a,forecasts[method][selected])
                mask=diagnostic['Base Forecaster'].eq(model)&diagnostic.Horizon.eq(h)&diagnostic.Reconciliation.eq(method)
                assert mask.sum()==1
                for m in METRICS:
                    ratios=relative_ratios(candidate[m],bm[m]);legacy=legacy_geomean(legacy_ratios(legacy_metric_vector(a,forecasts[method][selected])[m],legacy_metric_vector(a,b)[m]))[0]
                    assert np.isclose(legacy,geometric_mean(ratios)[0],rtol=1e-12,atol=1e-12,equal_nan=True)
                    record['horizon_zero_ratios'][m]+=int((ratios==0).sum());record['horizon_undefined_ratios'][m]+=int((~np.isfinite(ratios)).sum())
                    diagnostic.loc[mask,'Future AveRel'+m]=geometric_mean(ratios)[0]
        counts.append(record);print(json.dumps(record),flush=True)
    series=pd.concat(series_all,ignore_index=True);average=pd.concat(average_all,ignore_index=True);origins=pd.concat(origin_all,ignore_index=True)
    differences=[]
    for filename,current,keys in [('relative_accuracy_by_series.csv',series,['Base Forecaster','Reconciliation','Node']),('average_relative_accuracy.csv',average,['Base Forecaster','Reconciliation','Level']),('average_relative_accuracy_by_origin.csv',origins,['Base Forecaster','Reconciliation','Origin Date','Level'])]:
        old=pd.concat([pd.read_csv(SOURCE/b/filename) for b in ('benchmark_fast','benchmark_sarima')],ignore_index=True)
        joined=old.merge(current,on=keys,suffixes=(' Before',' After'),validate='one_to_one');assert len(joined)==len(current)
        valuecols=['Rel'+m for m in METRICS] if filename.startswith('relative_') else ['AveRel'+m for m in METRICS]
        differences.append({'file':filename,'rows':len(current),'changed_at_rtol_1e9_atol_1e12':{c:changed_count(joined[c+' Before'],joined[c+' After']) for c in valuecols},'maximum_absolute_difference':{c:float(abs(joined[c+' Before']-joined[c+' After']).max()) for c in valuecols}})
        current.to_csv(OUT/filename,index=False)
    avg=average.loc[average.Level.eq('Overall')];avg.to_csv(OUT/'average_relative_accuracy_overall.csv',index=False)
    for m in METRICS:
        average.loc[average.Level.eq('Airport')].pivot(index='Base Forecaster',columns='Reconciliation',values='AveRel'+m).to_csv(OUT/('matrix_averel'+m.lower()+'.csv'))
    unchanged=[c for c in diagnostic if c not in ['Future AveRel'+m for m in METRICS]]
    pd.testing.assert_frame_equal(original[unchanged],diagnostic[unchanged])
    horizon_changes={m:changed_count(original['Future AveRel'+m],diagnostic['Future AveRel'+m]) for m in METRICS}
    diagnostic.to_csv(OUT/'diagnostic_panel_forecaster_horizon_method.csv',index=False)
    d,summary,dist=detail.select_policies(diagnostic);o=oracle.build_decisions(diagnostic,1e-10)
    for filename,frame in [('selective_policy_decisions.csv',d),('selective_policy_summary.csv',summary),('oracle_condition_decisions.csv',o),('oracle_policy_summary.csv',oracle.policy_summary(o))]:
        frame.to_csv(OUT/filename,index=False)
        old=pd.read_csv(PREVIOUS/filename);new=pd.read_csv(OUT/filename)
        sortcols=['Policy','Base Forecaster','Horizon'] if 'Horizon' in frame else ['Policy']
        shared=[c for c in old if 'AveRel' not in c]
        pd.testing.assert_frame_equal(old[shared].sort_values(sortcols).reset_index(drop=True),new[shared].sort_values(sortcols).reset_index(drop=True),check_dtype=False,rtol=1e-13,atol=1e-15)
        avecols=[c for c in old if 'AveRel' in c]
        if avecols:assert max(float(abs(old.sort_values(sortcols)[c].to_numpy()-new.sort_values(sortcols)[c].to_numpy()).max()) for c in avecols)<1e-7
    assert not audit.compare(d,o)['Action Changed'].any()
    assert raw==diag_path.read_bytes()
    pd.DataFrame(differences).to_json(OUT/'comparison_summary.json',orient='records',indent=2)
    manifest={'source_paper':'https://doi.org/10.1016/j.jairtraman.2026.103091','source_equations':'Appendix B (6)-(14)','zero_ratios_included':True,'whole_level_membership':True,'undefined_propagation':'NaN without dropping members; engineering convention, not specified by paper','denominator_floor':None,'mape_zero_actual_mask':False,'forecast_fitting':False,'reconciliation_projections_recreated_from_saved_calibration_errors':True,'draft_edited':False,'diagnostic_source_sha256':hashlib.sha256(raw).hexdigest(),'comparison_rtol':1e-9,'comparison_atol':1e-12,'comparisons':differences,'horizon_changes':horizon_changes,'policies_changed':0,'same_input_definition_effect':0,'saved_output_reconstruction_differences':'Recorded separately; recalculated low-rank projections produce sub-1e-7 relative-metric drift','models':counts}
    (OUT/'average_relative_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'comparisons':differences,'horizon_changes':horizon_changes,'policies_changed':0}),flush=True)
if __name__=='__main__':main()
