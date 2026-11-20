#!/usr/bin/env python3
"""Audit completed work against manuscript tables and saved training metadata."""
from pathlib import Path
import importlib.util
import json
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'docs/paper_ATM'
D=ROOT/'outputs/airport_conditions_2026-11-05'


def main():
    spec=importlib.util.spec_from_file_location('atmverify',ROOT/'scripts/verify_atm_manuscript.py')
    verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
    specb=importlib.util.spec_from_file_location('atm_source',ROOT/'scripts/build_atm_manuscript.py')
    builder=importlib.util.module_from_spec(specb);specb.loader.exec_module(builder)
    mapping=builder.NAMES
    checks=[]
    def compare(filename,frame,columns,digits=3):
        actual=verifier.rows(filename+'.tex')
        assert len(actual)==len(frame),(filename,len(actual),len(frame))
        cells=0
        for saved,expected in zip(actual,frame[columns].itertuples(index=False,name=None)):
            assert len(saved)==len(expected)
            for a,b in zip(saved,expected):
                if isinstance(b,(float,np.floating,int,np.integer)):
                    assert abs(float(a)-b)<=.5*10**(-digits)+1e-9,(filename,a,b)
                    cells+=1
                else:assert a.replace('\\_','_')==mapping.get(b,b),(filename,a,b)
        checks.append({'table':filename,'rows':len(actual),'numeric_cells':cells})
    def read(n):return pd.read_csv(D/(n+'.csv'))
    summary=read('airport_effect_summary')
    a=summary[summary.study.eq('corrected_4')&summary.method.eq('MinT-S')]
    compare('03_airport_effects',a,['model','improved_airports','worsened_airports','unchanged_airports','median_delta_pp','q25_delta_pp','q75_delta_pp'])
    g=read('feature_groups');g=g[g.study.eq('corrected_4')&g.method.eq('MinT-S')&g.model.ne('seasonal_naive_364')]
    for f,n in [('size','04'),('annual_seasonality','05'),('irregularity','06')]:
        compare(n+'_'+f,g[g.feature.eq(f)],['model','group','airports','delta_wape_pp','worsened_airports'])
    o=read('operational_conditions');o=o[o.study.eq('corrected_4')&o.lead.eq('all')]
    compare('07_conditions',o[o.method.eq('MinT-S')&o.model.ne('seasonal_naive_364')],['model','condition','wape_pct','delta_wape_pp','under_pct','over_pct'])
    compare('08_tail',o[o.condition.eq('historic_high')&o.method.isin(['Base','MinT-S'])],['model','method','ae_p95','severe_error_pct'])
    w=read('weekly_totals');compare('09_weekly',w[w.study.eq('corrected_4')&w.method.eq('MinT-S')],['model','lead','wape_pct','delta_wape_pp'])
    c=read('bootstrap_intervals');assert set(c.method)=={'MinT-S'} and len(c)==36
    compare('10_intervals',c[c.condition.eq('all')&c.model.ne('seasonal_naive_364')],['model','block_origins','delta_wape_pp','ci_low_pp','ci_high_pp'])
    o=read('operational_conditions')
    compare('11_daily_leads',o[o.study.eq('corrected_4')&o.method.eq('MinT-S')&o.condition.eq('all')&o.lead.ne('all')],['model','lead','base_wape_pct','wape_pct','delta_wape_pp'])
    l=read('level_metrics');a=l[l.study.eq('corrected_4')&l.level.eq('airport')&l.method.isin(['Base','MinT-S'])]
    assert np.max(np.abs(a.bias_pct-(a.over_pct-a.under_pct)))<1e-8
    compare('12_bias_negative',a,['model','method','bias_pct','negative_pct'],digits=4)
    covariance=read('reexperiment_covariance')
    assert (covariance.samples==48).all() and (covariance.jitter==0).all() and (covariance.floored_nodes==0).all()
    compare('a_covariance',covariance,['model','samples','shrinkage_intensity','condition_number','floored_nodes','jitter'],digits=4)
    primary=l[l.study.eq('corrected_4')]
    core=primary[primary.level.eq('airport')].pivot(index='model',columns='method',values='wape_pct').reset_index()
    compare('01_airport_accuracy',core,['model','Base','Bottom-Up','OLS','WLS','MinT-S'])
    lv=primary[primary.method.isin(['Base','Bottom-Up','MinT-S'])].pivot(index=['model','level'],columns='method',values='wape_pct').reset_index()
    compare('02_level_accuracy',lv,['model','level','Base','Bottom-Up','MinT-S'])
    historical=pd.read_csv(ROOT/'outputs/resnet_extension_cuda_2026-11-02/level_metrics.csv')
    for level in ['state','region','europe']:
        frame=historical[historical.level.eq(level)&historical.method.isin(['Base','Bottom-Up','OLS','WLS','MinT-S'])].pivot(index='model',columns='method',values='test_wape_pct').reset_index()
        compare('a_historical_'+level,frame,['model','Base','Bottom-Up','OLS','WLS','MinT-S'])
    metadata=[]
    for model in ['dlinear','olinear','resnet18']:
        for path in sorted((ROOT/'outputs/prospective_2026-11-04/models'/model/'candidate_0/2021-12-31').glob('*/seed_*.json')):
            record=json.loads(path.read_text())
            assert record['inner_train_end']=='2021-10-02'
            assert record['inner_validation_end']==record['final_train_end']=='2021-12-31'
            metadata.append({'model':model,'level':path.parent.name,'seed':int(path.stem.split('_')[-1]),
                'selected_epoch':record['selected_epoch'],'source':str(path.relative_to(ROOT)),
                'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    assert len(metadata)==36
    meta=pd.DataFrame(metadata)
    expected={'dlinear':(12,99),'olinear':(2,24),'resnet18':(4,24)}
    for model,(lo,hi) in expected.items():
        aa=meta[meta.model.eq(model)];assert len(aa)==12 and (aa.selected_epoch.min(),aa.selected_epoch.max())==(lo,hi)
    meta.to_csv(P/'training_metadata_audit.csv',index=False)
    original=json.loads((D/'analysis_manifest.json').read_text())
    for item in original['sources']:
        assert hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()==item['sha256']
    # Independent WAPE recalculation from original saved forecasts, not copied CSV.
    hz=np.load(ROOT/'outputs/prospective_2026-11-04/hierarchy.npz')
    recomputed=0
    for model in ['seasonal_naive_364','dlinear','olinear','resnet18']:
        zz=np.load(ROOT/'outputs/prospective_2026-11-04/test'/model/'forecasts.npz')
        y=zz['actual']
        for method in ['Base','Bottom-Up','OLS','WLS','MinT-S']:
            pred=zz['base__'+('Unreconciled' if method=='Base' else method)]
            for level in ['airport','state','region','europe']:
                ix=np.flatnonzero(hz['levels']==level)
                v=100*np.abs(y[:,:,ix]-pred[:,:,ix]).sum()/y[:,:,ix].sum()
                old=l[l.study.eq('corrected_4')&l.model.eq(model)&l.method.eq(method)&l.level.eq(level)]
                assert len(old)==1 and abs(old.iloc[0].wape_pct-v)<1e-8
                recomputed+=1
    result={'status':'passed','date':'2026-11-06','completed_conditions':'four corrected models, base only, five fixed conditions',
        'result_tables_additionally_checked':checks,'additional_numeric_cells':sum(x['numeric_cells'] for x in checks),
        'original_forecast_level_wapes_recomputed':recomputed,'final_training_records_checked':len(metadata),
        'original_prediction_hashes_unchanged':len(original['sources']),
        'confidence_interval_scope':'MinT-S minus Base only; all/high/other; blocks 4/8/13; 4000 repetitions already completed',
        'not_run':['new training','new reconciliation fitting','hierarchy ablation','delay/capacity evaluation','nonnegative reconciliation','subgroup significance tests']}
    (P/'chapter3_onward_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='result_tables_additionally_checked'},ensure_ascii=False))


if __name__=='__main__':main()
