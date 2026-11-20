#!/usr/bin/env python3
"""Verify Phase-B zero-denominator contract using saved observations and diagnostics."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/evaluation')]
import run_selector_contract_audit as audit
from src.evaluation.wape import wape_ratio
OUT=ROOT/'outputs/tables/phase_b_wape_zero_denominator_2026-10-02'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    detail=audit.load('wape_audit_detail','run_phase_b_detailed_analysis.py')
    oracle=audit.load('wape_audit_oracle','run_phase_b_oracle_comparison.py')
    # Read cache directly, never build panels or fit statistical models.
    cache=ROOT/'outputs/forecasting/phase_b_statistical'
    sources=[];actual=None;index=None
    for key in ('seasonal_naive_7','seasonal_naive_364','ets_ana_weekly','sarima_auto_weekly'):
        path=cache/key/'panel.npz'; values=np.load(path)['actual']
        current=pd.read_csv(cache/key/'sample_index.csv',parse_dates=['origin_date','target_date'])
        if actual is None:actual=values;index=current
        else:np.testing.assert_array_equal(actual,values);pd.testing.assert_frame_equal(index,current)
        sources.append({'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    assert actual.shape[1]==103
    masks=detail.SUP.MATRIX.CORE.temporal_masks(index)
    levels={'Europe':slice(0,1),'Region':slice(1,5),'State':slice(5,32),'Airport':slice(32,103)}
    records=[]
    for label,mask in zip(('calibration','test'),masks[:2]):
        frame=index.loc[mask];values=actual[mask]
        for h in range(1,29):
            selected=frame.lead.eq(h).to_numpy()
            for level,columns in levels.items():
                den=float(np.abs(values[selected,columns]).sum())
                records.append({'Period':label,'Grouping':'horizon','Group':h,'Level':level,'Actual Total':den})
            if label=='calibration':
                window=frame.target_date.dt.year.astype(str)+'H'+np.where(frame.target_date.dt.month<=6,'1','2')
                for half in sorted(window.unique()):
                    subset=selected & window.eq(half).to_numpy()
                    records.append({'Period':label,'Grouping':'horizon-half-year','Group':f'{h}-{half}','Level':'Airport','Actual Total':float(np.abs(values[subset,32:]).sum())})
        for origin in frame.origin_date.unique():
            subset=frame.origin_date.eq(origin).to_numpy()
            records.append({'Period':label,'Grouping':'origin','Group':str(origin),'Level':'Airport','Actual Total':float(np.abs(values[subset,32:]).sum())})
    denominators=pd.DataFrame(records);assert (denominators['Actual Total']>0).all()
    denominators.to_csv(OUT/'actual_denominator_audit.csv',index=False)
    results=[]
    for label,source in [('historical',audit.BASELINE),('nseries_corrected',audit.CORRECTED)]:
        dest=OUT/label;dest.mkdir(exist_ok=True)
        path=source/'detailed_analysis/diagnostic_panel_forecaster_horizon_method.csv'
        raw=path.read_bytes();panel=pd.read_csv(path).rename(columns=audit.LEGACY_COLUMNS)
        oracle.validate_panel(panel)
        d,summary,distribution=detail.select_policies(panel)
        o=oracle.build_decisions(panel,1e-10)
        agreement=audit.compare(d,o);assert not agreement['Action Changed'].any()
        previous=ROOT/'outputs/tables/phase_b_selector_contract_2026-10-02'/label
        for name,frame in [('selective_policy_decisions.csv',d),('selective_policy_summary.csv',summary),('oracle_condition_decisions.csv',o),('oracle_policy_summary.csv',oracle.policy_summary(o))]:
            old=pd.read_csv(previous/name)
            frame.to_csv(dest/name,index=False)
            # Compare like-for-like CSV serialization (empty action strings read as NaN).
            serialized=pd.read_csv(dest/name)
            sortcols=['Policy','Base Forecaster','Horizon'] if 'Horizon' in frame else ['Policy']
            pd.testing.assert_frame_equal(old.sort_values(sortcols).reset_index(drop=True),serialized.sort_values(sortcols).reset_index(drop=True),check_dtype=False,rtol=1e-13,atol=1e-15)
        origin_path=source/'detailed_analysis/origin_level_airport_performance.csv'
        origin=pd.read_csv(origin_path)
        recalculated=[wape_ratio(n,d) for n,d in zip(origin['Reconciled Absolute Error'],origin['Absolute Actual'])]
        np.testing.assert_allclose(origin['Airport WAPE'],recalculated,rtol=1e-13,atol=1e-15)
        assert (origin['Absolute Actual']>0).all()
        assert raw==path.read_bytes()
        results.append({'dataset':label,'diagnostic_rows':len(panel),'condition_count':len(panel[['Base Forecaster','Horizon']].drop_duplicates()),'zero_test_condition_totals':int((panel['Test Airport Absolute Actual']==0).sum()),'minimum_test_condition_total':float(panel['Test Airport Absolute Actual'].min()),'origin_method_rows':len(origin),'minimum_origin_total':float(origin['Absolute Actual'].min()),'pipeline_mismatches':0,'policy_values_changed':0,'diagnostic_sha256':hashlib.sha256(raw).hexdigest()})
    report={'contract':'zero total => NaN (including zero error); strictly positive totals retained; no observations dropped; undefined selection condition rejected; any zero bootstrap draw => all bootstrap summaries NaN','raw_cache_sources':sources,'actual_shape':list(actual.shape),'individual_zero_airport_observations':int((actual[:,32:]==0).sum()),'raw_denominator_groups':len(denominators),'zero_raw_denominator_groups':0,'minimum_raw_airport_total':float(denominators.loc[denominators.Level.eq('Airport'),'Actual Total'].min()),'datasets':results,'forecast_refitting':False}
    (OUT/'wape_contract_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
