#!/usr/bin/env python3
"""Read-only audit of saved corrected forecasts and date/fit metadata."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/airport_conditions_2026-11-05'
NEW=ROOT/'outputs/prospective_2026-11-04'
OLD=ROOT/'outputs/resnet_extension_cuda_2026-11-02'


def main():
    h=np.load(NEW/'hierarchy.npz')
    s=h['summing_matrix'];bottom=h['bottom_indices']
    dates=pd.DatetimeIndex(h['dates'])
    models=json.loads((NEW/'completion.json').read_text())['models']
    rows=[];chronology=[];levels=[];contrasts=[];diagnostics=[]
    for model in models:
        folder=NEW/'base'/model/'candidate_0'
        for split in ['oof','selection','calibration','test']:
            meta=json.loads((folder/(split+'.json')).read_text())
            for item in meta['origins']:
                fit=pd.Timestamp(item['fit_end']);cut=pd.Timestamp(item['cutoff_date'])
                first=pd.Timestamp(item['first_target']);last=pd.Timestamp(item['last_target'])
                assert fit<=cut<first<=last
                assert (last-first).days==27
                if split in ['calibration','test']:assert fit==pd.Timestamp('2021-12-31')
                if split=='calibration':assert first.year==2022 and last.year==2022
                if split=='test':assert first>=pd.Timestamp('2023-01-01') and last<=pd.Timestamp('2026-03-31')
            chronology.append({'model':model,'split':split,'origins':len(meta['origins']),
                'fit_before_cutoff':True,'full_28_day_targets':True,
                'max_fit_end':max(i['fit_end'] for i in meta['origins'])})
        with np.load(NEW/'test'/model/'forecasts.npz') as z:
            y=z['actual'];raw=z['base__Unreconciled'];ids=z['ids']
            preds={k:z['base__'+k] for k in ['Bottom-Up','OLS','WLS','MinT-S']}
        with np.load(folder/'test.npz') as z:
            assert np.array_equal(raw,z['prediction']) and np.array_equal(ids,z['ids'])
        projection=np.load(NEW/'reconciliation'/model/'projections.npz')
        for method,p in preds.items():
            replay=float(np.max(np.abs(raw@projection['base__'+method].T-p)))
            coherence=float(np.max(np.abs(p-p[:,:,bottom]@s.T)))
            identity=float(np.max(np.abs(projection['base__'+method]@s-s)))
            assert replay<1e-8 and coherence<1e-6 and identity<1e-6
            rows.append({'model':model,'method':method,'saved_projection_replay_max_abs':replay,
                         'coherence_max_abs':coherence,'projection_preservation_max_abs':identity})
        meta=json.loads((NEW/'reconciliation'/model/'complete.json').read_text())
        assert meta['fit_targets']==['2022-01-01','2022-12-31']
        assert meta['covariance_lead']==1 and meta['common_projection_for_leads']==[1,28]
        assert meta['no_method_selection']
        audit=meta['diagnostics']['base']
        diagnostics.append({'model':model,**{k:audit[k] for k in ['samples','shrinkage_intensity','condition_number','jitter','floored_nodes']}})
        old=np.load(OLD/'reconciliation'/model/'forecasts.npz')
        olddates=np.load(OLD/'forecasts'/model/'airport_test.npz')['target_dates']
        for method in ['Base','MinT-S']:
            q=raw if method=='Base' else preds[method]
            for lev in ['airport','state','region','europe']:
                ni=np.flatnonzero(h['levels']==lev)
                neww=100*np.abs(y[:,:,ni]-q[:,:,ni]).sum()/y[:,:,ni].sum()
                oldw=100*np.abs(old['actual'][:,ni]-old[method][:,ni]).sum()/old['actual'][:,ni].sum()
                contrasts.append({'model':model,'method':method,'level':lev,
                    'old_wape_pct':oldw,'corrected_wape_pct':neww,
                    'old_first_target':str(pd.Timestamp(olddates[0,0]).date()),
                    'new_first_target':str(dates[ids[0]].date()),
                    'old_last_target':str(pd.Timestamp(olddates[-1,-1]).date()),
                    'new_last_target':str(dates[ids[-1]+27].date()),
                    'paired_causal_comparison':False})
    for name,items in [('reexperiment_projection_audit',rows),('reexperiment_chronology',chronology),
                       ('reexperiment_before_after',contrasts),('reexperiment_covariance',diagnostics)]:
        pd.DataFrame(items).to_csv(OUT/(name+'.csv'),index=False)
    summary={'status':'passed','models':models,'all_18_models_corrected':False,
        'metadata_origins_checked':sum(x['origins'] for x in chronology),
        'base_projection_checks':len(rows),'projection_replay_max_abs':max(x['saved_projection_replay_max_abs'] for x in rows),
        'coherence_max_abs':max(x['coherence_max_abs'] for x in rows),
        'fit_metadata_before_issue':True,'calibration_h1_samples':48,
        'scope':'saved base forecasts, all recorded OOF/selection/calibration/Test chronology and fixed base projections; not a full training-code audit',
        'no_training_or_projection_estimation':True}
    (OUT/'reexperiment_audit.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))


if __name__=='__main__':main()
