#!/usr/bin/env python3
"""Paired block inference for incremental economics before/after reconciliation."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/airport-matplotlib')
from pathlib import Path
import sys,json,time,gc
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from types import SimpleNamespace
from statsmodels.stats.multitest import multipletests
from src.module import MODELS
from src.module.common import write_json,source
from src.reexperiment import make_context
from scripts.statistical_validation_core import RefitMinTS,draw_counts,interval
P=ROOT/'outputs/statistical_validation_2026-11-02';U=ROOT/'outputs/all_model_economics_2026-11-02'
CONTRASTS={
 'econ_before':{'E':1,'H':-1},
 'econ_after':{'RE':1,'RH':-1},
 'after_minus_before':{'RE':1,'RH':-1,'E':-1,'H':1},
 'recon_history':{'RH':1,'H':-1},
 'recon_economic':{'RE':1,'E':-1},
 'recon_base':{'RB':1,'B':-1},
 'econ_shared_history_matrix':{'SHARED_E':1,'RH':-1},
 'matrix_change_component':{'RE':1,'SHARED_E':-1}}
CORE=list(CONTRASTS)[:6]


def load_case(freq,model):
    raw={};y=dates=None
    for info,key in [('base','B'),('history','H'),('gdp_esi','E')]:
        f=U/'forecasts'/freq/model/info/'test.npz'
        with np.load(f) as z:
            if y is None:y=z['actual'];dates=z['target_dates']
            else:assert np.array_equal(y,z['actual']) and np.array_equal(dates,z['target_dates'])
            raw[key]=z['prediction']
        with np.load(U/'reconciliation'/freq/model/info/'forecasts.npz') as z:
            assert np.array_equal(z['actual'],y.reshape(-1,103));raw['R'+key]=z['MinT-S'].reshape(y.shape)
    return y,dates,raw


def adjust(frame):
    frame=frame.copy();frame['p_holm']=np.nan;frame['p_fdr_bh']=np.nan
    primary=frame.frequency.eq('daily')&frame.level.eq('airport')&frame.lead_group.eq('pooled')&frame.block_length.eq(4)
    families=[('economic_primary_54',list(CONTRASTS)[:3]),('reconciliation_secondary_54',list(CONTRASTS)[3:6]),('common_matrix_secondary_36',list(CONTRASTS)[6:])]
    frame['test_family']='exploratory'
    for label,contrasts in families:
        ix=primary&frame.contrast.isin(contrasts)
        if not ix.any():continue
        assert ix.sum()==18*len(contrasts)
        frame.loc[ix,'p_holm']=multipletests(frame.loc[ix,'bootstrap_p_two_sided'],method='holm')[1];frame.loc[ix,'test_family']=label
    # Horizon/level analyses are secondary; FDR is applied over all daily diagnostics per contrast.
    for contrast in frame.contrast.unique():
        ix=frame.frequency.eq('daily')&frame.block_length.eq(4)&frame.contrast.eq(contrast)&(~primary)
        if ix.any():frame.loc[ix,'p_fdr_bh']=multipletests(frame.loc[ix,'bootstrap_p_two_sided'],method='fdr_bh')[1]
    return frame


def aggregate_fixed(y,preds,counts,positions,leads,contrast):
    actual=y[:,leads,positions];den=np.abs(actual).sum((1,2))
    num=np.zeros(len(y))
    for key,coef in CONTRASTS[contrast].items():num+=coef*np.abs(actual-preds[key][:,leads,positions]).sum((1,2))
    point=float(100*num.sum()/den.sum());sample=100*(counts@num)/(counts@den)
    return point,sample


def fixed_case(ctx,freq,model):
    y,dates,preds=load_case(freq,model);h=y.shape[1];groups=[(0,7),(7,14),(14,21),(21,28)] if freq=='daily' else [(0,2),(2,4),(4,6)]
    engines=[];replay_gap=0.;shared=np.empty_like(preds['E'])
    import torch
    for start,end in groups:
        eng=RefitMinTS((y-preds['H'])[:,start:end],ctx.hierarchy['summing_matrix'])
        with torch.inference_mode():
            K,_,_=eng.fit(np.ones((1,len(y))))
            errors=eng.replay_errors(K)[0]
            replay_gap=max(replay_gap,float(np.abs(errors-(y-preds['RH'])[:,start:end,32:]).max()))
            # Full 103-node coherent prediction via bottom forecasts, preserving all level diagnostics.
            ee=torch.as_tensor((y-preds['E'])[:,start:end],device='cuda',dtype=torch.float64)
            eb=ee[:,:,32:]-torch.einsum('ohk,bnk->bohn',ee@eng.A.T,K)[0]
            bottom=y[:,start:end,32:]-eb.cpu().numpy()
            shared[:,start:end]=bottom@ctx.hierarchy['summing_matrix'].T
        del eng;torch.cuda.empty_cache()
    assert replay_gap<1e-7,(model,replay_gap)
    preds['SHARED_E']=shared
    dest=P/'shared_history_projection'/freq;dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/(model+'.npz'),prediction=shared,actual=y,target_dates=dates)
    rows=[];levels={'overall':slice(None),**ctx.hierarchy['level_slices']};lead_groups={'pooled':slice(None),**{f'{start+1}_{end}':slice(start,end) for start,end in groups}}
    blocks=[4,8,13] if freq=='daily' else [6,9,12]
    for block in blocks:
        counts=draw_counts(len(y),block,9999,20261102+block)
        for level,pos in levels.items():
            for lead_group,leads in lead_groups.items():
                if block!=blocks[0] and (level!='airport' or lead_group!='pooled'):continue
                for contrast in CONTRASTS:
                    point,sample=aggregate_fixed(y,preds,counts,pos,leads,contrast)
                    rows.append({'frequency':freq,'model':model,'level':level,'lead_group':lead_group,'block_length':block,'contrast':contrast,'estimator':'fixed_test_projections',**interval(point,sample)})
    write_json(P/'fixed_case_audits'/f'{freq}_{model}.json',{'history_projection_replay_max_abs_gap':replay_gap,'shared_projection_source':'history Test residual covariance; same matrix applied to history and economic predictions'})
    return rows


def refit_case(ctx,freq,model,block,repetitions):
    import torch
    y,_,preds=load_case(freq,model);groups=[(0,7),(7,14),(14,21),(21,28)] if freq=='daily' else [(0,2),(2,4),(4,6)]
    engines={(key,i):RefitMinTS((y-preds[key])[:,start:end],ctx.hierarchy['summing_matrix']) for key in ['B','H','E'] for i,(start,end) in enumerate(groups)}
    counts=draw_counts(len(y),block,repetitions,20261102+block)
    den=np.abs(y[:,:,32:]).sum((1,2));raw_abs={key:np.abs(y[:,:,32:]-preds[key][:,:,32:]).sum((1,2)) for key in ['B','H','E']}
    values={key:np.empty(repetitions) for key in ['B','H','E','RB','RH','RE']}
    replay_gap=0.
    with torch.inference_mode():
        # Replay full-sample point estimates for all three forecasts against the saved MinT-S output.
        for (key,i),eng in engines.items():
            K,_,_=eng.fit(np.ones((1,len(y))));err=eng.replay_errors(K)[0];start,end=groups[i]
            replay_gap=max(replay_gap,float(np.abs(err-(y-preds['R'+key])[:,start:end,32:]).max()))
        assert replay_gap<1e-7,(model,replay_gap)
        for first in range(0,repetitions,64):
            last=min(first+64,repetitions);w=counts[first:last];wt=torch.as_tensor(w,device='cuda',dtype=torch.float64);denom=w@den
            for key in ['B','H','E']:
                values[key][first:last]=100*(w@raw_abs[key])/denom
                numerator=torch.zeros(last-first,device='cuda',dtype=torch.float64)
                for i in range(len(groups)):
                    eng=engines[key,i];K,_,_=eng.fit(w);ae=eng.origin_abs_errors(K);numerator+=(wt*ae).sum(1)
                values['R'+key][first:last]=100*numerator.cpu().numpy()/denom
    points={key:float(100*np.abs(y[:,:,32:]-preds[key][:,:,32:]).sum()/den.sum()) for key in values}
    samples={c:sum(coef*values[key] for key,coef in CONTRASTS[c].items()) for c in CORE}
    out=P/'refit_samples'/freq;out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/f'{model}_block{block}.npz',**samples)
    rows=[]
    for c in CORE:
        point=sum(coef*points[key] for key,coef in CONTRASTS[c].items())
        rows.append({'frequency':freq,'model':model,'level':'airport','lead_group':'pooled','block_length':block,'contrast':c,'estimator':'refitted_test_projections',**interval(point,samples[c])})
    write_json(P/'refit_case_audits'/f'{freq}_{model}_block{block}.json',{'history_and_economic_covariances_refitted_each_replicate':True,'base_covariance_refitted_each_replicate':True,'full_sample_replay_max_abs_gap':replay_gap,'repetitions':repetitions,'block_length':block,'device':'cuda float64'})
    del engines;gc.collect();torch.cuda.empty_cache()
    return rows


def main():
    P.mkdir(exist_ok=True);args=SimpleNamespace(legacy_root=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'),output_dir=P,device='cuda',workers=2,seeds=[2021,2022,2023],epochs=100,patience=10,batch_size=32);ctx=make_context(args)
    protocol={'scope':'follow-up statistical validation after observing the current Test results; not preregistered or a fresh holdout','primary_contrasts':list(CONTRASTS)[:3],'secondary_reconciliation_contrasts':list(CONTRASTS)[3:6],'secondary_operator_contrasts':list(CONTRASTS)[6:],'delta_sign':'candidate minus control WAPE; negative favors candidate','fixed_repetitions':9999,'refit_primary_repetitions':4999,'refit_sensitivity_repetitions':1999,'daily_blocks':[4,8,13],'monthly_blocks':[6,9,12],'resampling_unit':'origin blocks; all nodes and leads paired jointly; common resamples across models and conditions','inference_scope':'fixed trained forecasting/residual parameters and Validation choices; Test projections either fixed or refitted; same bootstrap Test sample used for fit and evaluation, reflecting the existing retrospective design','primary_multiple_testing':'Holm across 18 models x before/after/change =54; secondary reconciliation family54; common-matrix family36; horizon/level diagnostics BH-FDR per contrast','level_diagnostics':['overall','europe','region','state','airport'],'horizon_diagnostics':'existing seven-day groups; monthly two-month groups','sources':[source(Path(__file__)),source(ROOT/'scripts/statistical_validation_core.py')],'formulas':CONTRASTS}
    write_json(P/'protocol.json',protocol)
    cases=[('daily',m) for m in MODELS]+[('monthly','seasonal_naive_12')]
    fixed=[];refitted=[];start=time.time()
    for freq,model in cases:
        file=P/'case_tables'/f'fixed_{freq}_{model}.csv';file.parent.mkdir(parents=True,exist_ok=True)
        if file.exists():rows=pd.read_csv(file).to_dict('records')
        else:rows=fixed_case(ctx,freq,model);pd.DataFrame(rows).to_csv(file,index=False)
        fixed.extend(rows);print('Fixed inference complete',freq,model,'elapsed',round(time.time()-start,1),flush=True)
    fixed=adjust(pd.DataFrame(fixed));fixed.to_csv(P/'fixed_projection_inference.csv',index=False)
    for freq,model in cases:
        blocks=[4,8,13] if freq=='daily' else [6,9,12]
        for j,block in enumerate(blocks):
            n=4999 if j==0 else 1999;file=P/'case_tables'/f'refit_{freq}_{model}_block{block}.csv'
            if file.exists():rows=pd.read_csv(file).to_dict('records')
            else:rows=refit_case(ctx,freq,model,block,n);pd.DataFrame(rows).to_csv(file,index=False)
            refitted.extend(rows);print('Refit inference complete',freq,model,block,'elapsed',round(time.time()-start,1),flush=True)
            write_json(P/'status.json',{'status':'running','last_model':model,'last_block':block,'completed_refit_cases':len(refitted)//6,'total_refit_cases':57})
    refitted=adjust(pd.DataFrame(refitted));refitted.to_csv(P/'refitted_projection_inference.csv',index=False)
    write_json(P/'completion.json',{'status':'complete','daily_models':18,'monthly_references':1,'fixed_rows':len(fixed),'refitted_rows':len(refitted),'refit_cases':57,'elapsed_seconds':time.time()-start})
    write_json(P/'status.json',{'status':'complete','refit_cases':57});print('Statistical validation complete',flush=True)
if __name__=='__main__':main()
