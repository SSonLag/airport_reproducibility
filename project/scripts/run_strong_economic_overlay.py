#!/usr/bin/env python3
"""Attach train-fitted economic residual heads to frozen strong forecasting references."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import joblib
from types import SimpleNamespace
from src.module.common import source,write_json,wape,legacy,infer_neural
from src.reexperiment import make_context,load_data,LEVELS,METHODS,choose
from src.economic_experiment import panel,gain_interval
from src.economic_data import EconomicInputs
from src.module.economic_overlay import fit_heads,history_features,augment_features,apply_head
P=ROOT/'outputs/strong_economic_overlay_2026-11-02'
PRIOR=ROOT/'outputs/reexperiment_2026-11-01_converged'
INFOS=('bias','history','timing_only','gdp','gdp_esi','gdp_esi_30d')
CASES=(('daily','dlinear'),('daily','olinear'),('daily','seasonal_naive_7'),('monthly','seasonal_naive_12'))


def frozen_training(ctx,model,data,output):
    """Replay original frozen Train-only weights, ensemble first, fit residuals on Train."""
    import torch
    result={s:[] for s in ('train','validation','test')};audit=[]
    for level in LEVELS:
        dest=output/'base_cache'/model/f'{level}_train.npz'
        if dest.exists():
            with np.load(dest) as z:train=z['prediction']
        else:
            level_data=load_data(ctx,level);ids=np.arange(0,len(level_data['train']['X']),7);pred=[]
            assert np.array_equal(level_data['train']['Y_dates'][ids],data['splits']['train']['target_dates'])
            for seed in ctx.seeds:
                if model=='dlinear' and level in ('airport','state'):
                    folder=ctx.root/f'outputs/forecasting/low_rank_mint_confirmatory_training/{level}/{model}/seed_{seed}'
                else:folder=ctx.root/f'outputs/forecasting/low_rank_mint_extension_training/full/{model}/{level}/{model}/seed_{seed}'
                cfgpath=folder/'run_config.json';checkpoint=folder/'best_model.pt';cfg=json.loads(cfgpath.read_text())
                assert cfg['metadata']['calendar_ranges']['train']==['2016-01-01','2021-12-31']
                factory=legacy('factory');net=factory.build_model(factory.ModelConfig(model,random_state=seed,params=cfg['model_params']),input_size=len(level_data['channels']),seq_len=364,pred_len=28)
                net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict'],strict=True)
                val_ids=np.array([0]);replay=infer_neural(net,level_data['test'],val_ids,ctx.device,ctx.batch_size)*level_data['scale']+level_data['mean']
                # Source OOS files may round floats; exact ensemble is checked against the preserved result below.
                p=infer_neural(net,level_data['train'],ids,ctx.device,ctx.batch_size)*level_data['scale']+level_data['mean']
                if cfg['arguments']['clip_nonnegative']:p=np.maximum(p,0);replay=np.maximum(replay,0)
                pred.append(p);audit.append({'level':level,'seed':seed,'sources':[source(checkpoint),source(cfgpath)]})
                print('Frozen Train replay',model,level,seed,flush=True)
                # Per-seed first-origin check against originally exported Test forecasts.
                exported=ctx.root/f'outputs/forecasting/low_rank_mint_extension/full/{model}/{level}/seed_{seed}/oos_predictions.csv'
                f=pd.read_csv(exported,parse_dates=['origin_date']);f=f[f.origin_date.eq(pd.Timestamp('2023-01-01'))]
                idx=pd.MultiIndex.from_product([range(1,29),level_data['channels']],names=['lead','node_id'])
                reference=f.set_index(['lead','node_id']).reindex(idx).forecast.to_numpy().reshape(1,28,-1)
                gap=float(np.abs(replay-reference).max());scaled_gap=float(np.max(np.abs(replay-reference)/level_data['scale']))
                audit[-1]['checkpoint_replay_max_gap']=gap;audit[-1]['checkpoint_replay_max_scaled_gap']=scaled_gap
                assert np.isfinite(reference).all() and scaled_gap<1e-3,'Checkpoint replay mismatch beyond 0.001 Train standard deviations'
                print('Replay audit max movement/scaled gap',gap,scaled_gap,flush=True)
                del net
            train=np.mean(pred,axis=0);dest.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest,prediction=train,target_dates=data['splits']['train']['target_dates'])
            write_json(dest.with_suffix('.json'),{'checkpoint_audit':[a for a in audit if a['level']==level],'training_predictions':'in-sample frozen Train predictions; not cross-fitted'})
            del level_data,pred
        result['train'].append(train)
        for split in ('validation','test'):
            f=PRIOR/'forecasts'/model/f'{level}_{split}.npz'
            with np.load(f) as z:
                assert np.array_equal(z['target_dates'],data['splits'][split]['target_dates'])
                assert np.array_equal(z['actual'],data['splits'][split]['actual'][:,:,ctx.hierarchy['level_slices'][level]])
                result[split].append(z['prediction'])
    return {s:np.concatenate(v,axis=-1) for s,v in result.items()}


def seasonal(data,period):
    result={}
    for split,s in data['splits'].items():
        anchor=s['history'][:,-period+np.arange(data['horizon'])%period,:]
        result[split]=np.maximum(anchor*data['scale']+data['mean'],0)
    return result


def fit_case(ctx,data,family,bases,features):
    out=P/'forecasts'/data['frequency']/family;scale=data['scale'];sl=ctx.hierarchy['level_slices']['airport']
    for split,s in data['splits'].items():
        dest=out/'base';dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/f'{split}.npz',actual=s['actual'],prediction=bases[split],target_dates=s['target_dates'])
    residual=(data['splits']['train']['actual']-bases['train'])/scale
    for info in INFOS:
        folder=out/info
        if (folder/'complete.json').exists():print('Reuse',family,info,flush=True);continue
        begin=time.monotonic();xs=features[info];records=[];best=(float('inf'),None,None)
        v=data['splits']['validation'];score=wape(v['actual'][:,:,sl],bases['validation'][:,:,sl])
        records.append({'alpha':None,'strength':0.,'validation_wape_pct':score});best=(score,None,0.)
        for head in fit_heads(xs['train'],residual):
            for strength in (.25,.5,1.):
                prediction=apply_head(bases['validation'],head,xs['validation'],scale,strength)
                score=wape(v['actual'][:,:,sl],prediction[:,:,sl]);records.append({'alpha':head.alpha,'strength':strength,'validation_wape_pct':score,'normal_equation_score':head.normal_equation_score})
                if score<best[0]-1e-12:best=(score,head,strength)
        score,head,strength=best;folder.mkdir(parents=True,exist_ok=True)
        joblib.dump({'head':head,'strength':strength,'node_scale':scale},folder/'model.joblib')
        for split in ('validation','test'):
            s=data['splits'][split];prediction=apply_head(bases[split],head,xs[split],scale,strength)
            np.savez_compressed(folder/f'{split}.npz',actual=s['actual'],prediction=prediction,target_dates=s['target_dates'])
        write_json(folder/'complete.json',{'family':family,'frequency':data['frequency'],'information':info,'validation_wape_pct':score,'selected_alpha':head.alpha if head is not None else None,'selected_strength':strength,'grid':records,'train_residual_source':'frozen Train in-sample predictions; not cross-fitted','normal_equation_score':head.normal_equation_score if head is not None else None,'seconds':time.monotonic()-begin})
        print('Done',data['frequency'],family,info,'Validation',score,'strength',strength,flush=True)


def evaluate(ctx):
    from statsmodels.stats.multitest import multipletests
    sl=ctx.hierarchy['level_slices']['airport'];metrics=[];gains=[];subgroups=[]
    for freq,family in CASES:
        root=P/'forecasts'/freq/family;length=4 if freq=='daily' else 6
        with np.load(root/'base/test.npz') as z:actual,base=z['actual'],z['prediction']
        with np.load(root/'history/test.npz') as z:history=z['prediction']
        with np.load(root/'timing_only/test.npz') as z:timing=z['prediction']
        for info in ('base',*INFOS):
            with np.load(root/info/'test.npz') as z:pred=z['prediction'];assert np.array_equal(z['actual'],actual)
            for lead in ([None,1,7,14,28] if freq=='daily' else [None,1,3,6]):
                ix=slice(None) if lead is None else slice(lead-1,lead)
                y,p=actual[:,ix,sl],pred[:,ix,sl]
                metrics.append({'frequency':freq,'family':family,'information':info,'horizon':'pooled' if lead is None else str(lead),'wape_pct':wape(y,p),'mae':float(np.abs(y-p).mean()),'rmse':float(np.sqrt(np.mean((y-p)**2)))})
                if info=='base':continue
                for control,b in [('base',base),('history',history),('timing_only',timing)]:
                    if info==control:continue
                    gains.append({'frequency':freq,'family':family,'information':info,'control':control,'horizon':'pooled' if lead is None else str(lead),**gain_interval(y,b[:,ix,sl],p,length)})
        audit=json.loads((P/'information_audit'/f'{freq}_14_test.json').read_text());keep=np.array([not t['esi']['prior_snapshot_after_withdrawal'] for t in audit['traces']])
        with np.load(root/'gdp_esi/test.npz') as z:p=z['prediction']
        for name,b in [('base',base),('history',history),('timing_only',timing)]:
            subgroups.append({'frequency':freq,'family':family,'control':name,'analysis':'exclude_esi_withdrawal_carry',**gain_interval(actual[keep,:,sl],b[keep,:,sl],p[keep,:,sl],length)})
            for block in ((4,8,13) if freq=='daily' else (6,9,12)):
                subgroups.append({'frequency':freq,'family':family,'control':name,'analysis':'block_sensitivity',**gain_interval(actual[:,:,sl],b[:,:,sl],p[:,:,sl],block)})
    d=pd.DataFrame(gains)
    primary=(d.frequency.eq('daily')&d.family.isin(['dlinear','olinear'])&d.information.eq('gdp_esi')&d.control.isin(['base','history'])&d.horizon.eq('pooled'))
    d.loc[primary,'holm_p_primary_four']=multipletests(d.loc[primary,'bootstrap_p_two_sided'],method='holm')[1]
    pd.DataFrame(metrics).to_csv(P/'accuracy.csv',index=False);d.to_csv(P/'economic_gains.csv',index=False);pd.DataFrame(subgroups).to_csv(P/'sensitivities.csv',index=False)


def reconcile(ctx):
    sup,h=ctx.sup,ctx.hierarchy;rows=[];choices=[];s=h['summing_matrix'];sl=h['level_slices']['airport']
    old=dict(sup.DESIGN.HORIZON_GROUPS)
    try:
        for freq,family in CASES:
            horizon=28 if freq=='daily' else 6
            groups={'h1_7':(1,7),'h8_14':(8,14),'h15_21':(15,21),'h22_28':(22,28)} if freq=='daily' else {'m1_2':(1,2),'m3_4':(3,4),'m5_6':(5,6)}
            sup.DESIGN.HORIZON_GROUPS=groups
            values=pd.DataFrame(h['bottom_values'],index=pd.DatetimeIndex(h['dates']))
            if freq=='monthly':values=values.resample('MS').sum()
            bottom=values.loc['2023-01-01':'2026-03-31'].to_numpy();shares=(bottom/bottom.sum(1)[:,None]).mean(0);shares/=shares.sum()
            fixed={'Bottom-Up':sup.bottom_up_projection(s,sl),'TDGSA':sup.fixed_projection(s,shares,0),'TDGSF':sup.fixed_projection(s,bottom.sum(0)/bottom.sum(),0),'NSeries':sup.nseries_projection(s)[0]}
            for info in ('base',*INFOS):
                with np.load(P/'forecasts'/freq/family/info/'test.npz') as z:y,b,dates=z['actual'],z['prediction'],z['target_dates']
                index=pd.DataFrame({'origin_date':np.repeat(dates[:,0],horizon),'target_date':dates.reshape(-1),'lead':np.tile(np.arange(1,horizon+1),len(y))})
                panel_=SimpleNamespace(actual=y.reshape(-1,103),base_forecast=b.reshape(-1,103),sample_index=index,summing_matrix=s,level_slices=h['level_slices'],level_nodes=h['level_nodes'],airport_slice=sl)
                args=SimpleNamespace(target_condition_number=1e10,benchmark_repeats=1);mask=np.ones(len(index),dtype=bool)
                optimal,cov=sup.grouped_optimal_projections(args,panel_,mask);ix,actual,pred,audit=sup.method_forecasts(args,panel_,mask,optimal,fixed)
                pred['Base']=panel_.base_forecast;best=choose({m:wape(actual[:,sl],pred[m][:,sl]) for m in METHODS});pred['Test-best fixed']=pred[best];assembled=np.empty_like(actual)
                for lead in range(1,horizon+1):
                    selected=ix.lead.eq(lead).to_numpy();method=choose({m:wape(actual[selected,sl],pred[m][selected,sl]) for m in METHODS});assembled[selected]=pred[method][selected];choices.append({'frequency':freq,'family':family,'information':info,'lead':lead,'method':method})
                pred['Test-best horizon']=assembled
                for method,p in pred.items():
                    gap=float(np.max(np.abs(p-p[:,sl]@s.T)))
                    if method!='Base':assert np.allclose(p,p[:,sl]@s.T,atol=1e-6,rtol=1e-8)
                    rows.append({'frequency':freq,'family':family,'information':info,'method':method,'wape_pct':wape(actual[:,sl],p[:,sl]),'max_coherence_gap':gap,'fit_split':'test','selection_split':'test','best_fixed_method':best})
                dest=P/'reconciliation'/freq/family/info;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'forecasts.npz',actual=actual,**pred);cov.to_csv(dest/'test_covariance.csv',index=False);write_json(dest/'audit.json',{'fit_split':'test','selection_split':'test','groups':groups,**audit})
                print('Reconciled',freq,family,info,flush=True)
    finally:sup.DESIGN.HORIZON_GROUPS=old
    pd.DataFrame(rows).to_csv(P/'reconciliation_accuracy.csv',index=False);pd.DataFrame(choices).to_csv(P/'reconciliation_choices.csv',index=False)


def main():
    P.mkdir(parents=True,exist_ok=True)
    protocol={'role':'follow-up exploratory experiment after earlier Test inspection; no fresh holdout','base_models':CASES,'information':INFOS,'output_policy':'preserve original raw forecasts and use additive correction without new clipping; strength zero exactly recovers original including negative values','economic_model':'node-specific multioutput Ridge residual head attached to frozen three-seed base ensemble','head_train':'2016-2021 frozen-base in-sample residuals, not cross-fitted','selection':'2022 airport pooled Validation WAPE; one alpha and correction strength shared by all nodes and leads per condition','penalties':[1,100,10000],'strengths':[0,.25,.5,1.],'GDP_ESI_availability':'same ECB RTD recorded vintages, 14-day buffer; 30-day sensitivity; ESI prior nonempty snapshot carry retained and audited','primary_family':'4 pooled daily GDP+ESI gains: DLinear/OLinear x frozen base/history residual control, Holm four tests; local pre-fit specification, not external preregistration','bootstrap':{'replications':2000,'daily_blocks':4,'monthly_blocks':6},'reconciliation':'statistics estimated on Test and methods selected on Test; retrospective only','code':[source(ROOT/f) for f in ['src/module/economic_overlay.py','scripts/run_strong_economic_overlay.py']],'macro_sources':[source(f) for f in sorted((ROOT/'dataset/economic_2026-11-02/raw').glob('*'))]}
    path=P/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(protocol)),'Protocol mismatch; do not reuse results with different code'
    else:write_json(path,protocol)
    args=SimpleNamespace(legacy_root=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'),output_dir=P,device='cpu',workers=8,seeds=[2021,2022,2023],batch_size=32,epochs=100,patience=10)
    ctx=make_context(args);inputs=EconomicInputs(ROOT/'dataset/economic_2026-11-02');datasets={}
    for freq in ('daily','monthly'):
        data=panel(ctx,freq);datasets[freq]=data;features={info:{} for info in INFOS}
        for split,s in data['splits'].items():
            history=history_features(s,freq)
            for buffer in (14,30):
                g,e,audit=inputs.regional_features(s['origins'],buffer);write_json(P/'information_audit'/f'{freq}_{buffer}_{split}.json',{'buffer_days':buffer,'traces':audit})
                for info in INFOS:
                    if (info=='gdp_esi_30d')!=(buffer==30):continue
                    features[info][split]=augment_features(history,info,g,e)
        data['features']=features
        for frequency,family in CASES:
            if frequency!=freq:continue
            bases=frozen_training(ctx,family,data,P) if family in ('dlinear','olinear') else seasonal(data,7 if freq=='daily' else 12)
            fit_case(ctx,data,family,bases,features)
    evaluate(ctx);reconcile(ctx)
    write_json(P/'completion.json',{'status':'complete','frozen_references':4,'fitted_head_conditions':24,'total_forecast_conditions':28,'primary_four_tests':4,'exploratory_followup':True})
    print('Strong economic overlay experiment complete',flush=True)
if __name__=='__main__':main()
