#!/usr/bin/env python3
"""Apply the same economic residual head to every daily forecaster, preserving prior studies."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,copy,shutil,warnings
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from types import SimpleNamespace
from joblib import Parallel,delayed
from src.module import MODELS,get_forecaster
from src.module.common import source,write_json,legacy,infer_neural,digest
from src.reexperiment import make_context,load_data,LEVELS
from src.economic_experiment import panel
from src.economic_data import EconomicInputs
from src.module.economic_overlay import history_features,augment_features
import scripts.run_strong_economic_overlay as overlay
P=ROOT/'outputs/all_model_economics_2026-11-02';BASE=ROOT/'outputs/resnet_extension_cuda_2026-11-02';OLD=ROOT/'outputs/reexperiment_2026-11-01_converged'
CASES=tuple(('daily',m) for m in MODELS)+(('monthly','seasonal_naive_12'),)


def train_stat_node(model,history,offsets,order,cache):
    """Train-only global parameter fitting; dynamic in-sample 28-step paths use past states only."""
    cache=Path(cache)
    if cache.exists():
        with np.load(cache) as z:return z['prediction']
    from statsmodels.tsa.arima.model import ARIMA
    mu,sd=float(history.mean()),float(history.std())
    if sd<1e-10:pred=np.full((len(offsets),28),max(mu,0.));audit={'constant':True}
    else:
        values=(history-mu)/sd
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if model=='arima':
                fitted=ARIMA(values,order=order).fit(method_kwargs={'maxiter':1000})
                if not fitted.mle_retvals.get('converged',False):fitted=fitted.model.fit(start_params=fitted.params,method_kwargs={'method':'powell','maxiter':1500})
            else:
                import pmdarima as pm
                auto=pm.auto_arima(values,seasonal=True,m=7,start_p=0,start_q=0,start_P=0,start_Q=0,max_p=2,max_q=2,max_P=1,max_Q=1,max_d=1,max_D=1,stepwise=True,suppress_warnings=True,error_action='ignore',n_jobs=1,maxiter=300)
                fitted=auto.arima_res_
                if not fitted.mle_retvals.get('converged',False):fitted=fitted.model.fit(start_params=fitted.params,method='powell',maxiter=1500,disp=False)
            if not fitted.mle_retvals.get('converged',False):raise RuntimeError('Train-only statistical fit did not converge: '+str(cache))
            pred=np.stack([np.asarray(fitted.get_prediction(start=int(t),end=int(t)+27,dynamic=True).predicted_mean) for t in offsets])*sd+mu
        pred=np.maximum(pred,0);assert np.isfinite(pred).all()
        audit={'converged':True,'order':list(fitted.model.order),'seasonal_order':list(fitted.model.seasonal_order),'parameter_fit_period':'2016-2021 Train only','dynamic_prediction':True,'warnings':sorted(set(type(w.message).__name__ for w in caught))}
    cache.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache,prediction=pred);write_json(cache.with_suffix('.json'),audit);return pred


def training_predictions(ctx,model,data):
    out=[]
    for level in LEVELS:
        target=P/'base_cache'/model/f'{level}_train.npz'
        if target.exists():
            with np.load(target) as z:assert np.array_equal(z['target_dates'],data['splits']['train']['target_dates']);out.append(z['prediction'])
            continue
        d=load_data(ctx,level);ids=np.arange(0,len(d['train']['X']),7);assert np.array_equal(d['train']['Y_dates'][ids],data['splits']['train']['target_dates'])
        oldctx=copy.copy(ctx)
        if model in ['lstm','autoformer']:oldctx.output=ROOT/'outputs/reexperiment_2026-11-01'
        elif model=='lasso':oldctx.output=OLD
        else:oldctx.output=P
        if model in ['arima','sarima_auto_weekly']:
            train=d['values'].loc['2016-01-01':'2021-12-31'];offsets=train.index.get_indexer(pd.DatetimeIndex(d['train']['Y_dates'][ids,0]));assert (offsets>=364).all()
            order=tuple(json.loads((OLD/'models/arima'/level/'selection.json').read_text())['order']) if model=='arima' else None
            local_root=str(ROOT)
            if local_root in sys.path:sys.path.remove(local_root)
            sys.path.insert(0,local_root)
            ps=Parallel(n_jobs=ctx.workers,backend='loky')(delayed(train_stat_node)(model,train.iloc[:,j].to_numpy(),offsets,order,P/'statistical_train_cache'/model/level/f'{j:03d}.npz') for j in range(len(d['channels'])))
            pred=np.stack(ps,axis=-1)
        else:
            pred,_=get_forecaster(model).predict_level(oldctx,level,d,ids,'train')
        assert pred.shape==d['actual_train'][ids].shape and np.isfinite(pred).all()
        target.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(target,prediction=pred,target_dates=d['train']['Y_dates'][ids]);out.append(pred)
        print('Train replay',model,level,flush=True);del d
    return np.concatenate(out,axis=-1)


def reuse_case(frequency,model,source_root):
    for subtree in ['forecasts','reconciliation']:
        origin=source_root/subtree/frequency/model;dest=P/subtree/frequency/model
        for f in origin.rglob('*'):
            if not f.is_file():continue
            t=dest/f.relative_to(origin);t.parent.mkdir(parents=True,exist_ok=True)
            if not t.exists():shutil.copy2(f,t)
            if subtree=="forecasts":assert digest(t)==digest(f)


def evaluate_all(ctx):
    from src.economic_experiment import gain_interval
    from statsmodels.stats.multitest import multipletests
    rows=[];gains=[]
    for freq,model in CASES:
        root=P/'forecasts'/freq/model;length=4 if freq=='daily' else 6
        with np.load(root/'base/test.npz') as z:y=z['actual'];base=z['prediction']
        with np.load(root/'history/test.npz') as z:history=z['prediction']
        for info in ['base',*overlay.INFOS]:
            with np.load(root/info/'test.npz') as z:assert np.array_equal(y,z['actual']);pred=z['prediction']
            for lead in ([None,1,7,14,28] if freq=='daily' else [None,1,3,6]):
                ix=slice(None) if lead is None else slice(lead-1,lead);actual=y[:,ix,32:];p=pred[:,ix,32:]
                tag={'frequency':freq,'family':model,'information':info,'horizon':'pooled' if lead is None else str(lead)}
                rows.append({**tag,'wape_pct':float(100*np.abs(actual-p).sum()/np.abs(actual).sum()),'mae':float(np.abs(actual-p).mean()),'rmse':float(np.sqrt(np.square(actual-p).mean()))})
                if info=='gdp_esi' and lead is None:
                    for control,b in [('base',base),('history',history)]:gains.append({**tag,'control':control,**gain_interval(actual,b[:,ix,32:],p,length)})
    d=pd.DataFrame(gains);ix=d.frequency.eq('daily');assert ix.sum()==36;d.loc[ix,'holm_p_daily_36']=multipletests(d.loc[ix,'bootstrap_p_two_sided'],method='holm')[1]
    pd.DataFrame(rows).to_csv(P/'accuracy.csv',index=False);d.to_csv(P/'economic_gains.csv',index=False)


def main():
    P.mkdir(exist_ok=True);args=SimpleNamespace(legacy_root=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'),output_dir=P,device='cuda',workers=8,seeds=[2021,2022,2023],epochs=100,patience=10,batch_size=32)
    ctx=make_context(args);write_json(P/'protocol.json',{'cases':CASES,'training_predictions':'frozen Train in-sample predictions; ETS and seasonal window forecasts; ARIMA/SARIMA parameters fit on full Train, dynamic multi-step paths from historical states; evaluation retains original rolling forecasts','device':ctx.device,'residual_head':'same history/calendar and GDP/ESI head; alpha 1/100/10000; strength 0/.25/.5/1 chosen Validation WAPE','fit_period':'2016-2021','select_period':'2022','test_period':'2023-2026Q1','reconciliation_fit':'test','code':[source(Path(__file__))]})
    overlay.P=P;overlay.CASES=CASES
    for model in ['dlinear','olinear','seasonal_naive_7']:reuse_case('daily',model,ROOT/'outputs/strong_economic_overlay_2026-11-02')
    for model in ['resnet18','resnet50']:reuse_case('daily',model,BASE/'economic')
    reuse_case('monthly','seasonal_naive_12',ROOT/'outputs/strong_economic_overlay_2026-11-02')
    inputs=EconomicInputs(ROOT/'dataset/economic_2026-11-02');data=panel(ctx,'daily');features={info:{} for info in overlay.INFOS}
    for split,s in data['splits'].items():
        history=history_features(s,'daily')
        for buffer in [14,30]:
            g,e,audit=inputs.regional_features(s['origins'],buffer);write_json(P/'information_audit'/f'daily_{buffer}_{split}.json',{'buffer_days':buffer,'traces':audit})
            for info in overlay.INFOS:
                if (info=='gdp_esi_30d')!=(buffer==30):continue
                features[info][split]=augment_features(history,info,g,e)
    # Fast models first; statistical Train-only parameter replay is resumable per node.
    pending=[m for m in MODELS if m not in ['dlinear','olinear','seasonal_naive_7','resnet18','resnet50']]
    pending.sort(key=lambda m:m in ['arima','sarima_auto_weekly'])
    for model in pending:
        if all((P/'forecasts/daily'/model/info/'complete.json').exists() for info in overlay.INFOS):continue
        bases={'train':training_predictions(ctx,model,data)}
        for split in ['validation','test']:
            preds=[]
            for level in LEVELS:
                with np.load(BASE/'forecasts'/model/f'{level}_{split}.npz') as z:assert np.array_equal(z['target_dates'],data['splits'][split]['target_dates']);preds.append(z['prediction'])
            bases[split]=np.concatenate(preds,axis=-1)
        overlay.fit_case(ctx,data,model,bases,features)
        write_json(P/'status.json',{'status':'running','last_completed_model':model,'completed_head_cases':len(list((P/'forecasts').glob('*/*/gdp_esi/complete.json')))})
    evaluate_all(ctx);overlay.reconcile(ctx)
    write_json(P/'completion.json',{'status':'complete','daily_models':18,'monthly_models':1,'forecast_conditions':133,'new_daily_models':13,'head_conditions':114,'test_statistics':'test'})
    write_json(P/'status.json',{'status':'complete','daily_models':18,'monthly_references':1,'forecast_conditions':133})
    print('All model economic experiments completed',flush=True)
if __name__=='__main__':main()
