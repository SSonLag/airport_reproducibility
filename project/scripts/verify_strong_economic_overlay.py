#!/usr/bin/env python3
"""Audit strong-base overlays, regenerate fitted predictions, and independently recompute metrics."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import joblib
from types import SimpleNamespace
from statsmodels.stats.multitest import multipletests
from src.module.common import wape,write_json,digest
from src.reexperiment import make_context
from src.economic_experiment import panel,gain_interval
from src.economic_data import EconomicInputs
from src.module.economic_overlay import history_features,augment_features,apply_head
from scripts.run_strong_economic_overlay import P,PRIOR,CASES,INFOS

def main():
 assert json.loads((P/'completion.json').read_text())['status']=='complete'
 protocol=json.loads((P/'protocol.json').read_text())
 for item in protocol['code']+protocol['macro_sources']:assert digest(item['path'])==item['sha256']
 args=SimpleNamespace(legacy_root=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'),output_dir=P,device='cpu',workers=8,seeds=[2021,2022,2023],batch_size=32,epochs=100,patience=10)
 ctx=make_context(args);sl=ctx.hierarchy['level_slices']['airport'];summing=ctx.hierarchy['summing_matrix'];inputs=EconomicInputs(ROOT/'dataset/economic_2026-11-02')
 accuracy=pd.read_csv(P/'accuracy.csv',dtype={'horizon':str});gains=pd.read_csv(P/'economic_gains.csv',dtype={'horizon':str});rec=pd.read_csv(P/'reconciliation_accuracy.csv')
 forecast_count=0;metric_count=0;rec_count=0;maxgap=0.;maxnorm=0.;selected=[];negative=[];traces=0;bootstrap_checks=0
 for freq in ('daily','monthly'):
  data=panel(ctx,freq);features={info:{} for info in INFOS}
  for split,sp in data['splits'].items():
   history=history_features(sp,freq)
   for buffer in (14,30):
    g,e,audit=inputs.regional_features(sp['origins'],buffer)
    for trace in audit:
     for name,a in trace.items():
      cutoff=pd.Timestamp(a['cutoff']);assert pd.Timestamp(a['latest_used_event'])<=cutoff
      assert pd.Period(a['latest_period'],freq='Q' if name=='gdp' else 'M').end_time.tz_localize('UTC')<=cutoff;traces+=1
    for info in INFOS:
     if (info=='gdp_esi_30d')!=(buffer==30):continue
     features[info][split]=augment_features(history,info,g,e)
  for frequency,family in CASES:
   if frequency!=freq:continue
   folder=P/'forecasts'/freq/family
   bases={}
   for split,sp in data['splits'].items():
    with np.load(folder/'base'/f'{split}.npz') as z:
     bases[split]=z['prediction'];assert np.array_equal(z['actual'],sp['actual']);assert np.array_equal(z['target_dates'],sp['target_dates'])
   if family in ('dlinear','olinear'):
    for split in ('validation','test'):
     old=[]
     for level in ('europe','region','state','airport'):
      with np.load(PRIOR/'forecasts'/family/f'{level}_{split}.npz') as z:old.append(z['prediction'])
     np.testing.assert_array_equal(bases[split],np.concatenate(old,axis=-1))
   else:
    period=7 if freq=='daily' else 12
    for split,sp in data['splits'].items():
     anchor=sp['history'][:,-period+np.arange(data['horizon'])%period,:]*data['scale']+data['mean']
     np.testing.assert_allclose(bases[split],np.maximum(anchor,0),atol=1e-10)
   for info in ('base',*INFOS):
    forecast_count+=1
    if info!='base':
     meta=json.loads((folder/info/'complete.json').read_text());model=joblib.load(folder/info/'model.joblib')
     assert abs(meta['validation_wape_pct']-min(x['validation_wape_pct'] for x in meta['grid']))<1e-10
     candidate=[r for r in meta['grid'] if r['alpha']==meta['selected_alpha'] and r['strength']==meta['selected_strength']];assert len(candidate)==1
     assert abs(candidate[0]['validation_wape_pct']-meta['validation_wape_pct'])<1e-10
     head=model['head'];strength=model['strength'];assert strength==meta['selected_strength']
     if head is not None:
      x=features[info]['train'];z=(x-head.mean)/head.scale;target=((data['splits']['train']['actual']-bases['train'])/data['scale']).transpose(0,2,1)
      np.testing.assert_allclose(head.mean,x.mean(0),atol=1e-12);np.testing.assert_allclose(head.intercept,target.mean(0),atol=1e-12)
      error=np.einsum('ond,ndh->onh',z,head.coefficients)+head.intercept-target
      gradient=np.einsum('ond,onh->ndh',z,error)+head.alpha*head.coefficients
      norm=float(np.abs(gradient).max()/len(x));maxnorm=max(maxnorm,norm);assert norm<1e-8
     selected.append({'frequency':freq,'family':family,'information':info,'strength':strength,'alpha':meta['selected_alpha']})
    for split in ('validation','test'):
     with np.load(folder/info/f'{split}.npz') as z:
      y,p,dates=z['actual'],z['prediction'],z['target_dates'];assert np.array_equal(y,data['splits'][split]['actual']);assert np.array_equal(dates,data['splits'][split]['target_dates']);assert np.isfinite(p).all()
      if info!='base':np.testing.assert_allclose(p,apply_head(bases[split],head,features[info][split],data['scale'],strength),atol=1e-9,rtol=1e-12)
      if split=='validation' and info!='base':assert abs(wape(y[:,:,sl],p[:,:,sl])-meta['validation_wape_pct'])<1e-9
      if split=='test':
       negative.append({'frequency':freq,'family':family,'information':info,'negative_airport_forecasts':int((p[:,:,sl]<0).sum())})
       rows=accuracy[(accuracy.frequency==freq)&(accuracy.family==family)&(accuracy.information==info)]
       for r in rows.itertuples():
        ix=slice(None) if r.horizon=='pooled' else slice(int(r.horizon)-1,int(r.horizon));a,b=y[:,ix,sl],p[:,ix,sl]
        assert abs(wape(a,b)-r.wape_pct)<1e-9;assert abs(np.abs(a-b).mean()-r.mae)<1e-9;assert abs(np.sqrt(np.mean((a-b)**2))-r.rmse)<1e-9;metric_count+=1
    for r in rec[(rec.frequency==freq)&(rec.family==family)&(rec.information==info)].itertuples():
     with np.load(P/'reconciliation'/freq/family/info/'forecasts.npz') as z:
      a,b=z['actual'],z[r.method];assert abs(wape(a[:,sl],b[:,sl])-r.wape_pct)<1e-9
      gap=float(np.abs(b-b[:,sl]@summing.T).max())
      if r.method!='Base':assert gap<1e-5;maxgap=max(maxgap,gap)
      assert r.fit_split==r.selection_split=='test';rec_count+=1
  print('Verified',freq,flush=True)
 primary=gains.frequency.eq('daily')&gains.family.isin(['dlinear','olinear'])&gains.information.eq('gdp_esi')&gains.control.isin(['base','history'])&gains.horizon.eq('pooled')
 assert int(primary.sum())==4
 np.testing.assert_allclose(gains.loc[primary,'holm_p_primary_four'],multipletests(gains.loc[primary,'bootstrap_p_two_sided'],method='holm')[1])
 for r in gains[gains.horizon.eq('pooled')].itertuples():
  folder=P/'forecasts'/r.frequency/r.family
  with np.load(folder/r.information/'test.npz') as z:y,p=z['actual'][:,:,sl],z['prediction'][:,:,sl]
  with np.load(folder/r.control/'test.npz') as z:b=z['prediction'][:,:,sl]
  result=gain_interval(y,b,p,4 if r.frequency=='daily' else 6)
  for name in ('improvement_pp','ci95_low','ci95_high','bootstrap_p_two_sided'):assert abs(result[name]-getattr(r,name))<1e-9
  bootstrap_checks+=1
 assert forecast_count==28 and metric_count==133 and rec_count==392
 pd.DataFrame(selected).to_csv(P/'selected_heads.csv',index=False);pd.DataFrame(negative).to_csv(P/'negative_forecasts.csv',index=False)
 write_json(P/'verification.json',{'status':'passed','forecast_conditions':forecast_count,'regenerated_head_forecast_files':48,'independently_recomputed_accuracy_rows':metric_count,'independently_recomputed_reconciliation_rows':rec_count,'pooled_bootstrap_comparisons_recomputed':bootstrap_checks,'vintage_trace_checks':traces,'original_DLinear_OLinear_validation_test_exactly_preserved':True,'zero_strength_policy':'exact original including negatives','max_selected_head_normal_equation_residual':maxnorm,'max_reconciled_coherence_gap':maxgap,'primary_holm_tests':4})
 print((P/'verification.json').read_text())
if __name__=='__main__':main()
