from pathlib import Path
import json,hashlib,sys
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R));O=Path(__file__).parent;D=O/'rerun';S=O/'saved_checks'
from src.prospective_experiment import shrink_covariance,mint_projection,atomic_npz
from src.seed_results import validate_bundle
assert (D/'COMPLETE.json').exists(),'Wait for all final-fit reruns'
with np.load(R/'outputs/prospective_atm_selected_12_combined/hierarchy.npz') as z:levels=z['levels'];s=z['summing_matrix'];bottom=z['bottom_indices'];total=np.flatnonzero(levels=='europe')
base=[];effects=[];models=['dlinear','olinear','linear']
for m in models:
 with np.load(D/m/'test_by_seed.npz') as z:ty=z['actual'];pred=z['prediction'];byseed=z['prediction_by_seed'];ids=z['ids'];seeds=z['seeds']
 with np.load(R/'outputs/prospective_atm_selected_12_combined/test'/m/'forecasts.npz') as z:old=z['base__Unreconciled'];assert np.array_equal(ids,z['ids']);assert np.array_equal(ty,z['actual'])
 for level in ['airport','europe']:
  ix=np.flatnonzero(levels==level);den=ty[:,:,ix].sum();w=lambda p:100*np.abs(p[:,:,ix]-ty[:,:,ix]).sum()/den
  base.append(dict(model=m,level=level,original_base_wape=w(old),rerun_base_wape=w(pred),difference_pp=w(pred)-w(old),max_prediction_difference=np.max(abs(pred[:,:,ix]-old[:,:,ix])),seed_wape_mean=np.mean([w(p) for p in byseed]),seed_wape_sd=np.std([w(p) for p in byseed],ddof=1)))
 for split in ['calibration','dense_calibration','test']:validate_bundle(D/m/f'{split}_by_seed.npz',expected_seeds=seeds)
 for level in ['europe','region','state','airport']:
  for seed in seeds:assert (D/m/'models'/level/f'seed_{seed}.pt').exists()
oldmetrics=pd.read_csv(S/'actual_metrics.csv');newmetrics=pd.read_csv(D/'rerun_metrics.csv')
for m in models:
 for label,frame,columns in [('original',oldmetrics,False),('rerun',newmetrics,True)]:
  if columns:
   x=frame[frame.model==m].pivot(index='structure',columns='level',values='wape');da=x.loc['4','airport']-x.loc['2','airport'];dt=x.loc['4','europe']-x.loc['2','europe']
  else:
   x=frame[frame.model==m].set_index('structure');da=x.loc['4','airport_wape']-x.loc['2','airport_wape'];dt=x.loc['4','total_wape']-x.loc['2','total_wape']
  effects.append(dict(model=m,execution=label,airport_change=da,total_change=dt,A=dt-da))
pd.DataFrame(base).to_csv(D/'base_comparison.csv',index=False);pd.DataFrame(effects).to_csv(D/'effect_comparison.csv',index=False)
c=pd.read_csv(D/'calibration_impact_fixed_original_test.csv');rows=[]
for (m,v),g in c.groupby(['model','variant']):
 x=g.pivot(index='structure',columns='level',values='wape');a=x.loc['4','airport']-x.loc['2','airport'];t=x.loc['4','europe']-x.loc['2','europe'];rows.append(dict(model=m,variant=v,airport_change=a,total_change=t,A=t-a))
pd.DataFrame(rows).to_csv(D/'calibration_impact_contrasts.csv',index=False)
# Linear refit held fixed across weekly/daily and h1/horizon-band settings.
with np.load(D/'linear/dense_calibration_by_seed.npz') as z:cy=z['actual'];cp=z['prediction'];cids=z['ids']
with np.load(D/'linear/calibration_by_seed.npz') as z:weekly=z['ids']
with np.load(D/'linear/test_by_seed.npz') as z:ty=z['actual'];tp=z['prediction']
rows=[]
for frequency in ['weekly','daily']:
 mask=np.isin(cids,weekly) if frequency=='weekly' else ((cids>=weekly.min())&(cids<=weekly.max()))
 for bands in [False,True]:
  for structure,include in [('2',['europe','airport']),('4',['europe','region','state','airport'])]:
   ni=np.flatnonzero(np.isin(levels,include));pred=np.empty_like(tp[:,:,ni]);ss=s[ni]
   for lo,hi in ([(0,7),(7,14),(14,21),(21,28)] if bands else [(0,1)]):
    e=(cy-cp)[mask][:,lo:hi,ni].reshape(-1,len(ni));w,_,audit=shrink_covariance(e);p=mint_projection(ss,w)
    if bands:pred[:,lo:hi]=tp[:,lo:hi,ni]@p.T
    else:pred=tp[:,:,ni]@p.T
    atomic_npz(D/'linear/sensitivity'/f'{frequency}_{"bands" if bands else "h1"}_{structure}_{lo}_{hi}.npz',covariance=w,projection=p,calibration_errors=e,node_indices=ni)
   for level in ['airport','europe']:
    ix=levels[ni]==level;rows.append(dict(model='linear',condition=f'{frequency}-'+('bands' if bands else 'h1'),structure=structure,level=level,wape=100*np.abs(pred[:,:,ix]-ty[:,:,ni][:,:,ix]).sum()/ty[:,:,ni][:,:,ix].sum()))
pd.DataFrame(rows).to_csv(D/'linear_sensitivity.csv',index=False)
# Fixed-family paired bootstrap sensitivity substituting only the three new fitted models.
with np.load(S/'bootstrap_inputs.npz') as z:gain=z['gains_original_positive_convention'].copy();den=z['denominator'];allmodels=z['models'].astype(str)
for m in models:
 ps={}
 for k in ['2','4']:
  with np.load(D/m/'reconciled'/f'{k}.npz') as z:ps[k]=(z['prediction'],z['actual'],z['node_indices'])
  p,y,ni=ps[k];a=abs(p-y)[:,:,levels[ni]=='airport'].sum((1,2));t=abs(p-y)[:,:,levels[ni]=='europe'].sum((1,2));ps[k]=(a,t)
 ga=ps['2'][0]-ps['4'][0];gt=ps['2'][1]-ps['4'][1];gain[np.flatnonzero(allmodels==m)[0]]=gt-ga
rows=[]
for block in [4,8,13]:
 with np.load(S/f'bootstrap_block{block}_seed20261111.npz') as z:indices=z['indices']
 draws=np.empty((11,len(indices)));point=100*gain.sum(1)/den.sum()
 for start in range(0,len(indices),2000):
  ix=indices[start:start+2000];draws[:,start:start+len(ix)]=100*gain[:,ix].sum(2)/den[ix].sum(1)
 critical=np.quantile(np.max(abs(draws-point[:,None]),axis=0),.95)
 atomic_npz(D/f'mixed_family_bootstrap_block{block}.npz',draws_original_positive_convention=draws,point_original_positive_convention=point,models=allmodels,gains_original_positive_convention=gain,denominator=den,critical=critical)
 for m,p in zip(allmodels,point):rows.append(dict(model=m,block=block,A=-p,low=-p-critical,high=-p+critical,replicates=100000,seed=20261111,scope='sensitivity: original 8 models + 3 final-fit reruns; same stored resample indices'))
pd.DataFrame(rows).to_csv(D/'mixed_family_intervals_signed.csv',index=False)
print(pd.DataFrame(base).to_string(index=False));print(pd.DataFrame(effects).to_string(index=False));print(pd.DataFrame(rows)[pd.DataFrame(rows).model=='linear'].to_string(index=False))
(D/'ANALYSIS_COMPLETE.json').write_text(json.dumps(dict(status='complete',all_36_seed_checkpoints_retained=True,all_seed_calibration_and_test_predictions_retained=True,original_forecasts_not_overwritten=True,bootstrap_draws_and_inputs_retained=True),indent=2))
