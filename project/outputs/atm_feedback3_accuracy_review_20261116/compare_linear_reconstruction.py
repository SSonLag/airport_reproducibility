from pathlib import Path
import sys,json
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R));O=Path(__file__).parent;D=O/'rerun'
import numpy as np,pandas as pd
from src.prospective_experiment import shrink_covariance,mint_projection,atomic_npz
with np.load(O/'saved_checks/raw_panel_used.npz') as z:raw=z['values'];levels=z['levels'];s=z['summing_matrix']
root=R/'outputs/prospective_atm_selected_12_combined'
with np.load(root/'base/linear/candidate_0/calibration.npz') as z:ids=z['ids'];original=z['prediction']
with np.load(root/'test/linear/forecasts.npz') as z:test=z['base__Unreconciled'];y=z['actual'];tids=z['ids']
additional=np.empty_like(original);diff=[]
for level in ['europe','region','state','airport']:
 ix=np.flatnonzero(levels==level);p=R/'outputs/atm_feedback2_dense_20261111/cache/dense/linear'/level/'predictions.npz'
 with np.load(p) as z:where=np.searchsorted(z['ids'],ids);assert np.array_equal(z['ids'][where],ids);additional[:,:,ix]=z['prediction'][where]
 diff.append(dict(level=level,max_abs_prediction_difference=float(np.max(abs(additional[:,:,ix]-original[:,:,ix])))))
cy=np.stack([raw[i:i+28] for i in ids]);rows=[]
for label,cp in [('original_48',original),('previous_additional_calibration_on_same_48',additional)]:
 for k,include in [('2',['europe','airport']),('4',['europe','region','state','airport'])]:
  ix=np.flatnonzero(np.isin(levels,include));w,_,_=shrink_covariance((cy-cp)[:,0,ix]);p=mint_projection(s[ix],w);pred=test[:,:,ix]@p.T
  for level in ['airport','europe']:
   sel=levels[ix]==level;rows.append(dict(variant=label,structure=k,level=level,wape=100*abs(pred[:,:,sel]-y[:,:,ix][:,:,sel]).sum()/y[:,:,ix][:,:,sel].sum()))
 atomic_npz(D/f'linear_{label}_same48.npz',ids=ids,calibration_prediction=cp,calibration_actual=cy)
result=[]
for label,g in pd.DataFrame(rows).groupby('variant'):
 x=g.pivot(index='structure',columns='level',values='wape');a=x.loc['4','airport']-x.loc['2','airport'];t=x.loc['4','europe']-x.loc['2','europe'];result.append(dict(variant=label,airport_change=a,total_change=t,A=t-a))
pd.DataFrame(result).to_csv(D/'linear_previous_reconstruction_same48.csv',index=False);pd.DataFrame(diff).to_csv(D/'linear_previous_reconstruction_prediction_differences.csv',index=False)
print(pd.DataFrame(result).to_string(index=False));print(pd.DataFrame(diff).to_string(index=False))
