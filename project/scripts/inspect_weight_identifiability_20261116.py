import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from types import SimpleNamespace
import sys,json,hashlib
import pandas as pd,numpy as np
ROOT=Path('/home/stevenpark00/research/airport');sys.path.insert(0,str(ROOT))
from src.module.common import configure,legacy
configure(Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'));sup=legacy('supplement')
h=sup.load_original_hierarchy(SimpleNamespace(raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES))
values=np.asarray(h['all_values'],float)
with np.load(ROOT/'outputs/prospective_atm_selected_12_combined/hierarchy.npz') as z:levels=z['levels'].copy()
root=ROOT/'outputs/prospective_atm_selected_9_v2';rows=[]
for model in ['linear','nlinear']:
 cache=root/'base'/model/'candidate_0'
 with np.load(cache/'calibration.npz') as z:ci=z['ids'].copy()
 with np.load(cache/'test.npz') as z:ti=z['ids'].copy()
 ids=np.r_[ci,ti];assert len(np.unique(ids))==214
 for level in ['europe','region','state','airport']:
  ix=np.flatnonzero(levels==level);p=root/'models'/model/'candidate_0/2021-12-31'/level/'fit.json';fit=json.loads(p.read_text())
  mean=np.array(fit['mean']);scale=np.array(fit['scale'])
  x=np.stack([((values[i-364:i][:,ix]-mean)/scale).astype('float32') for i in ids])
  if model=='nlinear':x=x-x[:,-1:,:]
  design=np.column_stack([x.transpose(0,2,1).reshape(-1,364).astype('float64'),np.ones(len(ids)*len(ix))])
  singular=np.linalg.svd(design,compute_uv=False);tol=singular[0]*max(design.shape)*np.finfo(float).eps
  rank=int((singular>tol).sum());effective=365 if model=='linear' else 364
  rows.append(dict(model=model,level=level,origins=len(ids),rows=len(design),columns=365,
   structural_effective_coefficients_per_lead=effective,numerical_rank=rank,
   unidentified_effective_directions=max(effective-rank,0),
   largest_singular=float(singular[0]),smallest_nonzero_singular=float(singular[rank-1]),
   nonzero_condition=float(singular[0]/singular[rank-1]),prediction_reconstruction_attempted=False))
  print(model,level,'rows',len(design),'rank',rank,'effective',effective,flush=True)
report=dict(status='inspection_complete',scope='Final 2021-12-31 Linear/NLinear shared affine map design identifiability only; no weights estimated',
 original_same_fit_calibration_origins=48,original_same_fit_test_origins=166,rank_diagnostics=rows,
 training_performed=False,model_weights_estimated=False,test_predictions_used_to_fit=False,new_period_evaluated=False)
(ROOT/'outputs/atm_weight_reconstruction_feasibility_20261116/inspection.json').write_text(json.dumps(report,indent=2)+'\n')
