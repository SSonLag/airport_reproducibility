"""Independent final-fit rerun. Keep every checkpoint and seed forecast."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
from types import SimpleNamespace
import sys,json,hashlib,time
ROOT=Path(__file__).resolve().parents[1]/'project';sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from src.prospective_experiment import Experiment,origins,actuals,shrink_covariance,mint_projection,atomic_npz
from src.seed_results import save_bundle,validate_bundle
O=Path(__file__).resolve().parents[1]/'work'/('refit_'+time.strftime('%Y%m%d_%H%M%S'));O.mkdir(parents=True,exist_ok=False);D=O/'rerun';D.mkdir(exist_ok=True)
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,default=str)+'\n');t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
models=['dlinear','olinear','linear'];rows=[];comparisons=[]
for name in models:
 source=ROOT/'outputs'/('prospective_atm_selected_9_v2' if name=='linear' else 'prospective_2026-11-04')
 protocol=json.loads((source/'protocol.json').read_text());settings=protocol['settings'].copy()
 for k in ['legacy_root','economic_dir']:settings[k]=Path(settings[k])
 settings.update(output_dir=D/name,models=[name],candidate_grid=None,device='cpu',workers=2,data_panel=ROOT/'data/raw_panel_used.npz',legacy_root=ROOT/'vendor/legacy',economic_dir=ROOT/'dataset/economic_2026-11-02')
 ex=Experiment(SimpleNamespace(**settings));selection=json.loads((source/'selection'/name/'selection.json').read_text());c=selection['candidate_index'];candidate=protocol['grid'][name][c]
 dest=D/name;dest.mkdir(exist_ok=True)
 write(dest/'protocol.json',dict(status='running',training_performed=True,fit_end='2021-12-31',selected_candidate=c,candidate=candidate,settings=settings,selection_source=str(source/'selection'/name/'selection.json'),original_protocol_sha256=sha(source/'protocol.json'),device_difference='CPU rerun; original execution device in source protocol',storage='retain all checkpoints, bases, logs, seeds, calibration and test predictions',script_sha256=sha(Path(__file__))))
 with np.load(source/'base'/name/f'candidate_{c}'/'test.npz') as z:testids=z['ids'].copy()
 with np.load(source/'base'/name/f'candidate_{c}'/'calibration.npz') as z:calids=z['ids'].copy();oldcal=z['prediction'].copy()
 dense=origins(ex.dates,'2022-01-01','2022-12-31',stride=1);ids=np.unique(np.r_[dense,testids]);ps=np.empty((3,len(ids),28,len(ex.nodes)))
 for level in ['europe','region','state','airport']:
  ni=np.flatnonzero(ex.levels==level);folder=dest/'models'/level;folder.mkdir(parents=True,exist_ok=True)
  bundle=dest/'levels'/f'{level}.npz'
  if bundle.exists():validate_bundle(bundle,ids,settings['seeds'])
  else:
   print('FIT',name,level,flush=True);fit=ex.fit_level(name,candidate,ex.values[:,ni],pd.Timestamp('2021-12-31'),folder)
   ex.predict_level(name,candidate,ex.values[:,ni],ids,folder,fit,seed_cache=bundle,seed_nodes=ex.nodes[ni],seed_levels=ex.levels[ni]);validate_bundle(bundle,ids,settings['seeds'])
  with np.load(bundle) as z:ps[:,:,:,ni]=z['prediction_by_seed']
  write(dest/'progress.json',dict(last_complete_level=level,timestamp=time.time(),checkpoints_retained=True))
 y=actuals(ex.values,ids)
 for split,subids in [('calibration',calids),('dense_calibration',dense),('test',testids)]:
  ix=np.searchsorted(ids,subids);save_bundle(dest/f'{split}_by_seed.npz',subids,settings['seeds'],ps[:,ix],y[ix],ex.nodes,ex.levels);validate_bundle(dest/f'{split}_by_seed.npz',subids,settings['seeds'])
 cp=ps[:,np.searchsorted(ids,calids)].mean(0);cy=actuals(ex.values,calids);tp=ps[:,np.searchsorted(ids,testids)].mean(0);ty=actuals(ex.values,testids)
 original={}
 for k,include in [('2',['europe','airport']),('3-state',['europe','state','airport']),('3-region',['europe','region','airport']),('4',['europe','region','state','airport'])]:
  ni=np.flatnonzero(np.isin(ex.levels,include));s=ex.s[ni];w,_,audit=shrink_covariance((cy-cp)[:,0,ni]);proj=mint_projection(s,w);pred=tp[:,:,ni]@proj.T
  atomic_npz(dest/'reconciled'/f'{k}.npz',ids=testids,node_indices=ni,actual=ty[:,:,ni],prediction=pred,projection=proj,covariance=w,calibration_errors=(cy-cp)[:,0,ni],prediction_by_seed=ps[:,np.searchsorted(ids,testids)][:,:,:,ni]@proj.T)
  # Original vs rerun calibration under identical 48-origin setting on fixed original test forecasts.
  with np.load(source/'test'/name/'forecasts.npz') as z:oldtest=z['base__Unreconciled'].copy()
  for variant,cal in [('original_calibration',oldcal),('rerun_calibration',cp)]:
   ww,_,_=shrink_covariance((cy-cal)[:,0,ni]);pp=oldtest[:,:,ni]@mint_projection(s,ww).T
   for level in ['airport','europe']:
    sel=ex.levels[ni]==level;val=100*np.abs(pp[:,:,sel]-ty[:,:,ni][:,:,sel]).sum()/np.abs(ty[:,:,ni][:,:,sel]).sum();comparisons.append(dict(model=name,variant=variant,structure=k,level=level,wape=val))
  for level in ['airport','europe']:
   sel=ex.levels[ni]==level;val=100*np.abs(pred[:,:,sel]-ty[:,:,ni][:,:,sel]).sum()/np.abs(ty[:,:,ni][:,:,sel]).sum();rows.append(dict(model=name,structure=k,level=level,wape=val))
 pd.DataFrame(rows).to_csv(D/'rerun_metrics.csv',index=False);pd.DataFrame(comparisons).to_csv(D/'calibration_impact_fixed_original_test.csv',index=False)
 write(dest/'COMPLETE.json',dict(status='complete',training_performed=True,seeds=settings['seeds'],calibration_origins=len(calids),dense_calibration_origins=len(dense),test_origins=len(testids),checkpoints_retained=True,seed_predictions_retained=True));print('MODEL COMPLETE',name,flush=True)
write(D/'COMPLETE.json',dict(status='complete',models=models,training_performed=True));print('ALL COMPLETE',flush=True)
