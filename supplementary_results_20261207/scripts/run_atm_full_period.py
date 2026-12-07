#!/usr/bin/env python3
"""Extend all 11 frozen forecasters through September 2026; reconstruct only ETS/XGBoost/Linear."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import argparse
from contextlib import ExitStack
from datetime import datetime,timezone
import fcntl,hashlib,json,shutil,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from src.prospective_experiment import Experiment,STATISTICAL,CLASSICAL,origins,actuals
from src.seed_results import validate_bundle,save_bundle
from run_atm_additional_period import merge_panel,metrics,save_npz
from run_atm_calibration_generalization import train_fixed_epochs,compact_statistical,restore_statistical,same_predictions

MODELS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer']
NEW_MODELS={'ets_ana_weekly','xgboost','linear'}
EXECUTION_ORDER=['ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer','ets_ana_weekly','sarima_auto_weekly']
LEVELS=['europe','region','state','airport']
STRUCTURES={'2':['europe','airport'],'3-state':['europe','state','airport'],'3-region':['europe','region','airport'],'4':['europe','region','state','airport']}
FOLDERS=dict(zip(STRUCTURES,['2_airport_europe','3_airport_state_europe','3_airport_region_europe','4_full']))
PHASES={m:'phase1_8models' for m in ['ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear']}
PHASES.update(timemixer='phase2_timemixer',ets_ana_weekly='phase3_ets',sarima_auto_weekly='phase4_sarima')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for b in iter(lambda:stream.read(2**20),b''):h.update(b)
 return h.hexdigest()
def dump(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)
def full_grid(dates,old_ids,start,end):
 ids=origins(dates,start,end)
 if not np.isin(old_ids,ids).all():raise ValueError('Original Test is not a subset of requested full grid')
 missing=np.setdiff1d(ids,old_ids)
 boundary=missing[dates[missing]<pd.Timestamp('2026-04-01')]
 subsequent=missing[dates[missing]>=pd.Timestamp('2026-04-01')]
 return ids,boundary,subsequent

def stat_forecast(record,values,dates,ids):
 """Rebuild the frozen filter from parameters, update with observed history only."""
 end=pd.Timestamp(record['fit_end']);mask=(dates>='2016-01-01')&(dates<=end)
 offset=float(record['transform']['offset']);unit=float(record['transform']['scale'])
 result=restore_statistical(record,(values[mask]-offset)/unit);cursor=dates.get_loc(end)+1
 out=np.empty((len(ids),28,1))
 if np.any(np.diff(ids)<=0):raise ValueError('Statistical origins must be strictly chronological')
 for k,first in enumerate(ids):
  if first>cursor:result=result.append((values[cursor:first]-offset)/unit,refit=False)
  cursor=first;out[k,:,0]=np.maximum(np.asarray(result.forecast(28))*unit+offset,0)
 if not np.isfinite(out).all():raise ValueError('Nonfinite statistical forecast')
 return out

class FullPeriod:
 def __init__(self,a):self.a=a;self.inputs={};self.phase_records={};self.replays=[];self.checks=[]
 def track(self,p):
  p=Path(p).resolve();self.inputs[str(p)]=sha(p);return p
 def j(self,p):return json.loads(self.track(p).read_text())
 def z(self,p):
  with np.load(self.track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
 def phase(self,m):
  name=PHASES[m]
  if name not in self.phase_records:
   root=ROOT/'outputs'/f'atm_calibration_{name}_20261116';record=self.j(root/'completion.json')
   if record['status']!='complete':raise ValueError('Calibration phase not complete: '+name)
   self.phase_records[name]=(root,record)
  return self.phase_records[name]
 def bound(self,p,phase):
  p=Path(p).resolve();expected=phase['source_sha256'].get(str(p))
  if expected is None or sha(p)!=expected:raise ValueError('Previously verified checkpoint changed or unbound: '+str(p))
  self.track(p)
 def config(self,m):
  source=Path(self.parent['model_sources'][m]);protocol=self.j(source/'protocol.json')
  selected=self.j(source/'selection'/m/'selection.json')['candidate_index'];candidate=protocol['grid'][m][selected]
  settings=protocol['settings'].copy();settings['legacy_root']=self.a.legacy_root
  worker=Experiment.__new__(Experiment);worker.a=SimpleNamespace(**settings);worker.dates=self.dates;worker.device=self.a.device;worker.factory=None
  return source,protocol,selected,candidate,worker
 def prepare_data(self):
  a=self.a;self.parent=self.j(a.source/'protocol.json');h=self.z(a.source/'hierarchy.npz')
  self.nodes=h['nodes'];self.levels=h['levels'];self.bottom=h['bottom_indices'];self.s=h['summing_matrix'];old_dates=pd.DatetimeIndex(h['dates'])
  if a.data_panel:
   z=self.z(a.data_panel);old=z['values'].astype(float)
   for k in ['nodes','levels','bottom_indices','summing_matrix','dates']:
    if not np.array_equal(h[k],z[k]):raise ValueError('Original portable panel metadata differs')
  else:
   from src.module.common import configure,legacy
   configure(a.legacy_root);sup=legacy('supplement')
   z=sup.load_original_hierarchy(SimpleNamespace(raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES))
   old=np.asarray(z['all_values'],float)
   if not np.array_equal(pd.DatetimeIndex(z['dates']),old_dates):raise ValueError('Original raw dates differ')
  digest=hashlib.sha256(old.tobytes()+old_dates.values.tobytes()+self.s.tobytes()+self.nodes.tobytes()+self.levels.tobytes()).hexdigest()
  if digest!=self.parent['data_sha256']:raise ValueError('Original data hash differs')
  frame=pd.read_csv(self.track(a.new_csv))
  self.values,self.dates,_,self.panel_audit=merge_panel(old,old_dates,self.nodes,self.levels,self.s,self.bottom,frame,'2026-04-01',a.end)
  ref=self.z(a.source/'test'/a.models[0]/'forecasts.npz');self.old_ids=ref['ids']
  self.ids,self.boundary,self.followup=full_grid(self.dates,self.old_ids,'2023-01-01',a.end)
  self.locations={int(v):i for i,v in enumerate(self.ids)}
  if a.end=='2026-09-30' and (len(self.ids),len(self.boundary),len(self.followup))!=(192,4,22):raise ValueError('Expected full grid 192 = 166 + 4 + 22')
  self.matrices={};plans=[]
  for m in a.models:
   source,protocol,c,candidate,worker=self.config(m)
   phase_root,verified=self.phase(m)
   for entry in protocol.get('code',[]):
    path=Path(entry['path'])
    if m not in NEW_MODELS:self.bound(path,verified)
    elif path.exists():self.track(path)
   if m not in NEW_MODELS and verified['protocol']['device']!=a.device:raise ValueError('Use the device of the verified retained-model replay')
   cache=a.reconstruction_cache/m
   for level in LEVELS:
    ix=np.flatnonzero(self.levels==level)
    if m in NEW_MODELS:
     folder=a.model_dir/m/level
    elif m in ['dlinear','olinear']:
     folder=source/'models'/m/f'candidate_{c}/2021-12-31'/level
     for p in folder.rglob('*'):
      if p.is_file():self.bound(p,verified)
    elif m in STATISTICAL:
     folder=cache/level
     for j in range(len(ix)):self.bound(folder/f'node_{j:03}'/'final_parameters.json',verified)
    else:
     folder=cache/level/'final_weights'
     self.bound(folder/'fit.json',verified)
     for seed in worker.a.seeds:self.bound(folder/f'seed_{seed}.joblib' if m in CLASSICAL else folder/f'seed_{seed}.pt',verified)
    original_fit=source/'models'/m/f'candidate_{c}/2021-12-31'/level/'fit.json';self.track(original_fit)
   for k,include in STRUCTURES.items():
    expected_ix=np.flatnonzero(np.isin(self.levels,include))
    for condition in a.calibrations:
     path=a.analysis/m/FOLDERS[k]/'projections.npz' if condition=='weekly' else phase_root/f'{m}_daily-h1_{k}_common-h1_matrix.npz'
     z=self.z(path);p=z['MinT-S'] if condition=='weekly' else z['P']
     if not np.array_equal(z['node_indices'],expected_ix) or not np.allclose(p@self.s[expected_ix],self.s[expected_ix],atol=1e-6):raise ValueError('Frozen P metadata/coherence differs')
     self.matrices[(m,k,condition)]=(expected_ix,p)
   plans.append(dict(model=m,action='reconstruct final 2021 model once, then replay gate' if m in NEW_MODELS else 'reuse verified retained final model/parameters',
     new_forecast_origins=4 if m in ['dlinear','olinear'] else len(self.boundary)+len(self.followup),reuse_prior_subsequent=m in ['dlinear','olinear']))
  for p in [Path(__file__),ROOT/'scripts/run_atm_calibration_generalization.py',ROOT/'src/prospective_experiment.py',ROOT/'src/seed_results.py']:self.track(p)
  return dict(models=plans,device=a.device,full_origins=len(self.ids),original_origins=len(self.old_ids),boundary_origins=len(self.boundary),subsequent_origins=len(self.followup),
   boundary_first_targets=self.dates[self.boundary].strftime('%Y-%m-%d').tolist(),first_target=str(self.dates[self.ids[0]].date()),last_target=str(self.dates[self.ids[-1]+27].date()),
   end=a.end,training_end='2021-12-31',calibration_year=2022,calibrations=a.calibrations,stage=a.stage,reconstruct_missing=a.reconstruct_missing,
   data_sha256=digest,panel_audit=self.panel_audit,source_sha256=self.inputs.copy(),weights_deleted=False,
   protocol='append forecasts on full original weekly grid; no OOF/search/random-hierarchy rerun')
 def checkpoint_folder(self,m,level,source,c):
  if m in NEW_MODELS:return self.a.model_dir/m/level
  if m in ['dlinear','olinear']:return source/'models'/m/f'candidate_{c}/2021-12-31'/level
  root=self.a.reconstruction_cache/m/level
  return root if m in STATISTICAL else root/'final_weights'
 def ensure_model(self,m,level,source,protocol,c,candidate,worker):
  folder=self.checkpoint_folder(m,level,source,c)
  if m not in NEW_MODELS:return folder
  ix=np.flatnonzero(self.levels==level);values=self.values[:,ix];original=source/'models'/m/f'candidate_{c}/2021-12-31'/level
  model_protocol=dict(model=m,level=level,candidate=candidate,seeds=worker.a.seeds,device=self.a.device,fit_end='2021-12-31',
   data_sha256=self.parent['data_sha256'],source_fit_sha256=sha(original/'fit.json'),code_sha256=sha(Path(__file__)))
  if m=='linear':model_protocol['selected_epochs']={str(seed):self.j(original/f'seed_{seed}.json')['selected_epoch'] for seed in worker.a.seeds}
  model_snapshot=folder/'protocol.json';ready=folder/'model_manifest.json'
  if model_snapshot.exists() and json.loads(model_snapshot.read_text())!=model_protocol:raise ValueError('Prepared model settings differ; use new --model-dir')
  if ready.exists():
   record=self.j(ready)
   for name,digest in record['fitted_files_sha256'].items():
    if not Path(name).exists() or sha(Path(name))!=digest:raise ValueError('Prepared model changed: '+name)
   return folder
  if self.a.stage=='evaluate':raise RuntimeError('Model preparation incomplete; run --stage prepare or --stage all first: '+m+'/'+level)
  if not self.a.reconstruct_missing:raise RuntimeError('New model preparation requires --reconstruct-missing: '+m+'/'+level)
  dump(model_snapshot,model_protocol)
  if m in STATISTICAL:
   if not self.a.reconstruct_missing and not all((folder/f'node_{j:03}/final_parameters.json').exists() for j in range(len(ix))):raise RuntimeError('ETS reconstruction needs --reconstruct-missing')
   for j in range(len(ix)):
    node=folder/f'node_{j:03}';node.mkdir(parents=True,exist_ok=True);record_path=node/'final_parameters.json'
    if record_path.exists():continue
    print(f'[prepare] ETS / {level} / node {j+1}/{len(ix)}',flush=True)
    import joblib
    temp=node/'temporary_fit';worker.fit_level(m,candidate,values[:,j:j+1],'2021-12-31',temp)
    result=joblib.load(temp/'node_0.joblib');diagnostic=json.loads((temp/'node_0.json').read_text());pending=node/'parameters.pending.json'
    record=compact_statistical(result,pending,m,dict(offset=0.,scale=1.))
    train=values[(self.dates>='2016-01-01')&(self.dates<='2021-12-31'),j]
    restored=restore_statistical(record,train)
    if not np.allclose(restored.forecast(28),result.forecast(28),atol=1e-8,rtol=1e-9):raise ValueError('ETS compact parameter replay failed')
    dump(node/'fit_diagnostics.json',diagnostic);pending.replace(record_path)
    shutil.rmtree(temp) # Only transient full state-space results; final params are kept.
   dump(ready,dict(status='complete',protocol=model_protocol,fitted_files_sha256={str(p.resolve()):sha(p) for p in folder.rglob('*') if p.is_file() and p!=ready}))
   return folder
  suffix='joblib' if m in CLASSICAL else 'pt'
  complete=(folder/'fit.json').exists() and all((folder/f'seed_{s}.{suffix}').exists() for s in worker.a.seeds)
  if complete:
   dump(ready,dict(status='complete',protocol=model_protocol,fitted_files_sha256={str(p.resolve()):sha(p) for p in folder.rglob('*') if p.is_file() and p!=ready}))
   return folder
  if not self.a.reconstruct_missing:raise RuntimeError(m+' reconstruction needs --reconstruct-missing')
  folder.mkdir(parents=True,exist_ok=True)
  if m in CLASSICAL:worker.fit_level(m,candidate,values,'2021-12-31',folder)
  else:train_fixed_epochs(worker,m,candidate,values,folder,original)
  dump(ready,dict(status='complete',protocol=model_protocol,fitted_files_sha256={str(p.resolve()):sha(p) for p in folder.rglob('*') if p.is_file() and p!=ready}))
  return folder
 def group(self,m,level,ids,label,worker,candidate,folder):
  """Never combine the original calibration/Test or extension batch groups."""
  ix=np.flatnonzero(self.levels==level);dest=self.a.output/'groups'/m/level;dest.mkdir(parents=True,exist_ok=True)
  cache=dest/(label+'.npz')
  if cache.exists():
   z=self.z(cache)
   if not np.array_equal(z['ids'],ids) or z['prediction'].shape!=(len(ids),28,len(ix)) or not np.isfinite(z['prediction']).all():raise ValueError('Group cache differs')
   if m not in STATISTICAL:validate_bundle(cache,ids,worker.a.seeds)
   return z['prediction']
  print(f'[inference] {m} / {level} / {label}: {len(ids)} origins',flush=True)
  if m in STATISTICAL:
   pred=np.empty((len(ids),28,len(ix)))
   for j in range(len(ix)):
    record=self.j(folder/f'node_{j:03}/final_parameters.json')
    pred[:,:,j:j+1]=stat_forecast(record,self.values[:,ix[j]],self.dates,ids)
   save_npz(cache,ids=ids,prediction=pred)
  else:
   fit=self.j(folder/'fit.json')
   if fit['fit_end']!='2021-12-31' or fit['seeds']!=worker.a.seeds or fit['candidate']!=candidate:raise ValueError('Frozen fit metadata differs')
   worker.predict_level(m,candidate,self.values[:,ix],ids,folder,fit,seed_cache=cache,seed_nodes=self.nodes[ix],seed_levels=self.levels[ix])
  return self.z(cache)['prediction']
 def check_model_replay(self,m,source,c,worker,candidate,folders,old):
  cal=self.z(source/'base'/m/f'candidate_{c}/calibration.npz')
  if m not in NEW_MODELS:
   phase_root,done=self.phase(m);path=phase_root/'reconstruction_audit.csv'
   if sha(path)!=done['artifact_sha256'].get(str(path.resolve())):raise ValueError('Previous replay audit changed')
   audit=pd.read_csv(self.track(path));audit=audit[audit.model==m]
   if len(audit)!=4 or not audit.passed.all() or not audit.reconstructed_test_passed.fillna(False).all():raise ValueError('Previous model replay not passed')
   for level in LEVELS:
    cache=self.a.reconstruction_cache/m/level/'forecasts.npz';self.bound(cache,done);z=self.z(cache)
    positions=pd.Index(z['ids']).get_indexer(old['ids'])
    if (positions<0).any():raise ValueError('Missing previously replayed Test origins')
    ix=np.flatnonzero(self.levels==level);check=same_predictions(z['prediction'][positions],old['base__Unreconciled'][:,:,ix])
    if not check['passed']:raise ValueError('Retained model replay cache no longer matches')
    self.replays.append(dict(model=m,level=level,split='original_test',source='previous verified replay + checkpoint hash',**check))
   return
  # Missing-model reconstruction must pass original 2022 and 2023-2026.03 outputs before extension.
  for level in LEVELS:
   ix=np.flatnonzero(self.levels==level)
   for label,ids,reference in [('original_calibration',cal['ids'],cal['prediction']),('original_test',old['ids'],old['base__Unreconciled'])]:
    pred=self.group(m,level,ids,label,worker,candidate,folders[level]);check=same_predictions(pred,reference[:,:,ix])
    self.replays.append(dict(model=m,level=level,split=label,source='fresh reconstruction replay',**check))
    pd.DataFrame(self.replays).to_csv(self.a.output/'reconstruction_audit.csv',index=False)
    if not check['passed']:raise RuntimeError(m+' replay failed; do not tune to Test. See reconstruction_audit.csv. Final weights are preserved.')
 def extended_base(self,m,source,c,worker,candidate,folders,old):
  base=np.empty((len(self.ids),28,len(self.nodes)));loc=np.array([self.locations[int(i)] for i in old['ids']]);base[loc]=old['base__Unreconciled']
  if not np.array_equal(old['ids'],self.old_ids):raise ValueError('Original Test origin order differs by model')
  for level in LEVELS:
   ix=np.flatnonzero(self.levels==level)
   for label,ids in [('boundary',self.boundary),('subsequent',self.followup)]:
    if not len(ids):continue
    if label=='subsequent' and m in ['dlinear','olinear']:
     path=self.a.prior_subsequent/'base'/m/(level+'_by_seed.npz');z=self.z(path)
     done=self.j(self.a.prior_subsequent/'completion.json')
     if done['status']!='complete' or sha(path)!=done['artifact_sha256'].get(str(path.resolve())):raise ValueError('Prior subsequent cache is not verified/unchanged')
     if not np.array_equal(z['ids'],ids) or not np.array_equal(z['actual'],actuals(self.values[:,ix],ids)):raise ValueError('Prior subsequent data differs')
     pred=z['prediction']
    else:pred=self.group(m,level,ids,label,worker,candidate,folders[level])
    local=np.array([self.locations[int(i)] for i in ids]);base[np.ix_(local,np.arange(28),ix)]=pred
  if not np.isfinite(base).all():raise ValueError('Nonfinite extended base')
  return base
 def run(self):
  a=self.a;plan=self.prepare_data()
  if a.dry_run:
   print(json.dumps({k:v for k,v in plan.items() if k!='source_sha256'}|{'experiment_executed':False},ensure_ascii=False,indent=2));return
  a.output.mkdir(parents=True,exist_ok=True);a.model_dir.mkdir(parents=True,exist_ok=True)
  with ExitStack() as locks:
   for root,mode in [(a.output,fcntl.LOCK_EX),(a.model_dir,fcntl.LOCK_EX),(a.reconstruction_cache,fcntl.LOCK_SH)]:
    lock=locks.enter_context((root/'.run.lock').open('a'));fcntl.flock(lock,mode|fcntl.LOCK_NB)
   import torch
   torch.set_num_threads(2)
   if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in terminal')
   fingerprint={k:v for k,v in plan.items() if k not in ['stage','source_sha256','reconstruct_missing']};fingerprint['source_sha256']=plan['source_sha256']
   signature=a.output/'protocol.json'
   if signature.exists() and json.loads(signature.read_text())!=fingerprint:raise ValueError('Output inputs/settings changed; use new --output')
   if (a.output/'completion.json').exists():
    done=self.j(a.output/'completion.json')
    for name,h in done['artifact_sha256'].items():
     if not Path(name).exists() or sha(Path(name))!=h:raise ValueError('Completed output changed: '+name)
    for name,h in done['source_sha256'].items():
     if not Path(name).exists() or sha(Path(name))!=h:raise ValueError('Completed source changed: '+name)
    print('Skip completed:',a.output);return
   dump(signature,fingerprint)
   y=actuals(self.values,self.ids)
   if a.stage!='prepare':save_npz(a.output/'actuals.npz',ids=self.ids,actual=y,nodes=self.nodes,levels=self.levels)
   rows=[];airport_rows=[];audits=[];preparation=[]
   for number,m in enumerate(a.models,1):
    print(f'\n[model {number}/{len(a.models)}] {m}',flush=True)
    source,protocol,c,candidate,worker=self.config(m)
    folders={level:self.ensure_model(m,level,source,protocol,c,candidate,worker) for level in LEVELS}
    for folder in folders.values():
     for p in folder.rglob('*'):
      if p.is_file() and 'temporary_fit' not in p.parts:self.track(p)
    old=self.z(source/'test'/m/'forecasts.npz');self.check_model_replay(m,source,c,worker,candidate,folders,old)
    preparation.append(dict(model=m,reconstructed=m in NEW_MODELS,folders={k:str(v) for k,v in folders.items()}))
    if a.stage=='prepare':continue
    dest=a.output/'base'/m;dest.mkdir(parents=True,exist_ok=True);cache=dest/'forecasts.npz'
    if cache.exists():
     z=self.z(cache)
     if not np.array_equal(z['ids'],self.ids) or z['prediction'].shape!=y.shape or not np.isfinite(z['prediction']).all():raise ValueError('Extended base cache differs')
     base=z['prediction']
    else:
     base=self.extended_base(m,source,c,worker,candidate,folders,old)
     save_npz(cache,ids=self.ids,prediction=base,nodes=self.nodes,levels=self.levels)
    # Preserve exactly the original point forecasts; only absent origins are appended.
    loc=np.array([self.locations[int(i)] for i in old['ids']])
    if not np.array_equal(base[loc],old['base__Unreconciled']):raise ValueError('Original predictions were modified')
    masks={'original':np.isin(self.ids,self.old_ids),'boundary':np.isin(self.ids,self.boundary),'subsequent':np.isin(self.ids,self.followup),'extension':~np.isin(self.ids,self.old_ids),'full':np.ones(len(self.ids),bool)}
    for condition in a.calibrations:
     for k,include in STRUCTURES.items():
      ix,p=self.matrices[(m,k,condition)];ss=self.s[ix];bi=np.flatnonzero(self.levels[ix]=='airport');bb=base[:,:,ix];reconciled=bb@p.T
      error=float(np.abs(reconciled-reconciled[:,:,bi]@ss.T).max())
      if error>1e-5:raise ValueError('Reconciliation incoherent')
      audits.append(dict(model=m,calibration=condition,structure=k,max_abs_coherence=error))
      dest=a.output/m/condition/k;dest.mkdir(parents=True,exist_ok=True)
      save_npz(dest/'forecasts.npz',ids=self.ids,node_indices=ix,nodes=self.nodes[ix],actuals_file=np.array('../../../actuals.npz'),base_file=np.array(f'../../../base/{m}/forecasts.npz'),**{'MinT-S':reconciled})
      save_npz(dest/'projection.npz',node_indices=ix,P=p)
      for method,q in [('Unreconciled',bb),('MinT-S',reconciled)]:
       for period,mask in masks.items():
        if not mask.any():continue
        for level in include:
         li=np.flatnonzero(self.levels[ix]==level)
         rows.append(dict(model=m,calibration=condition,structure=k,method=method,period=period,level=level,origins=int(mask.sum()),**metrics(y[mask][:,:,ix[li]],q[mask][:,:,li])))
        for local,j in zip(bi,self.bottom):airport_rows.append(dict(model=m,calibration=condition,structure=k,method=method,period=period,airport=self.nodes[j],**metrics(y[mask][:,:,j],q[mask][:,:,local])))
    pd.DataFrame(rows).to_csv(a.output/'level_metrics.csv',index=False);pd.DataFrame(airport_rows).to_csv(a.output/'airport_metrics.csv',index=False)
    print(f'[model {number}/{len(a.models)}] {m} complete',flush=True)
   pd.DataFrame(self.replays).to_csv(a.output/'reconstruction_audit.csv',index=False)
   dump(a.output/'model_preparation.json',dict(status='complete',models=preparation,cutoff='2021-12-31',weights_deleted=False))
   if a.stage=='prepare':
    print('Preparation/replay complete. No new-period performance calculated.');return
   levels=pd.DataFrame(rows);gains=[]
   for keys,g in levels[levels.level.isin(['airport','europe'])].groupby(['model','calibration','period','level']):
    base=g[(g.structure=='2')&(g.method=='Unreconciled')].wape_pct.iloc[0];v=g[g.method=='MinT-S'].set_index('structure').wape_pct
    for k in STRUCTURES:gains.append(dict(zip(['model','calibration','period','level'],keys),structure=k,base_wape_pct=base,mint_wape_pct=v[k],base_minus_mint_gain_pp=base-v[k],gain_2_minus_k_pp=v['2']-v[k]))
   gain=pd.DataFrame(gains);gain.to_csv(a.output/'gains.csv',index=False)
   contrast=gain.pivot(index=['model','calibration','period','structure'],columns='level',values='gain_2_minus_k_pp');contrast['A_pp']=contrast.europe-contrast.airport;contrast.to_csv(a.output/'A_contrast.csv')
   pd.DataFrame(audits).to_csv(a.output/'coherence_audit.csv',index=False)
   save_npz(a.output/'hierarchy.npz',nodes=self.nodes,levels=self.levels,summing_matrix=self.s,bottom_indices=self.bottom,dates=self.dates.values)
   pd.DataFrame(dict(origin_id=self.ids,first_target=self.dates[self.ids].strftime('%Y-%m-%d'),last_target=self.dates[self.ids+27].strftime('%Y-%m-%d'),segment=np.where(np.isin(self.ids,self.old_ids),'original',np.where(np.isin(self.ids,self.boundary),'boundary','subsequent')))).to_csv(a.output/'origins.csv',index=False)
   report=[f'# {len(a.models)}개 모형의 연속 평가기간 확장','',f'평가 종료 자료: {a.end}. 전체 {len(self.ids)}원점 = 기존 {len(self.old_ids)} + 경계 {len(self.boundary)} + 후속 {len(self.followup)}.',
    '기존 166개 Base 예측은 변경하지 않고 그대로 사용했다. ETS·XGBoost·Linear만 기존 설정으로 최종 모델을 재구성했고 다른 8개는 보존 모델/계수를 재사용했다.',
    '학습은 2021년 말까지, 보정행렬은 기존 2022년 주별/일별 조건 그대로 고정했다. 새 기간 실제값으로 설정·가중치·보정행렬을 선택하거나 갱신하지 않았다.',
    '기존 Test와 calibration은 재구성 검산용이다. 허용치 초과 시 중단하며 Test에 맞춘 재학습·설정 탐색은 하지 않는다.',
    '신경망 추론은 원래 calibration·Test·경계·후속 그룹을 분리했다. DLinear·OLinear 후속 22개는 기존 완료 예측을 재사용했다.',
    '', '```csv',gain[gain.period=='full'].to_csv(index=False).strip(),'```','',
    '후속 관측기간은 이미 두 모형에서 열람했다. 확장 결과 전체를 새로 확보한 독립 holdout이라고 표현하지 않는다.',
    '매핑·보정법 전부의 재실험이 아니다. Base와 구조별 MinT-S를 평가한다. 다른 보정법은 이 Base cache에서 후처리할 수 있다.',
    'seed별 파일은 새로 추론한 그룹에 저장했다. 원래 166개 전체의 seed 평균을 나눠 생성하지 않았으며, 192개 전체 seed 변동성은 별도로 계산하지 않았다.',
    '새 신뢰구간/유의성 검정과 무작위 계층 30회 반복은 수행하지 않았다. 기간 간 비교는 오차 합·실제값 합으로 계산하며 단순 평균하지 않는다.']
   (a.output/'results.md').write_text('\n'.join(report)+'\n')
   for name,h in self.inputs.items():
    if sha(Path(name))!=h:raise ValueError('Source changed during run: '+name)
   dump(a.output/'verification.json',dict(status='passed',original_predictions_preserved=True,full_grid_origins=len(self.ids),missing_boundary_origins=0,
    reconstructed_models=[m for m in a.models if m in NEW_MODELS],retained_models=[m for m in a.models if m not in NEW_MODELS],weights_deleted=False,new_calibration_estimation=False,independent_postrun_audit_required=True))
   artifacts={str(p.resolve()):sha(p) for p in a.output.rglob('*') if p.is_file() and p.name not in ['.run.lock','completion.json']}
   dump(a.output/'completion.json',dict(status='complete',finished_utc=datetime.now(timezone.utc).isoformat(),protocol=fingerprint,source_sha256=self.inputs,artifact_sha256=artifacts))
   print('Completed:',a.output,flush=True)

def parse(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',choices=['all','prepare','evaluate'],default='all')
 p.add_argument('--models',nargs='+',default=['all'])
 p.add_argument('--source',type=Path,default=ROOT/'outputs/prospective_atm_selected_12_combined')
 p.add_argument('--analysis',type=Path,default=ROOT/'outputs/atm_structure_events_selected_12_v2')
 p.add_argument('--reconstruction-cache',type=Path,default=ROOT/'outputs/atm_calibration_cache_20261116')
 p.add_argument('--model-dir',type=Path,default=ROOT/'outputs/atm_full_period_models_20261117')
 p.add_argument('--new-csv',type=Path,default=ROOT/'dataset/newest/airport_traffic_2026.csv')
 p.add_argument('--prior-subsequent',type=Path,default=ROOT/'outputs/atm_additional_period_2026AprSep_DO_v1')
 p.add_argument('--output',type=Path,default=ROOT/'outputs/atm_full_period_all11_2026Sep_v1')
 p.add_argument('--legacy-root',type=Path,default=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'));p.add_argument('--data-panel',type=Path)
 p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--end',default='2026-09-30')
 p.add_argument('--calibrations',nargs='+',choices=['weekly','daily'],default=['weekly','daily'])
 p.add_argument('--reconstruct-missing',action='store_true');p.add_argument('--dry-run',action='store_true')
 a=p.parse_args(argv)
 if a.models==['all']:a.models=EXECUTION_ORDER.copy()
 elif a.models==['missing']:a.models=[m for m in EXECUTION_ORDER if m in NEW_MODELS]
 elif a.models==['retained']:a.models=[m for m in EXECUTION_ORDER if m not in NEW_MODELS]
 if not a.models or len(set(a.models))!=len(a.models) or set(a.models)-set(MODELS):p.error('Invalid model list')
 if len(set(a.calibrations))!=len(a.calibrations):p.error('Duplicate calibration conditions')
 return a
if __name__=='__main__':FullPeriod(parse()).run()
