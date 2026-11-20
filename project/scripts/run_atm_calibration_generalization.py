#!/usr/bin/env python3
"""Extend weekly/daily calibration controls to 11 forecasters; no experiment runs on import."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import argparse
from contextlib import ExitStack
import fcntl,hashlib,json,sys
from pathlib import Path
import shutil
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from run_atm_feedback2 import Followup,MODELS,STRUCTURES,SAVED
from src.prospective_experiment import Experiment,CLASSICAL,STATISTICAL,arrays,scaler,training_ids,actuals
from src.seed_results import save_bundle,validate_bundle
from src.module.common import configure,legacy

CACHED=['ets_ana_weekly','xgboost','linear']
RETAINED=['dlinear','olinear']
MISSING=[m for m in MODELS if m not in CACHED+RETAINED]
COMPATIBLE_PREVIOUS_SHA='71206d0938e6b142223b993b401e4cba12763fb3a6f51cf3e76acc25ad95fb43'
PREVIOUS_OLINEAR_FIX_SHA='98c3ad05ed13e5d64b86e3bc3911e956241895dcf575f4218d8b1c9b4703050a'
OLINEAR_PARTITION='weekly_original_extra_daily_test_original_v1'
PARTITIONED_MODELS={'olinear','timemixer'}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def dump(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+'.tmp')
 temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(p)
def npz(p,**arrays):
 p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+'.tmp')
 with temp.open('wb') as f:np.savez_compressed(f,**arrays)
 temp.replace(p)
def compatible_previous(previous,current,partition=False):
 if previous.get('code_sha256') not in {COMPATIBLE_PREVIOUS_SHA,PREVIOUS_OLINEAR_FIX_SHA}:return False
 old={k:v for k,v in previous.items() if k!='code_sha256'}
 new={k:v for k,v in current.items() if k!='code_sha256'}
 if partition:
  if new.get('inference_partition')!=OLINEAR_PARTITION:return False
  if 'inference_partition' in old:
   if old['inference_partition']!=OLINEAR_PARTITION:return False
  else:new.pop('inference_partition')
 return old==new

def resume_protocol(path,current,partition=False,preserve_compatible=False):
 """Migrate only the diagnosed predecessor; preserve all old forecasts/weights."""
 if path.exists():
  old=json.loads(path.read_text())
  if old==current:return
  if not compatible_previous(old,current,partition):raise ValueError('Settings changed; use another output/cache directory')
  changed_partition=partition and old.get('inference_partition')!=current.get('inference_partition')
  if preserve_compatible and not changed_partition:return
  if changed_partition:
   folder=path.parent;archive=folder.parent/'legacy_combined_batches'/folder.name
   if archive.exists():raise ValueError('Previous batching cache archive already exists')
   archive.mkdir(parents=True)
   for child in list(folder.iterdir()):
    if child.name=='final_weights':continue
    child.rename(archive/child.name)
   dump(folder/'batching_migration.json',dict(reason='Preserve original calibration/Test inference groups; no tolerance or weights changed',
    archived_directory=str(archive.resolve()),previous_protocol=old,new_protocol=current))
  else:
   dump(path.parent/'protocol_before_batching_fix.json',old)
   dump(path.parent/'resume_migration.json',dict(reason='Compatible inference-only batching fix; existing other-model caches and final weights unchanged',previous_protocol=old,new_protocol=current))
 dump(path,current)

def predict_neural_partitioned(worker,candidate,values,dense,testids,weekly,weights,fit,folder,nodes,levels,model='olinear'):
 """Match original batch membership for calibration replay and Test replay."""
 ids=np.r_[dense,testids]
 if len(np.unique(ids))!=len(ids) or not np.isin(weekly,dense).all():raise ValueError('Invalid inference partitions')
 extra=dense[~np.isin(dense,weekly)];positions={int(v):i for i,v in enumerate(ids)}
 seeds=np.empty((len(worker.a.seeds),len(ids),28,values.shape[1]))
 for label,group in [('original_weekly',weekly),('extra_daily',extra),('original_test',testids)]:
  if not len(group):continue
  cache=folder/'inference_partitions'/(label+'_by_seed.npz');cache.parent.mkdir(parents=True,exist_ok=True)
  if not cache.exists():
   worker.predict_level(model,candidate,values,group,weights,fit,seed_cache=cache,seed_nodes=nodes,seed_levels=levels)
  validate_bundle(cache,group,worker.a.seeds)
  with np.load(cache) as z:
   if not np.array_equal(z['nodes'],nodes) or not np.array_equal(z['actual'],actuals(values,group)):raise ValueError('Partition cache metadata/actuals differs')
   ix=np.array([positions[int(v)] for v in group]);seeds[:,ix]=z['prediction_by_seed']
 return save_bundle(folder/'by_seed.npz',ids,worker.a.seeds,seeds,actuals(values,ids),nodes,levels)

def serializable(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,(list,tuple)):return [serializable(x) for x in v]
 if isinstance(v,dict):return {k:serializable(x) for k,x in v.items()}
 if v is None or isinstance(v,(str,int,float,bool)):return v
 raise TypeError(f'Unsupported state-space specification value: {type(v)}')
def compact_statistical(result,path,name,transform):
 """Preserve fitted parameters/specification, not bulky filtered history arrays."""
 record=dict(model=name,init_kwargs=serializable(result.model._get_init_kwds()),
  params=serializable(np.asarray(result.params)),param_names=list(result.param_names),
  transform=transform,fit_end='2021-12-31',state_replay='Re-filter the original 2016-2021 series; no optimization')
 dump(path,record);return record
def restore_statistical(record,training_values):
 from statsmodels.tsa.statespace.sarimax import SARIMAX
 from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
 cls=ExponentialSmoothing if record['model']=='ets_ana_weekly' else SARIMAX
 # Tuple/list constructor fields have identical statistical meaning here.
 model=cls(training_values,**record['init_kwargs'])
 if list(model.param_names)!=record['param_names']:raise ValueError('Compact statistical parameter order differs')
 return model.filter(np.asarray(record['params'],float))
def same_predictions(pred,ref):
 return dict(max_abs_movement_difference=float(np.abs(pred-ref).max()),
  mean_abs_movement_difference=float(np.abs(pred-ref).mean()),
  passed=bool(np.allclose(pred,ref,atol=.01,rtol=1e-6)),atol_movements=.01,rtol=1e-6)

def train_fixed_epochs(worker,name,candidate,values,folder,original):
 """Replay recorded final-training epochs once; no inner validation or setting selection."""
 import torch,random
 end=pd.Timestamp('2021-12-31');mean,scale=scaler(values,worker.dates,end)
 expected=json.loads((original/'fit.json').read_text())
 if not np.array_equal(mean,expected['mean']) or not np.array_equal(scale,expected['scale']):raise ValueError('Original training scaler differs')
 params=candidate.get('params',{});label=int(params.get('label_len',182));ids=training_ids(worker.dates,end,worker.a.train_stride)
 ar=arrays(values,worker.dates,ids,mean,scale,label)
 for seed in worker.a.seeds:
  path=folder/f'seed_{seed}.pt';meta=json.loads((original/f'seed_{seed}.json').read_text());epochs=int(meta['selected_epoch'])
  if path.exists():continue
  print(f'  [fixed final fit] {name} seed={seed} recorded_epochs={epochs}',flush=True)
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  net=worker.builder(name,values.shape[1],seed,params).to(worker.device)
  optimizer=torch.optim.Adam(net.parameters(),lr=float(candidate.get('learning_rate',1e-4)))
  rng=np.random.default_rng(seed)
  for ep in range(epochs):
   net.train();order=rng.permutation(len(ids))
   for start in range(0,len(order),worker.a.batch_size):
    batch=order[start:start+worker.a.batch_size];optimizer.zero_grad(set_to_none=True)
    pred=worker.neural_forward(net,ar,batch);target=torch.as_tensor(ar['Y'][batch],device=worker.device)
    loss=torch.nn.functional.mse_loss(pred,target)
    if not torch.isfinite(loss):raise ValueError('Nonfinite fixed-epoch training loss')
    loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
   if ep==0 or (ep+1)%10==0 or ep+1==epochs:print(f'    epoch {ep+1}/{epochs}',flush=True)
  temporary=path.with_suffix('.tmp');torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},temporary);temporary.replace(path)
  dump(folder/f'seed_{seed}.json',dict(selected_epoch=epochs,source=str(original/f'seed_{seed}.json'),new_setting_selection=False))
  del optimizer,net
 dump(folder/'fit.json',expected)
 return expected

class Generalization:
 def __init__(self,a):
  self.a=a;self.follow=Followup(SimpleNamespace(source=a.source,analysis=a.analysis,data_panel=a.data_panel,legacy_root=a.legacy_root,device=a.device))
  f=self.follow;self.values=f.raw();self.dates=f.dates;self.sources=f.sources
 def model_config(self,m):
  root=Path(json.loads((self.a.source/'protocol.json').read_text())['model_sources'][m])
  protocol=json.loads((root/'protocol.json').read_text());c=json.loads((root/'selection'/m/'selection.json').read_text())['candidate_index']
  for p in [root/'protocol.json',root/'selection'/m/'selection.json']+[Path(entry['path']) for entry in protocol['code'] if Path(entry['path']).exists()]:self.sources[str(p.resolve())]=sha(p)
  settings=protocol['settings'].copy();settings['legacy_root']=self.a.legacy_root
  worker=Experiment.__new__(Experiment);worker.a=SimpleNamespace(**settings);worker.device=self.a.device;worker.dates=self.dates;worker.factory=None
  return root,c,protocol['grid'][m][c],worker
 def saved(self,path):return self.follow.load(path)
 def source_checkpoint(self,root,m,c,level):return root/'models'/m/f'candidate_{c}/2021-12-31'/level
 def complete_checkpoint(self,folder,m,seeds):
  names=[f'node_{i}.joblib' for i in range(len(json.loads((folder/'fit.json').read_text())['mean']))] if m in STATISTICAL and (folder/'fit.json').exists() else [f'seed_{s}.joblib' if m in CLASSICAL else f'seed_{s}.pt' for s in seeds]
  return (folder/'fit.json').is_file() and all((folder/n).is_file() for n in names)
 def statistical_node_forecasts(self,worker,m,candidate,values,ids,folder):
  """One node at a time; retain compact final params and small forecast caches."""
  import joblib
  folder.mkdir(parents=True,exist_ok=True);cache=folder/'prediction.npz'
  if cache.exists():
   z=self.saved(cache)
   if not np.array_equal(z['ids'],ids):raise ValueError('Node cache origins differ')
   if not (folder/'final_parameters.json').is_file():raise ValueError('Numeric statistical cache is missing its preserved fitted parameters')
   if (folder/'temporary_fit').exists():shutil.rmtree(folder/'temporary_fit')
   return z['prediction']
  compact=folder/'final_parameters.json';temp=folder/'temporary_fit'
  train=values[(self.dates>='2016-01-01')&(self.dates<='2021-12-31'),0]
  if compact.exists():
   record=json.loads(compact.read_text());offset=record['transform']['offset'];unit=record['transform']['scale']
   result=restore_statistical(record,(train-offset)/unit)
  else:
   worker.fit_level(m,candidate,values,'2021-12-31',temp)
   result=joblib.load(temp/'node_0.joblib');diag=json.loads((temp/'node_0.json').read_text());transform=diag.get('transform',{'offset':0.,'scale':1.})
   offset=transform['offset'];unit=transform['scale']
   pending=folder/'final_parameters.pending.json'
   record=compact_statistical(result,pending,m,transform)
   replay=restore_statistical(record,(train-offset)/unit)
   if not np.allclose(result.forecast(28),replay.forecast(28),atol=1e-8,rtol=1e-9):raise ValueError('Compact state-space replay failed')
   dump(folder/'fit_diagnostics.json',diag);pending.replace(compact)
  pred=np.empty((len(ids),28,1));cursor=self.dates.get_loc(pd.Timestamp('2021-12-31'))+1
  for k,first in enumerate(ids):
   if first>cursor:result=result.append((values[cursor:first,0]-offset)/unit,refit=False)
   cursor=first;pred[k,:,0]=np.maximum(np.asarray(result.forecast(28))*unit+offset,0)
   if not np.isfinite(pred[k]).all():raise ValueError('Nonfinite statistical prediction')
  npz(cache,ids=ids,prediction=pred)
  # Only transient full results are removed; compact fitted parameters survive.
  if temp.exists():shutil.rmtree(temp)
  return pred
 def forecasts(self,m,root,c,candidate,worker,dense,testids):
  ids=np.r_[dense,testids];by_level=[];reconstructed=False;old_folder=root/'models'/m/f'candidate_{c}/2021-12-31'
  for level in ['europe','region','state','airport']:
   ix=np.flatnonzero(self.follow.levels==level);values=self.values[:,ix];original=old_folder/level
   folder=self.a.cache_dir/m/level;folder.mkdir(parents=True,exist_ok=True);cache=folder/'forecasts.npz'
   for p in original.glob('*.json'):self.sources[str(p.resolve())]=sha(p)
   settings=dict(model=m,level=level,candidate=candidate,ids=ids.tolist(),data_sha256=json.loads((self.a.source/'protocol.json').read_text())['data_sha256'],
    device=self.a.device,seeds=worker.a.seeds,training_end='2021-12-31',source_fit_json_sha256=sha(original/'fit.json'),code_sha256=sha(Path(__file__)))
   if m not in CLASSICAL|STATISTICAL:
    settings['recorded_epochs']={str(seed):json.loads((original/f'seed_{seed}.json').read_text())['selected_epoch'] for seed in worker.a.seeds}
   if m in PARTITIONED_MODELS:settings['inference_partition']=OLINEAR_PARTITION
   resume_protocol(folder/'protocol.json',settings,partition=m in PARTITIONED_MODELS,preserve_compatible=True)
   available=self.complete_checkpoint(original,m,worker.a.seeds)
   reconstructed|=not available
   print(f'[{m}] {level}: '+('reuse numeric cache' if cache.exists() else ('original checkpoint' if available else 'reconstruct final model once')),flush=True)
   if cache.exists():
    z=self.saved(cache)
    if not np.array_equal(z['ids'],ids) or z['prediction'].shape!=(len(ids),28,len(ix)) or not np.isfinite(z['prediction']).all():raise ValueError('Invalid numeric cache')
    if m not in STATISTICAL:validate_bundle(folder/'by_seed.npz',ids,worker.a.seeds)
    if m in STATISTICAL and not available:
     if not all((folder/f'node_{j:03}'/'final_parameters.json').is_file() for j in range(len(ix))):raise ValueError('Missing preserved statistical parameters')
    pred=z['prediction']
   elif not available and not self.a.reconstruct_missing:raise RuntimeError(f'{m}/{level}: final weights missing; explicitly pass --reconstruct-missing')
   elif m in STATISTICAL and not available:
    pred=np.empty((len(ids),28,len(ix)))
    for j in range(len(ix)):
     print(f'  {m}/{level} node {j+1}/{len(ix)}',flush=True)
     pred[:,:,j:j+1]=self.statistical_node_forecasts(worker,m,candidate,values[:,j:j+1],ids,folder/f'node_{j:03}')
    npz(cache,ids=ids,prediction=pred)
   else:
    weights=original if available else folder/'final_weights';weights.mkdir(parents=True,exist_ok=True)
    if available or self.complete_checkpoint(weights,m,worker.a.seeds):fit=json.loads((weights/'fit.json').read_text())
    elif m in CLASSICAL:fit=worker.fit_level(m,candidate,values,'2021-12-31',weights)
    else:fit=train_fixed_epochs(worker,m,candidate,values,weights,original)
    if m in PARTITIONED_MODELS:
     weekly,_,_,_=self.follow.calibration(m)
     pred=predict_neural_partitioned(worker,candidate,values,dense,testids,weekly,weights,fit,folder,self.follow.nodes[ix],self.follow.levels[ix],model=m)
    else:
     pred=worker.predict_level(m,candidate,values,ids,weights,fit,
       seed_cache=folder/'by_seed.npz' if m not in STATISTICAL else None,seed_nodes=self.follow.nodes[ix],seed_levels=self.follow.levels[ix])
    npz(cache,ids=ids,prediction=pred)
   # Bind cached forecasts and retained reconstructed weights/metadata to completion.
   for p in folder.rglob('*'):
    if p.is_file():self.sources[str(p.resolve())]=sha(p)
   if available:
    for p in original.rglob('*'):
     if p.is_file():self.sources[str(p.resolve())]=sha(p)
   by_level.append((ix,pred))
  full=np.empty((len(ids),28,len(self.follow.nodes)))
  for ix,p in by_level:full[:,:,ix]=p
  return full[:len(dense)],full[len(dense):],reconstructed
 def run(self):
  a=self.a;plan=[]
  for m in a.models:
   plan.append(dict(model=m,daily_source='existing dense cache' if m in CACHED else ('original checkpoints' if m in RETAINED else 'final-model reconstruction required'),reconstruction_required=m in MISSING))
  if a.dry_run:
   print(json.dumps(dict(models=plan,weekly_origins=48,daily_origins=330,calibration_year=2022,
     existing_dense=str(a.existing_dense),test='original saved 166 origins / 28 horizons',
     reconstruct_missing=a.reconstruct_missing,horizon_bands=a.horizon_bands,
     new_period_evaluated=False,experiment_executed=False),ensure_ascii=False,indent=2));return
  if not a.reconstruct_missing and set(a.models)&set(MISSING):
   absent=[m for m in a.models if m in MISSING and not all((a.cache_dir/m/l/'forecasts.npz').exists() for l in ['europe','region','state','airport'])]
   if absent:raise RuntimeError('Final-model reconstruction requires explicit --reconstruct-missing: '+', '.join(absent))
  a.output.mkdir(parents=True,exist_ok=True);a.cache_dir.mkdir(parents=True,exist_ok=True)
  with ExitStack() as locks:
   for root in sorted({a.output.resolve(),a.cache_dir.resolve()}):
    lock=locks.enter_context((root/'.run.lock').open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   protocol=dict(models=a.models,device=a.device,reconstruct_missing=a.reconstruct_missing,horizon_bands=a.horizon_bands,
    source=str(a.source.resolve()),analysis=str(a.analysis.resolve()),existing_dense=str(a.existing_dense.resolve()),existing_verification=str(a.existing_verification.resolve()),cache_dir=str(a.cache_dir.resolve()),
    code_sha256=sha(Path(__file__)),primary='original-weekly-h1 vs daily-h1',
    reconstruction_control='replay-weekly-h1 vs daily-h1; fixed original Test base, same calibration forecast set',
    evaluation_period='original Test only, not the 2026 Apr-Sep period',effect_sign='positive = WAPE2 - WAPE4 improvement')
   marker=a.output/'completion.json'
   if marker.exists():
    done=json.loads(marker.read_text())
    if done['protocol']!=protocol and not (compatible_previous(done['protocol'],protocol) and 'timemixer' not in a.models and (done['protocol']['code_sha256']==PREVIOUS_OLINEAR_FIX_SHA or 'olinear' not in a.models)):raise ValueError('Completed output settings differ')
    for key in ['source_sha256','artifact_sha256']:
     for p,h in done[key].items():
      if not Path(p).exists() or sha(Path(p))!=h:raise ValueError('Completed input/output changed: '+p)
    print('Skip completed:',a.output);return
   resume_protocol(a.output/'protocol.json',protocol)
   import torch
   torch.set_num_threads(2)
   if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
   metric_rows=[];audits=[];replay_rows=[]
   for count,m in enumerate(a.models,1):
    print(f'\n[model {count}/{len(a.models)}] {m}',flush=True)
    ci,cy,cp,cidx=self.follow.calibration(m);z=self.follow.base(m);dense=np.arange(ci[0],ci[-1]+1)
    if len(ci)!=48 or len(dense)!=330:raise ValueError('Original calibration calendar differs')
    if not ((self.dates[dense].year==2022).all() and (self.dates[dense+27].year==2022).all()):raise ValueError('Calibration outside 2022')
    if self.dates[dense[-1]+27]>=self.dates[z['ids'][0]]:raise ValueError('Calibration overlaps Test')
    root,c,candidate,worker=self.model_config(m)
    if m in CACHED:
     verification=json.loads(a.existing_verification.read_text())
     if verification['status'] not in ['passed','passed_with_findings'] or verification.get('failures'):raise ValueError('Existing dense independent verification not passed')
     self.sources[str(a.existing_verification.resolve())]=sha(a.existing_verification)
     daily=np.empty((len(dense),28,len(self.follow.nodes)))
     for level in ['europe','region','state','airport']:
      ix=np.flatnonzero(self.follow.levels==level);folder=a.existing_dense/'cache/dense'/m/level
      cache=self.saved(folder/'predictions.npz')
      checked_path=str((folder/'predictions.npz').resolve())
      if verification['source_sha256'].get(checked_path)!=sha(folder/'predictions.npz'):raise ValueError('Existing verified daily forecast cache changed')
      if not np.array_equal(cache['ids'],dense):raise ValueError('Existing dense cache dates differ')
      if m not in STATISTICAL:validate_bundle(folder/'by_seed.npz',dense,worker.a.seeds)
      daily[:,:,ix]=cache['prediction']
     tp=None;was_reconstructed=True;status='existing calibration cache; original reconstructed Test replay unavailable'
    else:
     daily,tp,was_reconstructed=self.forecasts(m,root,c,candidate,worker,dense,z['ids']);status='new prediction reconstruction' if was_reconstructed else 'retained original checkpoints'
    weekly_replay=daily[ci-dense[0]];comparison=same_predictions(weekly_replay,cp)
    testcheck=same_predictions(tp,z['base__Unreconciled']) if tp is not None else None
    for level in ['europe','region','state','airport']:
     ix=np.flatnonzero(self.follow.levels==level)
     replay_rows.append(dict(model=m,level=level,source=status,**same_predictions(weekly_replay[:,:,ix],cp[:,:,ix]),
      reconstructed_test_passed=testcheck['passed'] if testcheck else None,
      reconstructed_test_max_abs_difference=testcheck['max_abs_movement_difference'] if testcheck else None))
    pd.DataFrame(replay_rows).to_csv(a.output/'reconstruction_audit.csv',index=False)
    if not comparison['passed'] or (testcheck is not None and not testcheck['passed']):
     raise RuntimeError(f'{m}: original prediction replay exceeds predeclared tolerance; stopped without adapting to Test. See reconstruction_audit.csv. Reconstructed weights remain preserved.')
    dy=np.stack([self.values[i:i+28] for i in dense])
    conditions=[('original-weekly-h1',cy,cp),('replay-weekly-h1',cy,weekly_replay),('daily-h1',dy,daily)]
    if a.horizon_bands:conditions += [('original-weekly-bands',cy,cp),('replay-weekly-bands',cy,weekly_replay),('daily-bands',dy,daily)]
    for tag,actual,pred in conditions:
     r,t=self.follow.metrics(m,tag,actual,pred,z,z['base__Unreconciled'],self.follow.s,a.output);metric_rows+=r;audits+=t
    # Replay the original frozen MinT-S forecasts for all four structures.
    for k in STRUCTURES:
     with np.load(a.output/f'{m}_original-weekly-h1_{k}_common-h1_matrix.npz') as mat:
      ix=mat['node_indices'];p=mat['P'];computed=z['base__Unreconciled'][:,:,ix]@p.T
     saved=self.follow.pred(m,k,z)[:,:,ix]
     if not np.allclose(computed,saved,atol=1e-6,rtol=1e-9):raise ValueError('Original weekly result replay failed')
    pd.DataFrame(metric_rows).to_csv(a.output/'level_metrics.csv',index=False);pd.DataFrame(audits).to_csv(a.output/'estimation_audit.csv',index=False)
    print(f'[model {count}/{len(a.models)}] {m} complete',flush=True)
   df=pd.DataFrame(metric_rows);gains=[]
   for keys,g in df.groupby(['model','condition','lead','level']):
    v=g.set_index('structure').wape_pct;gains.append(dict(zip(['model','condition','lead','level'],keys),gain_2_minus_4_pp=v['2']-v['4']))
   gain=pd.DataFrame(gains);gain.to_csv(a.output/'hierarchy_gains.csv',index=False)
   contrast=gain.pivot(index=['model','condition','lead'],columns='level',values='gain_2_minus_4_pp');contrast['A_pp']=contrast.europe-contrast.airport;contrast.to_csv(a.output/'A_contrast.csv')
   impact=[]
   for (m,l),g in df[(df.lead=='common-h1')&df.level.isin(['airport','europe'])].groupby(['model','level']):
    v=g.pivot(index='structure',columns='condition',values='wape_pct')
    for k,row in v.iterrows():impact.append(dict(model=m,level=l,structure=k,
     original_weekly_wape=row['original-weekly-h1'],replay_weekly_wape=row['replay-weekly-h1'],daily_wape=row['daily-h1'],
     reconstructed_weekly_minus_original_pp=row['replay-weekly-h1']-row['original-weekly-h1'],
     daily_minus_original_pp=row['daily-h1']-row['original-weekly-h1'],daily_minus_replay_weekly_pp=row['daily-h1']-row['replay-weekly-h1']))
   pd.DataFrame(impact).to_csv(a.output/'calibration_frequency_effect.csv',index=False)
   for p,digest in self.sources.items():
    if sha(Path(p))!=digest:raise ValueError('Input changed during run: '+p)
   lines=['# 전체 모형 calibration sensitivity','',
    '원래 Test 기본예측을 고정한 보정 공분산 추정 설계의 민감도다. 추가 기간 평가는 수행하지 않았다.',
    'original-weekly-h1: 기존 48원점 예측 / replay-weekly-h1: 일별 예측 중 같은 48원점 / daily-h1: 같은 달력 범위 330원점.',
    '원점 수의 대조는 replay-weekly-h1과 daily-h1을 함께 확인한다. original 대 replay 차이는 모델 재구성 영향을 진단한다.',
    '재구성 주별·일별 행렬은 재구성 calibration을 사용하지만 Test는 원래 저장된 예측이다. 허용치 이내 재생이어도 원래 가중치 동일성을 입증한 것은 아니다.',
    '330개 일별 원점은 330개 독립 오차 벡터가 아니다. h=1을 28시차에 공통 적용하는 문제는 h1 비교만으로 해결되지 않는다.',
    'horizon-bands를 선택하면 같은 예측으로 구간별 행렬을 추가 계산한다. 추정 오차 행 수는 독립 표본 수와 다르다.',
    '효과 부호는 WAPE2−WAPE4로 양수가 개선이다. 피드백의 Δ(4;2)와 부호가 반대이므로 혼용하지 않는다.',
    '공분산 축소강도·조건수·분산하한·원점 수·오차 행 수·정합성 보존 오차는 estimation_audit.csv에 기록했다.',
    '', '```csv',contrast.reset_index().to_csv(index=False).strip(),'```']
   (a.output/'results.md').write_text('\n'.join(lines)+'\n')
   dump(a.output/'verification.json',dict(status='passed',original_weekly_replayed=True,predeclared_replay_tolerance=dict(atol=.01,rtol=1e-6),reconstructed_final_weights_preserved=True,
    statistical_params_preserved=True,original_model_files_deleted=False,additional_period_evaluated=False,independent_postrun_audit_required=True))
   artifacts={str(p.resolve()):sha(p) for p in a.output.iterdir() if p.is_file() and p.name not in ['.run.lock','completion.json']}
   dump(marker,dict(status='complete',protocol=protocol,source_sha256=self.sources,artifact_sha256=artifacts))
   print('Completed:',a.output,flush=True)

def parse(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--models',nargs='+',default=['all'],help='all, available (existing 3 + retained 2), remaining (8), or model names')
 p.add_argument('--source',type=Path,default=ROOT/'outputs/prospective_atm_selected_12_combined');p.add_argument('--analysis',type=Path,default=ROOT/'outputs/atm_structure_events_selected_12_v2')
 p.add_argument('--existing-dense',type=Path,default=ROOT/'outputs/atm_feedback2_dense_20261111')
 p.add_argument('--existing-verification',type=Path,default=ROOT/'outputs/atm_feedback2_verification_20261112/verification.json')
 p.add_argument('--output',type=Path,default=ROOT/'outputs/atm_calibration_all11_20261116')
 p.add_argument('--cache-dir',type=Path,default=ROOT/'outputs/atm_calibration_cache_20261116')
 p.add_argument('--legacy-root',type=Path,default=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'));p.add_argument('--data-panel',type=Path)
 p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--reconstruct-missing',action='store_true');p.add_argument('--horizon-bands',action='store_true');p.add_argument('--dry-run',action='store_true')
 a=p.parse_args(argv)
 choices={'all':MODELS,'available':[m for m in MODELS if m in CACHED+RETAINED],'remaining':[m for m in MODELS if m not in CACHED]}
 if len(a.models)==1 and a.models[0] in choices:a.models=list(choices[a.models[0]])
 if not a.models or len(set(a.models))!=len(a.models) or set(a.models)-set(MODELS):p.error('Invalid model names')
 return a
if __name__=='__main__':Generalization(parse()).run()
