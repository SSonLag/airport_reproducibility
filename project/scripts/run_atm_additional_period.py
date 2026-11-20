#!/usr/bin/env python3
"""Frozen DLinear/OLinear evaluation on the subsequent period. No fitting or weight deletion."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import argparse
from contextlib import ExitStack
from datetime import datetime,timezone
import fcntl,hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.prospective_experiment import Experiment,origins
from src.seed_results import validate_bundle,metric_tables

MODELS=['dlinear','olinear']
STRUCTURES={'2':['europe','airport'],'3-state':['europe','state','airport'],
            '3-region':['europe','region','airport'],'4':['europe','region','state','airport']}
FOLDERS=dict(zip(STRUCTURES,['2_airport_europe','3_airport_state_europe','3_airport_region_europe','4_full']))
LEADS=[('all',0,28),('1-7',0,7),('8-14',7,14),('15-21',14,21),('22-28',21,28)]

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for chunk in iter(lambda:stream.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
def write_json(p,obj):
 temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(p)
def save_npz(p,**arrays):
 temp=p.with_suffix(p.suffix+'.tmp')
 with temp.open('wb') as f:np.savez_compressed(f,**arrays)
 temp.replace(p)
def metrics(y,p):
 err=p-y;den=y.sum()
 if den<=0:raise ValueError('Nonpositive evaluation denominator')
 return dict(wape_pct=float(100*np.abs(err).sum()/den),mae=float(np.abs(err).mean()),
  rmse=float(np.sqrt(np.square(err).mean())),under_pct=float(100*np.maximum(-err,0).sum()/den),
  over_pct=float(100*np.maximum(err,0).sum()/den),negative_pct=float(100*(p<0).mean()))
def merge_panel(old,dates,nodes,levels,s,bottom,frame,start,end):
 """Preserve original history; require exact overlap and complete new airport data."""
 dates=pd.DatetimeIndex(dates);start=pd.Timestamp(start);end=pd.Timestamp(end)
 if start<=dates[-1]:raise ValueError('Evaluation start must follow the entire original raw period')
 if start>end:raise ValueError('Evaluation end before start')
 if old.shape!=(len(dates),len(nodes)) or not np.isfinite(old).all():raise ValueError('Invalid original panel')
 if not np.allclose(old,old[:,bottom]@s.T,atol=.05):raise ValueError('Original actual hierarchy incoherent')
 required={'FLT_DATE','APT_ICAO','FLT_TOT_1','FLT_DEP_1','FLT_ARR_1','STATE_NAME'}
 if not required<=set(frame):raise ValueError('New CSV lacks required columns')
 d=frame[frame.APT_ICAO.isin(nodes[bottom].astype(str))].copy()
 d['FLT_DATE']=pd.to_datetime(d.FLT_DATE,errors='raise')
 if d.duplicated(['FLT_DATE','APT_ICAO']).any():raise ValueError('Duplicate selected airport/date')
 numeric=d[['FLT_TOT_1','FLT_DEP_1','FLT_ARR_1']].apply(pd.to_numeric,errors='raise').to_numpy()
 if not np.isfinite(numeric).all() or (numeric<0).any():raise ValueError('Missing/negative/nonfinite movements')
 if not np.array_equal(numeric[:,0],numeric[:,1]+numeric[:,2]):raise ValueError('Movement total != departures + arrivals')
 wide=d.pivot(index='FLT_DATE',columns='APT_ICAO',values='FLT_TOT_1').reindex(columns=nodes[bottom].astype(str))
 overlap=dates.intersection(wide.index)
 if not len(overlap):raise ValueError('No overlap to validate source continuity')
 if not np.array_equal(wide.reindex(overlap).to_numpy(),old[dates.get_indexer(overlap)][:,bottom]):
  raise ValueError('Revised or missing historical overlap; do not silently replace frozen history')
 for node in nodes[bottom].astype(str):
  if d[d.APT_ICAO==node].STATE_NAME.nunique()!=1:raise ValueError('Country metadata changed within supplied file')
 extra=pd.date_range(dates[-1]+pd.Timedelta(days=1),end)
 x=wide.reindex(extra).to_numpy(dtype=float)
 if not np.isfinite(x).all():raise ValueError('Incomplete new airport/day panel or gap before evaluation')
 full=np.concatenate([old,x@s.T]);all_dates=dates.append(extra)
 ids=origins(all_dates,start,end)
 if not len(ids):raise ValueError('No complete 28-day evaluation window on original weekly grid')
 return full,all_dates,ids,dict(overlap_days=len(overlap),new_raw_days=len(extra),evaluation_days=int((end-start).days+1))

def parse(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--new-csv',type=Path,default=ROOT/'dataset/newest/airport_traffic_2026.csv')
 p.add_argument('--source',type=Path,default=ROOT/'outputs/prospective_2026-11-04')
 p.add_argument('--analysis',type=Path,default=ROOT/'outputs/atm_structure_events_selected_12_v2')
 p.add_argument('--legacy-root',type=Path,default=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'))
 p.add_argument('--data-panel',type=Path,help='Optional original portable panel, identical to recorded data hash')
 p.add_argument('--output',type=Path,default=ROOT/'outputs/atm_additional_period_2026AprSep_DO_v1')
 p.add_argument('--replay-report',type=Path,help='Passed full original Test replay on the requested device')
 p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
 p.add_argument('--start',default='2026-04-01');p.add_argument('--end',default='2026-09-30')
 p.add_argument('--dry-run',action='store_true')
 return p.parse_args(argv)

class Evaluation:
 def __init__(self,a):self.a=a;self.files={}
 def track(self,p):
  p=Path(p).resolve();self.files[str(p)]=sha(p);return p
 def json(self,p):return json.loads(self.track(p).read_text())
 def npz(self,p):
  with np.load(self.track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
 def prepare(self):
  a=self.a;self.protocol=self.json(a.source/'protocol.json');hz=self.npz(a.source/'hierarchy.npz')
  self.nodes=hz['nodes'].astype(str);self.levels=hz['levels'].astype(str);self.s=hz['summing_matrix'];self.bottom=hz['bottom_indices'];old_dates=pd.DatetimeIndex(hz['dates'])
  if a.data_panel:
   raw=self.npz(a.data_panel);old=raw['values'].astype(float)
   for key in ['nodes','levels','summing_matrix','bottom_indices','dates']:
    if not np.array_equal(raw[key],hz[key]):raise ValueError('Portable panel metadata differs: '+key)
  else:
   from src.module.common import configure,legacy
   configure(a.legacy_root);sup=legacy('supplement')
   raw=sup.load_original_hierarchy(SimpleNamespace(raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES))
   old=np.asarray(raw['all_values'],float)
   if not np.array_equal(pd.DatetimeIndex(raw['dates']),old_dates):raise ValueError('Original raw dates differ')
  rawhash=hashlib.sha256(old.tobytes()+old_dates.values.tobytes()+self.s.tobytes()+hz['nodes'].tobytes()+hz['levels'].tobytes()).hexdigest()
  if rawhash!=self.protocol['data_sha256']:raise ValueError('Original raw panel hash differs')
  frame=pd.read_csv(self.track(a.new_csv))
  self.values,self.dates,self.ids,self.panel_audit=merge_panel(old,old_dates,self.nodes,self.levels,self.s,self.bottom,frame,a.start,a.end)
  replay=a.replay_report or ROOT/f'outputs/atm_weight_reconstruction_feasibility_20261116/retained_checkpoint_replay_{a.device}.json'
  report=self.json(replay)
  if report['status']!='passed' or report.get('device')!=a.device or report.get('raw_data_sha256')!=rawhash:
   raise ValueError('Matching-device original Test replay must pass before new-period evaluation')
  for name,digest in report['checkpoint_inputs_sha256'].items():
   if sha(Path(name))!=digest:raise ValueError('Replayed checkpoint input changed: '+name)
  for name,digest in report['current_inference_code_sha256'].items():
   if sha(Path(name))!=digest:raise ValueError('Replayed inference code changed: '+name)
  required={(m,l) for m in MODELS for l in ['airport','state','region','europe']}
  checked={(r['model'],r['level']) for r in report['checks'] if r['passed'] and r['origins']==166 and r['horizon']==28}
  if required-checked:raise ValueError('Replay report does not cover both models/all levels')
  self.candidates={};self.matrices={};self.fits={}
  for m in MODELS:
   c=self.json(a.source/'selection'/m/'selection.json')['candidate_index'];self.candidates[m]=c
   for level in ['airport','state','region','europe']:
    folder=a.source/'models'/m/f'candidate_{c}/2021-12-31'/level
    fit=self.json(folder/'fit.json');self.fits[(m,level)]=fit
    if fit['fit_end']!='2021-12-31' or fit['seeds']!=self.protocol['settings']['seeds'] or fit['candidate']!=self.protocol['grid'][m][c]:raise ValueError('Frozen checkpoint metadata mismatch')
    for p in folder.rglob('*'):
     if p.is_file():self.track(p)
    for seed in fit['seeds']:
     if not (folder/f'seed_{seed}.pt').is_file():raise ValueError('Missing original seed checkpoint')
   for k,include in STRUCTURES.items():
    z=self.npz(a.analysis/m/FOLDERS[k]/'projections.npz');ix=np.flatnonzero(np.isin(self.levels,include))
    if not np.array_equal(ix,z['node_indices']):raise ValueError('Frozen projection node mismatch')
    p=z['MinT-S']
    if not np.allclose(p@self.s[ix],self.s[ix],atol=1e-6):raise ValueError('Invalid frozen projection')
    self.matrices[(m,k)]=(ix,p)
  for p in [Path(__file__),ROOT/'src/prospective_experiment.py',ROOT/'src/seed_results.py']:self.track(p)
  return dict(models=MODELS,device=a.device,first_target=str(self.dates[self.ids[0]].date()),
   last_first_target=str(self.dates[self.ids[-1]].date()),last_target=str(self.dates[self.ids[-1]+27].date()),
   origins=len(self.ids),horizon=28,original_panel_hash=rawhash,panel=self.panel_audit,
   train_end='2021-12-31',calibration_year=2022,calibration_origins=48,calibration_lead=1,
   structures=STRUCTURES,methods=['Unreconciled','MinT-S'],
   case_definition='DLinear improvement / OLinear deterioration relative to Base under original MinT-S setting; not assumed to persist',
   training_performed=False,weights_reestimated=False,projections_reestimated=False,weights_deleted=False,
   note='Subsequent-period frozen-model evaluation; no claim of predictions issued in real time',source_sha256=self.files.copy())
 def run(self):
  a=self.a;plan=self.prepare()
  if a.dry_run:
   preview={k:v for k,v in plan.items() if k!='source_sha256'}
   preview.update(input_files=len(plan['source_sha256']),experiment_executed=False)
   print(json.dumps(preview,ensure_ascii=False,indent=2));return
  a.output.mkdir(parents=True,exist_ok=True)
  with ExitStack() as locks:
   for path,mode in [(a.output/'.run.lock',fcntl.LOCK_EX),(a.source/'.run.lock',fcntl.LOCK_SH)]:
    lock=locks.enter_context(path.open('a'));fcntl.flock(lock,mode|fcntl.LOCK_NB)
   if (a.output/'completion.json').exists():
    done=self.json(a.output/'completion.json')
    if done['protocol']!=plan:raise ValueError('Completed run settings/inputs changed; use a new --output')
    for path,digest in done['artifact_sha256'].items():
     if not Path(path).is_file() or sha(Path(path))!=digest:raise ValueError('Completed artifact changed: '+path)
    print('Skip completed:',a.output);return
   snapshot=a.output/'protocol.json'
   if snapshot.exists() and json.loads(snapshot.read_text())!=plan:raise ValueError('Interrupted run settings differ; use a new --output')
   write_json(snapshot,plan)
   import torch
   torch.set_num_threads(1)
   if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in this terminal')
   worker=Experiment.__new__(Experiment);settings=self.protocol['settings'].copy();settings['legacy_root']=a.legacy_root
   worker.a=SimpleNamespace(**settings);worker.dates=self.dates;worker.device=a.device;worker.factory=None
   y=np.stack([self.values[i:i+28] for i in self.ids]);metric_rows=[];node_rows=[];seed_rows=[];seed_summaries=[];audit=[];predictions={}
   for m in MODELS:
    c=self.candidates[m];candidate=self.protocol['grid'][m][c];base_seed=[]
    for level in ['europe','region','state','airport']:
     print(f'[inference] {m} / {level} (frozen weights)',flush=True)
     ni=np.flatnonzero(self.levels==level);dest=a.output/'base'/m;dest.mkdir(parents=True,exist_ok=True);cache=dest/(level+'_by_seed.npz')
     if cache.exists():
      validate_bundle(cache,self.ids,settings['seeds'])
      with np.load(cache) as saved:
       if not np.array_equal(saved['nodes'],self.nodes[ni]) or not np.array_equal(saved['actual'],y[:,:,ni]):raise ValueError('Seed cache metadata/actuals differ')
     else:
      folder=a.source/'models'/m/f'candidate_{c}/2021-12-31'/level
      worker.predict_level(m,candidate,self.values[:,ni],self.ids,folder,self.fits[(m,level)],
       seed_cache=cache,seed_nodes=self.nodes[ni],seed_levels=self.levels[ni])
     with np.load(cache) as saved:base_seed.append((ni,saved['prediction_by_seed'].copy()))
    by_seed=np.empty((len(settings['seeds']),len(self.ids),28,len(self.nodes)))
    for ni,pred in base_seed:by_seed[:,:,:,ni]=pred
    base=by_seed.mean(0);predictions[m]={}
    for k in STRUCTURES:
     ix,p=self.matrices[(m,k)];ss=self.s[ix];bi=np.flatnonzero(self.levels[ix]=='airport')
     bb=base[:,:,ix];pred=bb@p.T;seed_pred=by_seed[:,:,:,ix]@p.T
     if not np.allclose(pred,seed_pred.mean(0),atol=1e-7,rtol=1e-8):raise ValueError('Seed reconciliation / ensemble mismatch')
     err=float(np.abs(pred-pred[:,:,bi]@ss.T).max())
     if err>1e-5:raise ValueError('Reconciled forecast incoherent')
     audit.append(dict(model=m,structure=k,coherence_max_abs=err))
     dest=a.output/m/k;dest.mkdir(parents=True,exist_ok=True)
     save_npz(dest/'forecasts.npz',ids=self.ids,actual=y[:,:,ix],nodes=self.nodes[ix],node_indices=ix,
      Unreconciled=bb,**{'MinT-S':pred})
     save_npz(dest/'seed_forecasts.npz',ids=self.ids,seeds=np.array(settings['seeds']),actual=y[:,:,ix],
      nodes=self.nodes[ix],levels=self.levels[ix],base_by_seed=by_seed[:,:,:,ix],mint_by_seed=seed_pred)
     for method,q,seeds in [('Unreconciled',bb,by_seed[:,:,:,ix]),('MinT-S',pred,seed_pred)]:
      frame,summary=metric_tables(y[:,:,ix],seeds,settings['seeds'],self.levels[ix],method)
      frame.insert(0,'structure',k);frame.insert(0,'model',m);summary.insert(0,'structure',k);summary.insert(0,'model',m)
      seed_rows.append(frame);seed_summaries.append(summary)
      for level in STRUCTURES[k]:
       li=np.flatnonzero(self.levels[ix]==level)
       for lead,lo,hi in LEADS:
        metric_rows.append(dict(model=m,structure=k,method=method,level=level,lead=lead,**metrics(y[:,lo:hi,ix[li]],q[:,lo:hi,li])))
      for local,j in zip(bi,self.bottom):node_rows.append(dict(model=m,structure=k,method=method,airport=self.nodes[j],**metrics(y[:,:,j],q[:,:,local])))
     predictions[m][k]=pred[:,:,bi]
   levels=pd.DataFrame(metric_rows);airports=pd.DataFrame(node_rows);gain_rows=[];persistence=[]
   for m in MODELS:
    for k in STRUCTURES:
     gains={};current_wapes={};two_wapes={}
     for level in ['airport','europe']:
      d=levels[(levels.model==m)&(levels.level==level)&(levels.lead=='all')]
      w=d[(d.method=='MinT-S')&(d.structure==k)].wape_pct.iloc[0]
      basew=d[(d.method=='Unreconciled')&(d.structure==k)].wape_pct.iloc[0]
      w2=d[(d.method=='MinT-S')&(d.structure=='2')].wape_pct.iloc[0]
      gains[level]=w2-w;current_wapes[level]=w;two_wapes[level]=w2
      gain_rows.append(dict(model=m,structure=k,level=level,base_wape_pct=basew,mint_wape_pct=w,
       base_minus_mint_gain_pp=basew-w,gain_2_minus_k_pp=w2-w))
     gap=current_wapes['airport']-current_wapes['europe']
     gap2=two_wapes['airport']-two_wapes['europe']
     if abs((gains['europe']-gains['airport'])-(gap-gap2))>1e-8:raise ValueError('A cancellation identity failed')
    old=self.npz(a.source/'test'/m/'forecasts.npz');old_y=old['actual'][:,:,self.bottom]
    oldpred={}
    for k in ['2','4']:
     z=self.npz(a.analysis/m/FOLDERS[k]/'forecasts.npz')
     if not np.array_equal(z['ids'],old['ids']):raise ValueError('Original comparison origins differ')
     oldpred[k]=z['MinT-S'][:,:,np.flatnonzero(self.levels[z['node_indices']]=='airport')]
    previous=100*(np.abs(oldpred['2']-old_y).sum((0,1))-np.abs(oldpred['4']-old_y).sum((0,1)))/old_y.sum((0,1))
    new=100*(np.abs(predictions[m]['2']-y[:,:,self.bottom]).sum((0,1))-np.abs(predictions[m]['4']-y[:,:,self.bottom]).sum((0,1)))/y[:,:,self.bottom].sum((0,1))
    for j,node in enumerate(self.nodes[self.bottom]):
     classify=lambda v:'improved' if v>1e-8 else ('worsened' if v< -1e-8 else 'tie')
     persistence.append(dict(model=m,airport=node,old_gain_2_minus_4_pp=previous[j],new_gain_2_minus_4_pp=new[j],
      old_class=classify(previous[j]),new_class=classify(new[j])))
   gain=pd.DataFrame(gain_rows);wide=gain.pivot(index=['model','structure'],columns='level',values='gain_2_minus_k_pp')
   wide['A_pp']=wide.europe-wide.airport
   frames={'level_metrics':levels,'airport_metrics':airports,'gains':gain,'A_contrast':wide.reset_index(),
    'airport_persistence':pd.DataFrame(persistence),'seed_metrics':pd.concat(seed_rows,ignore_index=True),
    'seed_summary':pd.concat(seed_summaries,ignore_index=True),'coherence_audit':pd.DataFrame(audit)}
   for name,frame in frames.items():frame.to_csv(a.output/(name+'.csv'),index=False)
   counts=frames['airport_persistence'].groupby(['model','old_class','new_class']).size().reset_index(name='airports')
   counts.to_csv(a.output/'airport_persistence_counts.csv',index=False)
   save_npz(a.output/'hierarchy.npz',nodes=self.nodes,levels=self.levels,summing_matrix=self.s,bottom_indices=self.bottom,dates=self.dates.values)
   report=['# 고정 모델의 추가 기간 평가','',f'{a.start}–{a.end}; {len(self.ids)}개 주별 시작점 × 28일.',
    'DLinear·OLinear의 기존 가중치와 2022년 보정행렬을 고정했다. 재학습·행렬 재추정·가중치 삭제는 수행하지 않았다.',
    '기존 기간의 Base 대비 보정 효과로 개선/악화 사례를 정했으며, 추가 기간의 방향을 가정하지 않는다.',
    '', '## 정확도와 개선량','', '```csv',gain.to_csv(index=False).strip(),'```','',
    '## 공항 개선의 지속성(2→4)','', '```csv',counts.to_csv(index=False).strip(),'```','',
    '이후 기간의 고정 모델 평가이며 당시 실시간 발행된 전망이라는 뜻은 아니다. 두 모형·반년 결과를 전체 모형·전체 계절로 일반화하지 않는다.',
    '예측창이 중첩되므로 22개 원점을 독립 표본으로 해석하지 않는다. bootstrap 구간·고수요일 분석은 이 실행 범위에 포함하지 않았다.']
   (a.output/'results.md').write_text('\n'.join(report)+'\n')
   for path,digest in self.files.items():
    if sha(Path(path))!=digest:raise ValueError('Input changed during evaluation: '+path)
   write_json(a.output/'verification.json',dict(status='passed',original_inputs_unchanged=True,coherence_checks=len(audit),
    seed_ensemble_checks=8,training_performed=False,weights_deleted=False,projections_reestimated=False))
   artifacts={str(p.resolve()):sha(p) for p in a.output.rglob('*') if p.is_file() and p.name not in ['.run.lock','completion.json']}
   write_json(a.output/'completion.json',dict(status='complete',finished_utc=datetime.now(timezone.utc).isoformat(),protocol=plan,
    source_sha256=self.files,artifact_sha256=artifacts))
   print('Completed:',a.output,flush=True)
if __name__=='__main__':Evaluation(parse()).run()
