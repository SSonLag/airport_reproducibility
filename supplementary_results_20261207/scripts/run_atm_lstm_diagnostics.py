#!/usr/bin/env python3
"""Appendix-sized LSTM diagnostics from saved forecasts; optional frozen train replay. Never trains."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import argparse,json,hashlib,fcntl,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
SEEDS=[2021,2022,2023]
BANDS=[('all',0,28),('1-7',0,7),('8-14',7,14),('15-21',14,21),('22-28',21,28)]

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def dump(path,data):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def contribution(y,lstm,reference):
 """Signed per-airport contribution (pp) sums to the global WAPE difference."""
 den=y.sum()
 if den<=0:raise ValueError('Nonpositive denominator')
 return 100*(np.abs(lstm-y)-np.abs(reference-y)).sum((0,1))/den

def aligned_seed_cache(records,ids,nodes,actual,seeds=SEEDS):
 """Merge only requested origins; cache metadata, actuals and ensemble are checked."""
 result=np.empty((len(seeds),len(ids),28,len(nodes)));count=np.zeros(len(ids),int);lookup={int(i):j for j,i in enumerate(ids)}
 for z in records:
  if not np.array_equal(z['seeds'],seeds) or not np.array_equal(z['nodes'].astype(str),nodes.astype(str)):raise ValueError('Seed/channel order differs')
  p=z['prediction_by_seed']
  if p.shape!=(len(seeds),len(z['ids']),28,len(nodes)) or not np.isfinite(p).all():raise ValueError('Seed cache shape/finite check')
  if not np.allclose(p.mean(0),z['prediction'],atol=1e-10,rtol=1e-10):raise ValueError('Seed cache ensemble mismatch')
  if len(np.unique(z['ids']))!=len(z['ids']):raise ValueError('Duplicate cached origins')
  for j,i in enumerate(z['ids']):
   if int(i) not in lookup:continue
   k=lookup[int(i)]
   if count[k]:raise ValueError('Overlapping seed cache coverage')
   if not np.allclose(z['actual'][j],actual[k],atol=1e-8,rtol=1e-10):raise ValueError('Cached actual alignment differs')
   result[:,k]=p[:,j];count[k]+=1
 if not np.all(count==1):raise ValueError('Missing seed origins')
 return result

class Diagnostic:
 def __init__(self,a):self.a=a;self.inputs={};self.expected={};self.checks=[]
 def track(self,path):
  p=Path(path).resolve();key=str(p)
  if key not in self.inputs:
   h=sha(p)
   if key in self.expected and h!=self.expected[key]:raise ValueError('Changed verified source: '+key)
   self.inputs[key]=h
  return p
 def j(self,p):return json.loads(self.track(p).read_text())
 def z(self,p):
  with np.load(self.track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
 def complete(self,root):
  d=self.j(root/'completion.json')
  if d['status']!='complete':raise ValueError('Incomplete source: '+str(root))
  self.expected.update({str(Path(p).resolve()):h for key in ['source_sha256','artifact_sha256'] for p,h in d.get(key,{}).items()});return d
 def prepare(self):
  print('Checking forecast dates, channels, seed caches and retained-fit metadata...',flush=True)
  a=self.a;self.complete(a.full);self.complete(a.periods);self.complete(a.calibration_phase)
  self.parent=self.j(a.original/'protocol.json');self.original_lstm=Path(self.parent['model_sources']['lstm']);self.protocol=self.j(self.original_lstm/'protocol.json')
  h=self.z(a.full/'hierarchy.npz');self.nodes=h['nodes'];self.levels=h['levels'];self.dates=pd.DatetimeIndex(h['dates']);self.bottom=h['bottom_indices'];self.total=np.flatnonzero(self.levels=='europe')
  y=self.z(a.full/'actuals.npz');self.y=y['actual'];self.ids=y['ids'];catalog=pd.read_csv(self.track(a.periods/'period_origins.csv'))
  if not np.array_equal(catalog.origin_id,self.ids):raise ValueError('Period origin order mismatch')
  first=pd.to_datetime(catalog.first_target);last=pd.to_datetime(catalog.last_target)
  if not np.array_equal(first.to_numpy(),self.dates[self.ids].to_numpy()) or not np.array_equal(last.to_numpy(),self.dates[self.ids+27].to_numpy()):raise ValueError('Target dates differ')
  self.masks={key:(catalog.period==key).to_numpy() for key in ['main_test','followup_2026']}
  if tuple(int(m.sum()) for m in self.masks.values())!=(153,35):raise ValueError('Unexpected period counts')
  self.base={}
  for model in ['lstm','ets_ana_weekly','dlinear']:
   z=self.z(a.full/'base'/model/'forecasts.npz')
   if not np.array_equal(z['ids'],self.ids) or not np.array_equal(z['nodes'],self.nodes) or not np.array_equal(z['levels'],self.levels):raise ValueError('Base metadata differs')
   self.base[model]=z['prediction']
   if z['prediction'].shape!=self.y.shape or not np.isfinite(z['prediction']).all():raise ValueError('Invalid Base values')
  self.by_seed={};audit=pd.read_csv(self.track(a.calibration_phase/'reconstruction_audit.csv'));audit=audit[audit.model=='lstm']
  if len(audit)!=4 or not audit.passed.all() or not audit.reconstructed_test_passed.fillna(False).all():raise ValueError('Prior frozen LSTM replay not verified')
  for level,ix in [('airport',self.bottom),('europe',self.total)]:
   records=[self.z(a.cache/'lstm'/level/'by_seed.npz')]+[self.z(a.full/'groups/lstm'/level/(tag+'.npz')) for tag in ['boundary','subsequent']]
   if any(not np.all(z['levels']==level) for z in records):raise ValueError('Cache level differs')
   p=aligned_seed_cache(records,self.ids,self.nodes[ix],self.y[:,:,ix]);self.by_seed[level]=p;delta=float(np.abs(p.mean(0)-self.base['lstm'][:,:,ix]).max())
   if not np.allclose(p.mean(0),self.base['lstm'][:,:,ix],atol=.01,rtol=1e-6):raise ValueError('Seed replay ensemble differs from original beyond frozen tolerance')
   original=self.j(self.original_lstm/'models/lstm/candidate_0/2021-12-31'/level/'fit.json');fit=self.j(a.cache/'lstm'/level/'final_weights/fit.json')
   for key in ['fit_end','candidate','seeds','mean','scale']:
    if fit[key]!=original[key]:raise ValueError('Frozen fit metadata changed')
   mean=np.asarray(fit['mean']);scale=np.asarray(fit['scale'])
   if fit['fit_end']!='2021-12-31' or fit['seeds']!=SEEDS or len(mean)!=len(ix) or not np.isfinite(scale).all() or (scale<=0).any():raise ValueError('Invalid fitted scaling metadata')
   if not np.allclose((self.y[:,:,ix]-mean)/scale*scale+mean,self.y[:,:,ix],atol=1e-8,rtol=1e-10):raise ValueError('Scale roundtrip failed')
   self.checks.append(dict(level=level,check='date_channel_actual_seed_mean_fit_metadata_and_scale_roundtrip',passed=True,max_abs_ensemble_difference=delta,scope='saved forecast and prior checkpoint replay audit; not fresh inference'))
 def training_records(self,out):
  rows=[];summary=[]
  for level in ['airport','europe','state','region']:
   for seed in SEEDS:
    path=self.original_lstm/'models/lstm/candidate_0/2021-12-31'/level/f'seed_{seed}.json';d=self.j(path);history=d['history']
    summary.append(dict(level=level,seed=seed,selected_epoch=d['selected_epoch'],recorded_epochs=len(history),best_inner_wape_pct=min(x['validation_wape_pct'] for x in history),inner_train_end=d['inner_train_end'],inner_validation_end=d['inner_validation_end'],train_loss_available=False))
    for row in history:rows.append(dict(level=level,seed=seed,**row))
  pd.DataFrame(rows).to_csv(out/'validation_history.csv',index=False);pd.DataFrame(summary).to_csv(out/'epoch_selection.csv',index=False)
 def diagnose(self,out):
  self.prepare();self.training_records(out);seed_rows=[];airports=[];bands=[];contributions=[];brief=[]
  for period,mask in self.masks.items():
   print(f'Diagnostics: {period}, origins={int(mask.sum())}',flush=True)
   for level,ix in [('airport',self.bottom),('europe',self.total)]:
    y=self.y[mask][:,:,ix];den=y.sum()
    for name,p in [(str(seed),self.by_seed[level][j,mask]) for j,seed in enumerate(SEEDS)]+[('ensemble',self.base['lstm'][mask][:,:,ix])]:
     for label,lo,hi in BANDS:
      a=y[:,lo:hi];q=p[:,lo:hi];e=q-a
      seed_rows.append(dict(period=period,level=level,seed=name,lead_band=label,origins=int(mask.sum()),wape_pct=100*np.abs(e).sum()/a.sum(),bias_pct=100*e.sum()/a.sum(),mae=np.abs(e).mean()))
    for model,p in self.base.items():
     for label,lo,hi in BANDS:
      a=y[:,lo:hi];q=p[mask,lo:hi][:,:,ix];e=q-a
      bands.append(dict(period=period,level=level,model=model,lead_band=label,wape_pct=100*np.abs(e).sum()/a.sum(),bias_pct=100*e.sum()/a.sum(),absolute_error_sum=np.abs(e).sum(),actual_sum=a.sum()))
    for ref in ['ets_ana_weekly','dlinear']:
     lstm=self.base['lstm'][mask][:,:,ix];reference=self.base[ref][mask][:,:,ix]
     excess=100*(np.abs(lstm-y).sum()-np.abs(reference-y).sum())/den
     if level=='airport':
      for seed,p in [('ensemble',lstm)]+[(str(seed),self.by_seed[level][j,mask]) for j,seed in enumerate(SEEDS)]:
       value=contribution(y,p,reference)
       if not np.isclose(value.sum(),100*(np.abs(p-y).sum()-np.abs(reference-y).sum())/den,atol=1e-9):raise ValueError('Airport excess contribution identity failed')
       for j,node in enumerate(self.nodes[ix]):
        e=p[:,:,j]-y[:,:,j];denj=y[:,:,j].sum()
        airports.append(dict(period=period,seed=seed,reference=ref,airport=node,actual_sum=denj,lstm_absolute_error=np.abs(e).sum(),reference_absolute_error=np.abs(reference[:,:,j]-y[:,:,j]).sum(),excess_absolute_error=np.abs(e).sum()-np.abs(reference[:,:,j]-y[:,:,j]).sum(),contribution_pp=value[j],lstm_wape_pct=100*np.abs(e).sum()/denj,reference_wape_pct=100*np.abs(reference[:,:,j]-y[:,:,j]).sum()/denj,lstm_bias_pct=100*e.sum()/denj))
     brief.append(dict(period=period,level=level,reference=ref,ensemble_excess_wape_pp=excess))
  pd.DataFrame(seed_rows).to_csv(out/'seed_accuracy.csv',index=False);pd.DataFrame(airports).to_csv(out/'airport_excess_contribution.csv',index=False);pd.DataFrame(bands).to_csv(out/'lead_band_accuracy.csv',index=False);pd.DataFrame(brief).to_csv(out/'ensemble_gap.csv',index=False)
  pd.DataFrame(self.checks).to_csv(out/'alignment_checks.csv',index=False)
  a=pd.DataFrame(airports);selection=a[(a.period=='main_test')&(a.seed=='ensemble')&(a.reference=='ets_ana_weekly')].nlargest(10,'contribution_pp').airport.tolist()
  dump(out/'figure_specification_ko.json',dict(selection='주 Test에서 ETS 대비 LSTM 초과 절대오차 기여 상위 10개 공항. 나머지 공항 합도 함께 표시하여 전체 격차 보존.',airports=selection,contribution='100*(공항별 LSTM 절대오차 합-기준모형 절대오차 합)/(71개 공항 전체 실제값 합), 단위 %p',lead='동일 원점·대상일을 1–7·8–14·15–21·22–28일로 나눠 WAPE 계산',seed_lines='개별 seed 3개를 가는 선으로 표시. 신뢰구간 아님.',scope='이미 열람한 Test에 대한 사후 진단. 그림만으로 LSTM 구조·학습률을 원인으로 확정하지 않음.'))
  print('Building appendix diagnostic figure...',flush=True)
  self.figure(out,a,pd.DataFrame(bands),pd.DataFrame(seed_rows),selection)
  dump(out/'next_step_ko.json',dict(retraining_started=False,contrast_selected=None,policy='현재 파일은 현상 진단만 수행. 이 결과와 선택적 학습구간 재추론을 검토한 뒤 대조 설정 한 개만 별도 확정.',not_included=['학습률·입력길이·hidden size 동시 탐색','Test 성능을 이용한 설정 선택','기본예측 부진과 Minimal→Full 보정 효과의 원인 혼합'],train_loss_note='기존 기록은 검증 WAPE 이력만 포함하므로 과적합·학습 부족을 epoch 숫자만으로 판단하지 않음.'))
 def figure(self,out,airports,bands,seeds,selection):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig,(left,right)=plt.subplots(1,2,figsize=(12,4.8));labels=selection+['Other airports'];positions=np.arange(len(labels));width=.38
  for offset,ref,label in [(-width/2,'ets_ana_weekly','LSTM − ETS'),(width/2,'dlinear','LSTM − DLinear')]:
   d=airports[(airports.period=='main_test')&(airports.seed=='ensemble')&(airports.reference==ref)].set_index('airport');v=d.loc[selection,'contribution_pp'].tolist()+[d.loc[~d.index.isin(selection),'contribution_pp'].sum()];left.barh(positions+offset,v,height=width,label=label)
  left.set_yticks(positions,labels);left.invert_yaxis();left.axvline(0,color='black',lw=.7);left.set_xlabel('Contribution to WAPE gap (pp)');left.set_title('(a) Airport contributions');left.legend(fontsize=8)
  labels=[x[0] for x in BANDS[1:]]
  for seed in SEEDS:
   d=seeds[(seeds.period=='main_test')&(seeds.level=='airport')&(seeds.seed==str(seed))].set_index('lead_band');right.plot(labels,d.loc[labels,'wape_pct'],color='tab:blue',alpha=.35,lw=.9,label='LSTM individual seeds' if seed==SEEDS[0] else None)
  for m,label,color in [('lstm','LSTM ensemble','tab:blue'),('ets_ana_weekly','ETS','tab:orange'),('dlinear','DLinear','tab:green')]:
   d=bands[(bands.period=='main_test')&(bands.level=='airport')&(bands.model==m)].set_index('lead_band');right.plot(labels,d.loc[labels,'wape_pct'],marker='o',label=label,color=color)
  right.set(xlabel='Forecast lead (days)',ylabel='WAPE (%)',title='(b) Lead-band accuracy');right.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'lstm_diagnostic.png',dpi=200);fig.savefig(out/'lstm_diagnostic.pdf');plt.close(fig)
 def train_replay(self,out):
  self.prepare()
  from types import SimpleNamespace
  from src.module.common import configure,legacy
  from src.prospective_experiment import training_ids,arrays,scaler
  from src.module.lstm import Forecaster
  import torch
  torch.set_num_threads(2)
  if self.a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
  configure(self.a.legacy_root);sup=legacy('supplement');h=sup.load_original_hierarchy(SimpleNamespace(raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES));values=np.asarray(h['all_values'],float);dates=pd.DatetimeIndex(h['dates'])
  if not np.array_equal(np.asarray(h['airports']).astype(str),self.nodes[self.bottom].astype(str)) or not np.array_equal(dates,self.dates[:len(dates)]):raise ValueError('Original raw metadata differs')
  digest=hashlib.sha256(values.tobytes()+dates.values.tobytes()+self.z(self.a.original/'hierarchy.npz')['summing_matrix'].tobytes()+self.nodes.tobytes()+self.levels.tobytes()).hexdigest()
  if digest!=self.parent['data_sha256']:raise ValueError('Raw panel hash changed')
  ix=self.bottom;v=values[:,ix];folder=self.a.cache/'lstm/airport/final_weights';fit=self.j(folder/'fit.json');mean,scale=scaler(v,dates,'2021-12-31')
  if not np.array_equal(mean,fit['mean']) or not np.array_equal(scale,fit['scale']):raise ValueError('Training scaler differs')
  ids=training_ids(dates,pd.Timestamp('2021-12-31'),self.protocol['settings']['train_stride']);ar=arrays(v,dates,ids,mean,scale);target=np.stack([v[i:i+28] for i in ids]);rows=[];allpred=[]
  for seed in SEEDS:
   print(f'Frozen train replay: airport seed={seed}, origins={len(ids)}',flush=True);net=Forecaster().build(len(ix)).to(self.a.device);net.load_state_dict(torch.load(self.track(folder/f'seed_{seed}.pt'),map_location=self.a.device,weights_only=True));net.eval();pred=[]
   with torch.inference_mode():
    for start in range(0,len(ids),self.a.batch_size):pred.append(net(torch.as_tensor(ar['X'][start:start+self.a.batch_size],device=self.a.device)).cpu().numpy())
   normalized=np.concatenate(pred);q=normalized*scale+mean;allpred.append(q)
   rows.append(dict(seed=str(seed),scope='in-sample final model fitted through 2021; not generalization performance',origins=len(ids),wape_pct=100*np.abs(q-target).sum()/target.sum(),normalized_mse=float(np.square(normalized-ar['Y']).mean())))
   del net
  ensemble=np.mean(allpred,axis=0);rows.append(dict(seed='ensemble',scope='in-sample final model fitted through 2021; not generalization performance',origins=len(ids),wape_pct=100*np.abs(ensemble-target).sum()/target.sum(),normalized_mse=float(np.square((ensemble-mean)/scale-ar['Y']).mean())));pd.DataFrame(rows).to_csv(out/'train_replay_metrics.csv',index=False)
  dump(out/'scope_ko.json',dict(model='LSTM airport only',training=False,inference_only=True,dates_end='2021-12-31',description='최종 모델을 자신의 학습 구간에 재추론. 학습 당시 epoch별 loss를 복원하는 것이 아니며 일반화 성능도 아니다. 이 결과로 총계 모델의 원인을 설명하지 않음.',new_weights_saved=False))

def parse(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['diagnose','train-replay'],default='diagnose');p.add_argument('--output',type=Path,default=ROOT/'outputs/atm_lstm_diagnostics_20261130');p.add_argument('--full',type=Path,default=ROOT/'outputs/atm_full_period_all11_2026Sep_v1');p.add_argument('--periods',type=Path,default=ROOT/'outputs/atm_test2023_2025_followup2026_20261123_all11');p.add_argument('--original',type=Path,default=ROOT/'outputs/prospective_atm_selected_12_combined');p.add_argument('--cache',type=Path,default=ROOT/'outputs/atm_calibration_cache_20261116');p.add_argument('--calibration-phase',type=Path,default=ROOT/'outputs/atm_calibration_phase1_8models_20261116');p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--batch-size',type=int,default=32);p.add_argument('--legacy-root',type=Path,default=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'));p.add_argument('--dry-run',action='store_true');a=p.parse_args(argv)
 if a.batch_size<1:p.error('batch size must be positive')
 return a

def main():
 a=parse();signature={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items() if k!='dry_run'};signature['script_sha256']=sha(Path(__file__));r=Diagnostic(a)
 if a.dry_run:
  r.prepare();print(json.dumps(dict(**signature,source_files_checked=len(r.inputs),forecaster_training=False,inference_executed=False),ensure_ascii=False,indent=2));return
 out=a.output/a.stage;out.mkdir(parents=True,exist_ok=True)
 with (out/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);snap=out/'protocol.json';marker=out/'completion.json'
  if snap.exists() and json.loads(snap.read_text())!=signature:raise ValueError('Settings changed; use a new --output')
  if marker.exists():
   d=json.loads(marker.read_text())
   for p,h in {**d['source_sha256'],**d['artifact_sha256']}.items():
    if sha(Path(p))!=h:raise ValueError('Completed data changed: '+p)
   print('Skip completed:',out);return
  dump(snap,signature)
  if a.stage=='diagnose':r.diagnose(out)
  else:r.train_replay(out)
  for p,h in r.inputs.items():
   if sha(Path(p))!=h:raise ValueError('Source changed during diagnostics: '+p)
  artifacts={str(p.resolve()):sha(p) for p in out.glob('*') if p.is_file() and p.name not in ['completion.json','.run.lock']};dump(marker,dict(status='complete',source_sha256=r.inputs,artifact_sha256=artifacts,forecaster_training=False));print('Completed:',out,flush=True)
if __name__=='__main__':main()
