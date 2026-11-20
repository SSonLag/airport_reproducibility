#!/usr/bin/env python3
"""Independent saved-array audit and subsequent-period analysis. No model inference or fitting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
MODELS=['dlinear','olinear'];LABELS={'dlinear':'DLinear','olinear':'OLinear'}
STRUCTURES={'2':'2_airport_europe','3-state':'3_airport_state_europe','3-region':'3_airport_region_europe','4':'4_full'}
LEADS=[('all',0,28),('1-7',0,7),('8-14',7,14),('15-21',14,21),('22-28',21,28)]
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def metric(y,p):
 e=p-y;den=np.sum(y)
 return dict(wape_pct=float(100*np.sum(np.abs(e))/den),mae=float(np.mean(np.abs(e))),rmse=float(np.sqrt(np.mean(e*e))),
  under_pct=float(100*np.maximum(-e,0).sum()/den),over_pct=float(100*np.maximum(e,0).sum()/den),negative_pct=float(100*np.mean(p<0)))
class Analysis:
 def __init__(self,a):self.a=a;self.inputs={};self.checks=[]
 def track(self,p):
  p=Path(p).resolve();self.inputs[str(p)]=sha(p);return p
 def j(self,p):return json.loads(self.track(p).read_text())
 def csv(self,p):return pd.read_csv(self.track(p))
 def npz(self,p):
  with np.load(self.track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
 def check(self,name,ok,detail=''):self.checks.append(dict(check=name,passed=bool(ok),detail=detail))
 def close(self,name,x,y,atol=1e-7,rtol=1e-9):
  x,y=np.asarray(x),np.asarray(y);same=x.shape==y.shape
  self.check(name,same and np.allclose(x,y,atol=atol,rtol=rtol),f'max_abs={float(np.max(np.abs(x-y))) if same and x.size else 0.:.12g}')
 def compare(self,name,expected,actual,keys):
  x=expected.set_index(keys).sort_index();y=actual.set_index(keys).sort_index()
  self.check(name+':keys',x.index.equals(y.index))
  if not x.index.equals(y.index):return
  for col in x.columns:
   if pd.api.types.is_numeric_dtype(x[col]):self.close(name+':'+col,x[col].to_numpy(),y[col].to_numpy())
 def run(self):
  a=self.a;done=self.j(a.run/'completion.json');self.check('normal_completion',done['status']=='complete')
  for kind in ['source_sha256','artifact_sha256']:
   for path,digest in done[kind].items():self.check(kind+':'+path,Path(path).exists() and sha(Path(path))==digest)
  proto=done['protocol'];h=self.npz(a.run/'hierarchy.npz');dates=pd.DatetimeIndex(h['dates']);nodes=h['nodes'];levels=h['levels'];bottom=h['bottom_indices'];s=h['summing_matrix']
  raw=self.csv(Path(next(p for p in proto['source_sha256'] if p.endswith('airport_traffic_2026.csv'))))
  raw.FLT_DATE=pd.to_datetime(raw.FLT_DATE)
  wide=raw[raw.APT_ICAO.isin(nodes[bottom])].pivot(index='FLT_DATE',columns='APT_ICAO',values='FLT_TOT_1').reindex(columns=nodes[bottom])
  level_rows=[];airport_rows=[];seed_rows=[];seed_summaries=[];gains=[];persistence=[];season=[];thresholds=[];audits=[]
  for model in MODELS:
   print('Verify additional period:',model,flush=True)
   cache={}
   for level in ['europe','region','state','airport']:
    z=self.npz(a.run/'base'/model/(level+'_by_seed.npz'));cache[level]=z
    self.check('seed_ids:'+model+':'+level,np.array_equal(z['seeds'],[2021,2022,2023]))
    self.close('raw_cache_actual:'+model+':'+level,z['actual'],np.stack([wide.reindex(dates[i:i+28]).to_numpy()@s[np.flatnonzero(levels==level)].T for i in z['ids']]))
    self.close('cache_mean:'+model+':'+level,z['prediction'],z['prediction_by_seed'].mean(0))
   ids=cache['airport']['ids'];ids_dates=dates[ids];last=dates[ids+27]
   self.check('22_full_windows:'+model,len(ids)==22 and (ids_dates>=pd.Timestamp('2026-04-01')).all() and (last<=pd.Timestamp('2026-09-30')).all())
   self.check('weekly_grid:'+model,((ids_dates-pd.Timestamp('2018-01-01')).days%7==0).all())
   base=np.empty((3,len(ids),28,len(nodes)))
   for level,z in cache.items():
    self.check('common_ids:'+model+':'+level,np.array_equal(ids,z['ids']))
    base[:,:,:,np.flatnonzero(levels==level)]=z['prediction_by_seed']
   y=np.stack([wide.reindex(dates[i:i+28]).to_numpy()@s.T for i in ids]);new_p={}
   for k,folder in STRUCTURES.items():
    z=self.npz(a.run/model/k/'forecasts.npz');seed=self.npz(a.run/model/k/'seed_forecasts.npz');mat=self.npz(a.analysis/model/folder/'projections.npz');ix=mat['node_indices'];p=mat['MinT-S'];ss=s[ix]
    self.check('node_order:'+model+':'+k,np.array_equal(z['node_indices'],ix))
    self.close('saved_actual:'+model+':'+k,z['actual'],y[:,:,ix])
    self.close('frozen_base:'+model+':'+k,z['Unreconciled'],base.mean(0)[:,:,ix])
    recalculated=np.einsum('sohj,ij->sohi',base[:,:,:,ix],p)
    self.close('seed_projection:'+model+':'+k,seed['mint_by_seed'],recalculated)
    self.close('ensemble_projection:'+model+':'+k,z['MinT-S'],recalculated.mean(0))
    self.close('seed_base:'+model+':'+k,seed['base_by_seed'],base[:,:,:,ix])
    bi=np.flatnonzero(levels[ix]=='airport');ti=np.flatnonzero(levels[ix]=='europe')
    self.close('coherence:'+model+':'+k,z['MinT-S'],z['MinT-S'][:,:,bi]@ss.T,atol=1e-5)
    new_p[k]=z['MinT-S'][:,:,bi]
    audits.append(dict(model=model,structure=k,C_pp=metric(y[:,:,bottom],z['MinT-S'][:,:,bi])['wape_pct']-metric(y[:,:,np.flatnonzero(levels=='europe')],z['MinT-S'][:,:,ti])['wape_pct']))
    for method,q,seedpred in [('Unreconciled',z['Unreconciled'],base[:,:,:,ix]),('MinT-S',z['MinT-S'],recalculated)]:
     for level in pd.unique(levels[ix]):
      li=np.flatnonzero(levels[ix]==level)
      for label,lo,hi in LEADS:
       actual=y[:,lo:hi,ix[li]]
       level_rows.append(dict(model=model,structure=k,method=method,level=level,lead=label,**metric(actual,q[:,lo:hi,li])))
       per_seed=[]
       for n,seedid in enumerate([2021,2022,2023]):
        r=metric(actual,seedpred[n][:,lo:hi,li]);per_seed.append(r['wape_pct'])
        seed_rows.append(dict(model=model,structure=k,method=method,seed=str(seedid),level=level,lead=label,wape_pct=r['wape_pct'],mae=r['mae']))
       ensemble=metric(actual,q[:,lo:hi,li])
       seed_rows.append(dict(model=model,structure=k,method=method,seed='ensemble',level=level,lead=label,wape_pct=ensemble['wape_pct'],mae=ensemble['mae']))
       seed_summaries.append(dict(model=model,structure=k,method=method,level=level,lead=label,seed_count=3,
        seed_wape_mean_pct=np.mean(per_seed),seed_wape_std_pp=np.std(per_seed,ddof=1),ensemble_wape_pct=ensemble['wape_pct']))
     for local,j in zip(bi,bottom):airport_rows.append(dict(model=model,structure=k,method=method,airport=nodes[j],**metric(y[:,:,j],q[:,:,local])))
   original=self.npz(a.source/'test'/model/'forecasts.npz');oy=original['actual'];oids=original['ids'];op={}
   for k,folder in STRUCTURES.items():
    old=self.npz(a.analysis/model/folder/'forecasts.npz');self.check('original_ids:'+model+':'+k,np.array_equal(old['ids'],oids));ix=old['node_indices'];op[k]=old
    masks=[('original_full',np.ones(len(oids),bool))]
    for year in [2023,2024,2025]:
     first=dates[oids];end=dates[oids+27]
     masks.append((f'{year}_AprSep',(first>=pd.Timestamp(year,4,1))&(end<=pd.Timestamp(year,9,30))))
    masks.append(('2023_2025_AprSep',((dates[oids].month>=4)&(dates[oids+27].month<=9)&(dates[oids].year==dates[oids+27].year)&(dates[oids].year<=2025))))
    for label,mask in masks:
     for level in ['airport','europe']:
      li=np.flatnonzero(levels[ix]==level);yy=oy[mask][:,:,ix[li]]
      for method,pp in [('Unreconciled',original['base__Unreconciled'][:,:,ix]),('MinT-S',old['MinT-S'])]:
       season.append(dict(model=model,period=label,structure=k,level=level,method=method,origins=int(mask.sum()),**metric(yy,pp[mask][:,:,li])))
   old_bottom=oy[:,:,bottom]
   p2=op['2']['MinT-S'][:,:,np.flatnonzero(levels[op['2']['node_indices']]=='airport')]
   p4=op['4']['MinT-S'][:,:,np.flatnonzero(levels[op['4']['node_indices']]=='airport')]
   oldgain=100*(np.abs(p2-old_bottom).sum((0,1))-np.abs(p4-old_bottom).sum((0,1)))/old_bottom.sum((0,1))
   newgain=100*(np.abs(new_p['2']-y[:,:,bottom]).sum((0,1))-np.abs(new_p['4']-y[:,:,bottom]).sum((0,1)))/y[:,:,bottom].sum((0,1))
   for i,node in enumerate(nodes[bottom]):
    classify=lambda v:'improved' if v>1e-8 else ('worsened' if v< -1e-8 else 'tie')
    persistence.append(dict(model=model,airport=node,old_gain_2_minus_4_pp=oldgain[i],new_gain_2_minus_4_pp=newgain[i],old_class=classify(oldgain[i]),new_class=classify(newgain[i])))
   for k in ['3-state','3-region','4']:
    delta=100*(np.abs(new_p['2']-y[:,:,bottom]).sum((0,1))-np.abs(new_p[k]-y[:,:,bottom]).sum((0,1)))/y[:,:,bottom].sum((0,1))
    for tau in [1e-8,.01,.05,.1]:thresholds.append(dict(model=model,structure=k,tau_pp=tau,improved=int((delta>tau).sum()),worsened=int((delta< -tau).sum()),near_equal=int((abs(delta)<=tau).sum())))
  level_df=pd.DataFrame(level_rows);airport_df=pd.DataFrame(airport_rows);persist=pd.DataFrame(persistence)
  for name,expected,keys in [('level_metrics',level_df,['model','structure','method','level','lead']),('airport_metrics',airport_df,['model','structure','method','airport']),
       ('seed_metrics',pd.DataFrame(seed_rows),['model','structure','method','seed','level','lead']),('seed_summary',pd.DataFrame(seed_summaries),['model','structure','method','level','lead']),
       ('airport_persistence',persist,['model','airport'])]:
   actual=self.csv(a.run/(name+'.csv'));self.compare(name,expected,actual,keys)
   if name=='airport_persistence':
    self.check('persistence_classes',expected.set_index(keys)[['old_class','new_class']].equals(actual.set_index(keys)[['old_class','new_class']]))
  for (model,k,level),g in level_df[(level_df.lead=='all')&level_df.level.isin(['airport','europe'])].groupby(['model','structure','level']):
   base=g[g.method=='Unreconciled'].wape_pct.iloc[0];mint=g[g.method=='MinT-S'].wape_pct.iloc[0]
   two=level_df[(level_df.model==model)&(level_df.structure=='2')&(level_df.method=='MinT-S')&(level_df.level==level)&(level_df.lead=='all')].wape_pct.iloc[0]
   gains.append(dict(model=model,structure=k,level=level,base_wape_pct=base,mint_wape_pct=mint,base_minus_mint_gain_pp=base-mint,gain_2_minus_k_pp=two-mint))
  gain=pd.DataFrame(gains);self.compare('gains',gain,self.csv(a.run/'gains.csv'),['model','structure','level'])
  contrasts=gain.pivot(index=['model','structure'],columns='level',values='gain_2_minus_k_pp');contrasts['A_pp']=contrasts.europe-contrasts.airport
  self.compare('A',contrasts.reset_index(),self.csv(a.run/'A_contrast.csv'),['model','structure'])
  old_df=pd.DataFrame(season);new_df=level_df[(level_df.lead=='all')&level_df.level.isin(['airport','europe'])].drop(columns='lead').copy();new_df['period']='2026_AprSep';new_df['origins']=22
  combined=pd.concat([old_df,new_df],ignore_index=True);period_gains=[]
  for (model,period,level),g in combined.groupby(['model','period','level']):
   base=g[(g.structure=='2')&(g.method=='Unreconciled')].wape_pct.iloc[0];mint2=g[(g.structure=='2')&(g.method=='MinT-S')].wape_pct.iloc[0]
   for k in STRUCTURES:
    w=g[(g.structure==k)&(g.method=='MinT-S')].wape_pct.iloc[0]
    period_gains.append(dict(model=model,period=period,level=level,structure=k,origins=g.origins.iloc[0],
     base_wape_pct=base,mint_wape_pct=w,base_minus_mint_gain_pp=base-w,gain_2_minus_k_pp=mint2-w))
  sg=[]
  sf=pd.DataFrame(seed_rows);sf=sf[(sf.lead=='all')&sf.level.isin(['airport','europe'])]
  for (model,level,seed),q in sf.groupby(['model','level','seed']):
   base=q[(q.structure=='2')&(q.method=='Unreconciled')].wape_pct.iloc[0]
   two=q[(q.structure=='2')&(q.method=='MinT-S')].wape_pct.iloc[0]
   four=q[(q.structure=='4')&(q.method=='MinT-S')].wape_pct.iloc[0]
   sg.append(dict(model=model,level=level,seed=seed,base_wape_pct=base,mint2_wape_pct=two,mint4_wape_pct=four,
     base_minus_mint4_gain_pp=base-four,gain_2_minus_4_pp=two-four))
  seed_gain=pd.DataFrame(sg)
  for p,digest in list(self.inputs.items()):self.check('unchanged:'+p,sha(Path(p))==digest)
  failures=[r for r in self.checks if not r['passed']]
  a.output.mkdir(exist_ok=True)
  for name,frame in [('independent_metrics',level_df),('period_comparison',pd.DataFrame(period_gains)),('persistence',persist),('tau_sensitivity',pd.DataFrame(thresholds)),('cancellation_gaps',pd.DataFrame(audits)),('checks',pd.DataFrame(self.checks)),('seed_gains',seed_gain)]:frame.to_csv(a.output/(name+'.csv'),index=False)
  report=dict(status='passed' if not failures else 'failed',checks=len(self.checks),failures=failures,source_sha256=self.inputs,
   training_performed=False,new_inference_performed=False,source_outputs_modified=False,
   note='Independent raw actuals, seed means, frozen projection replay, accuracy/gain/persistence recalculation. No new bootstrap significance test.')
  (a.output/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
  if failures:raise RuntimeError(f'Independent verification failed: {failures}')
  self.write_report(level_df,pd.DataFrame(period_gains),persist,pd.DataFrame(thresholds),contrasts,report,seed_gain)
  print(json.dumps({k:report[k] for k in ['status','checks','failures']},ensure_ascii=False))
 def write_report(self,d,g,p,t,c,verification,seed_gain):
  lines=['# DLinear·OLinear 추가 기간 분석','',
   '2026년 4~9월, 주별 예측 시작점 22개·각 28일. 실제 평가 대상일은 4월 6일~9월 27일이다.',
   '2021년 말 가중치·전처리와 2022년 보정행렬을 고정했다. 재학습·추가 추론·원본 결과 수정 없이 저장 결과를 독립 검산했다.',
   '', '## 1. 추가 기간 WAPE','', '|모형|구조|공항|총계|','|---|---|---:|---:|']
  for model in MODELS:
   x=d[(d.model==model)&(d.lead=='all')]
   base=x[(x.structure=='2')&(x.method=='Unreconciled')].set_index('level').wape_pct
   lines.append(f'|{LABELS[model]}|Base|{base.airport:.4f}|{base.europe:.4f}|')
   for k in STRUCTURES:
    q=x[(x.structure==k)&(x.method=='MinT-S')].set_index('level').wape_pct
    lines.append(f'|{LABELS[model]}|{k}|{q.airport:.4f}|{q.europe:.4f}|')
  lines+=['','## 2. 2→4계층 변화: 양수가 개선','', '|모형|기간|공항 개선(pp)|총계 개선(pp)|A(pp)|','|---|---|---:|---:|---:|']
  for model in MODELS:
   for period in ['original_full','2023_2025_AprSep','2026_AprSep']:
    q=g[(g.model==model)&(g.structure=='4')&(g.period==period)].set_index('level').gain_2_minus_k_pp
    lines.append(f'|{LABELS[model]}|{period}|{q.airport:+.4f}|{q.europe:+.4f}|{q.europe-q.airport:+.4f}|')
  lines+=['','## 3. 공항별 변화의 지속성','']
  for model in MODELS:
   q=p[p.model==model];cross=q.groupby(['old_class','new_class']).size()
   lines.append(f'- {LABELS[model]}: 기존 개선 {int((q.old_class=="improved").sum())}/71 → 신규 개선 {int((q.new_class=="improved").sum())}/71. 두 기간 개선 {cross.get(("improved","improved"),0)}개, 개선→악화 {cross.get(("improved","worsened"),0)}개, 악화→개선 {cross.get(("worsened","improved"),0)}개, 두 기간 악화 {cross.get(("worsened","worsened"),0)}개.')
  lines+=['','## 4. 해석','',
   '- 주 결과인 세 seed ensemble에서 Base 대비 사례 구분은 유지됐다. DLinear는 모든 구조에서 두 수준이 개선됐고 OLinear는 모든 구조에서 두 수준이 악화됐다.',
   '- DLinear의 2→4 공항 변화는 기존 소폭 개선에서 신규 악화로 바뀌었지만, 총계 개선은 유지됐다. 보정 자체의 이득과 중간계층 추가 이득을 구분해야 한다.',
   '- OLinear는 2→4에서 총계 오차를 줄였지만 두 수준 모두 Base보다 나빴고, 공항 오차는 2계층보다 증가했다.',
   '- 최선의 구조는 평가 수준에 따라 달랐다. DLinear의 공항은 3-Region, 총계는 4계층이다. OLinear는 보정 전 Base가 공항·총계 모두 가장 좋았다.',
   '- 2023~2025의 4~9월 전체 창만 모은 같은 달력 범위 비교를 부가 자료로 제공한다. 연도·표본 수·수요 분포도 달라지므로 순수 계절 효과나 인과적 기간 변화로 해석하지 않는다.',
   '- 같은 달력 범위에서 DLinear 공항 2→4 개선량은 2023년 +0.1252 pp, 2024년 +0.0887 pp, 2025년 -0.0749 pp, 2026년 -0.1092 pp다. 2026년에 처음 발생한 반전이나 순수한 미래 분포 변화라고 단정하지 않는다.',
   '- 공항 지속성의 기존 기준은 전체 original Test다. 같은 계절만을 기준으로 한 공항 지속성 표는 계산하지 않았다.',
   '- A 양수는 총계 개선량이 공항 개선량보다 크다는 뜻이다. 두 수준이 모두 개선됐다는 뜻이 아니다.',
   '- 두 모형·반년의 고정 모델 후속 검증이다. 11개 전체 모형으로 일반화하지 않는다. 22개 중첩 원점에서 새로운 통계적 유의성을 주장하지 않는다.',
   '- 이번 분석에는 무작위 계층·새 calibration 조건·고수요일 운영 시나리오를 추가하지 않았다.',
   '', '## 5. seed별 진단','',
   '```csv',seed_gain.to_csv(index=False).strip(),'```',
   '개별 seed에도 ensemble calibration에서 추정한 동일 P를 적용했다. seed별 P를 새로 추정한 실험은 아니다.',
   'DLinear의 공항 Base→4계층은 seed 2021·2022에서 개선, 2023에서 악화했다. 2→4 효과도 seed 2023에서 두 수준 모두 악화했다.',
   'OLinear는 세 seed 모두 공항 Base→4에서 악화했지만, 총계는 seed 2021만 개선됐다. 따라서 주 ensemble 방향을 모든 seed에 공통된 효과로 확대하지 않는다.',
   '', '## 6. 검산','',f"독립 검사 {verification['checks']}건, 수치 불일치 0건. 원자료 실제값, 가중 평균 seed ensemble, 고정 P 적용, 정합성, 지표·개선량·공항 지속성 및 입력·산출물 해시를 확인했다.",
   '', '세부 파일: period_comparison.csv, independent_metrics.csv, persistence.csv, tau_sensitivity.csv, cancellation_gaps.csv, checks.csv, verification.json.']
  (self.a.output/'analysis.md').write_text('\n'.join(lines)+'\n')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=ROOT/'outputs/atm_additional_period_2026AprSep_DO_v1');p.add_argument('--source',type=Path,default=ROOT/'outputs/prospective_2026-11-04');p.add_argument('--analysis',type=Path,default=ROOT/'outputs/atm_structure_events_selected_12_v2');p.add_argument('--output',type=Path,default=ROOT/'outputs/atm_additional_period_analysis_20261116');Analysis(p.parse_args()).run()
if __name__=='__main__':main()
