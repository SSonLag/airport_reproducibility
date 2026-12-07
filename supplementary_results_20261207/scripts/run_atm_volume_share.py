#!/usr/bin/env python3
"""Frozen-forecast weekly volume/share diagnostics. No training, new base inference or selection."""
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
import argparse,json,hashlib,fcntl,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
MODELS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer']
STRUCTURES={'2':'Minimal','3-state':'+State','3-region':'+Region','4':'Full'}
NAMES={'ets_ana_weekly':'ETS','sarima_auto_weekly':'SARIMA','ridge':'Ridge','lasso':'Lasso','xgboost':'XGBoost','lstm':'LSTM','linear':'Linear','nlinear':'NLinear','dlinear':'DLinear','olinear':'OLinear','timemixer':'TimeMixer'}

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for data in iter(lambda:stream.read(2**20),b''):h.update(data)
 return h.hexdigest()
def dump(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)
def weekly(values):
 values=np.asarray(values,float)
 if values.ndim!=3 or values.shape[1]!=28 or not np.isfinite(values).all():raise ValueError('Expected finite origin x 28 days x nodes')
 return values.reshape(len(values),4,7,values.shape[2]).sum(2)
def weekly_scores(actual,predicted,native_total=None):
 """Clip WEEKLY airport totals at zero; rebuild total before both primary metrics."""
 y=np.asarray(actual,float);raw=np.asarray(predicted,float)
 if y.shape!=raw.shape or y.ndim!=3 or (y<0).any() or not np.isfinite(y).all() or not np.isfinite(raw).all():raise ValueError('Invalid weekly airport arrays')
 q=np.maximum(raw,0);total=y.sum(2);forecast=q.sum(2);valid=(total>0)&(forecast>1e-12)
 sy=np.divide(y,total[:,:,None],out=np.zeros_like(y),where=total[:,:,None]>0);sp=np.divide(q,forecast[:,:,None],out=np.zeros_like(q),where=forecast[:,:,None]>1e-12)
 allocation=np.abs(sy-sp).sum(2)/2
 if ((allocation[valid]<-1e-12)|(allocation[valid]>1+1e-12)).any():raise ValueError('Share distance outside [0,1]')
 difference=q-y;under=np.maximum(-difference,0).sum(2);over=np.maximum(difference,0).sum(2);absolute=np.abs(difference).sum(2)
 if not np.allclose(under+over,absolute,atol=1e-8,rtol=1e-10):raise ValueError('Weekly under/over identity failed')
 native=raw.sum(2) if native_total is None else np.asarray(native_total,float)
 if native.shape!=total.shape or not np.allclose(native,raw.sum(2),atol=1e-5,rtol=1e-9):raise ValueError('Raw coherent weekly Total differs from airport sum')
 return dict(actual_total=total,forecast_total=forecast,native_total=native,allocation=allocation,volume_abs_error=np.abs(forecast-total),native_volume_abs_error=np.abs(native-total),airport_abs_error=absolute,airport_under=under,airport_over=over,total_under=np.maximum(total-forecast,0),total_over=np.maximum(forecast-total,0),negative_weekly_count=(raw<0).sum(2),negative_weekly_mass=-np.minimum(raw,0).sum(2),valid=valid)
def aggregate(scores,mask):
 mask=np.asarray(mask,bool)
 if mask.shape!=scores['valid'].shape or not mask.any():raise ValueError('Empty/misaligned matched evaluation set')
 total=scores['actual_total'][mask];den=total.sum();d=scores['allocation'][mask];q1,med,q3=np.quantile(100*d,[.25,.5,.75])
 result=dict(origin_week_pairs=int(mask.sum()),actual_movements_sum=float(den),volume_wape_pct=100*scores['volume_abs_error'][mask].sum()/den,native_volume_wape_pct=100*scores['native_volume_abs_error'][mask].sum()/den,allocation_weighted_pct=100*(d*total).sum()/den,allocation_mean_pct=100*d.mean(),allocation_median_pct=med,allocation_q1_pct=q1,allocation_q3_pct=q3,allocation_iqr_pp=q3-q1,airport_weekly_wape_pct=100*scores['airport_abs_error'][mask].sum()/den,airport_under_pct=100*scores['airport_under'][mask].sum()/den,airport_over_pct=100*scores['airport_over'][mask].sum()/den,total_under_pct=100*scores['total_under'][mask].sum()/den,total_over_pct=100*scores['total_over'][mask].sum()/den,negative_weekly_pairs=int((scores['negative_weekly_count'][mask]>0).sum()),negative_weekly_airport_count=int(scores['negative_weekly_count'][mask].sum()),negative_weekly_mass=float(scores['negative_weekly_mass'][mask].sum()))
 if not np.isclose(result['airport_under_pct']+result['airport_over_pct'],result['airport_weekly_wape_pct'],atol=1e-9):raise ValueError('Aggregated weekly WAPE identity')
 return result

def quadrant(volume_gain,share_gain,eps=1e-10):
 if abs(volume_gain)<=eps or abs(share_gain)<=eps:return 'axis_or_negligible'
 if volume_gain>0 and share_gain>0:return 'both_improve'
 if volume_gain>0:return 'volume_improves_share_worsens'
 if share_gain>0:return 'share_improves_volume_worsens'
 return 'both_worsen'

class Analysis:
 def __init__(self,a):self.a=a;self.inputs={};self.expected={}
 def track(self,path):
  p=Path(path).resolve();key=str(p)
  if key not in self.inputs:
   h=sha(p)
   if key in self.expected and h!=self.expected[key]:raise ValueError('Changed verified artifact: '+key)
   self.inputs[key]=h
  return p
 def j(self,p):return json.loads(self.track(p).read_text())
 def z(self,p):
  with np.load(self.track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
 def complete(self,p):
  d=self.j(p/'completion.json')
  if d['status']!='complete':raise ValueError('Source incomplete: '+str(p))
  for key in ['source_sha256','artifact_sha256']:
   for path,h in d.get(key,{}).items():self.expected[str(Path(path).resolve())]=h
 def prepare(self):
  self.complete(self.a.full);self.complete(self.a.periods)
  h=self.z(self.a.full/'hierarchy.npz');self.nodes=h['nodes'];self.levels=h['levels'];self.bottom=h['bottom_indices'];self.total=np.flatnonzero(self.levels=='europe');self.dates=pd.DatetimeIndex(h['dates'])
  z=self.z(self.a.full/'actuals.npz')
  if not np.array_equal(z['nodes'],self.nodes) or not np.array_equal(z['levels'],self.levels):raise ValueError('Actual node/level order differs')
  self.ids=z['ids'];self.actual=weekly(z['actual'][:,:,self.bottom]);catalog=pd.read_csv(self.track(self.a.periods/'period_origins.csv'))
  if not np.array_equal(catalog.origin_id,self.ids):raise ValueError('Origin alignment differs')
  if not np.array_equal(pd.to_datetime(catalog.first_target).to_numpy(),self.dates[self.ids].to_numpy()) or not np.array_equal(pd.to_datetime(catalog.last_target).to_numpy(),self.dates[self.ids+27].to_numpy()):raise ValueError('Target dates differ')
  self.periods={p:(catalog.period==p).to_numpy() for p in ['main_test','followup_2026']}
  if tuple(int(x.sum()) for x in self.periods.values())!=(153,35):raise ValueError('Expected 153 main Test + 35 follow-up origins')
  if not np.allclose(z['actual'][:,:,self.total].sum(2),z['actual'][:,:,self.bottom].sum(2),atol=1e-7):raise ValueError('Actual sample total coherence')
 def configurations(self):
  configs=[]
  for calibration in self.a.calibrations:
   for m in self.a.models:
    for k,label in STRUCTURES.items():
     z=self.z(self.a.full/m/calibration/k/'forecasts.npz');ix=z['node_indices']
     if not np.array_equal(z['ids'],self.ids) or not np.array_equal(z['nodes'],self.nodes[ix]):raise ValueError('Forecast origin/node alignment')
     localbottom=pd.Index(ix).get_indexer(self.bottom);localtotal=pd.Index(ix).get_indexer(self.total)
     if (localbottom<0).any() or (localtotal<0).any():raise ValueError('Missing airport/total nodes')
     daily=z['MinT-S'];raw=weekly(daily[:,:,localbottom]);native=weekly(daily[:,:,localtotal]).sum(2);scores=weekly_scores(self.actual,raw,native)
     configs.append(dict(calibration=calibration,model=m,structure=k,configuration=label,method='MinT-S',scores=scores,daily_negative_count=int((daily[:,:,localbottom]<0).sum()),daily_airport_records=int(daily[:,:,localbottom].size)))
   for m in ['ets_ana_weekly','sarima_auto_weekly']:
    z=self.z(self.a.full/'base'/m/'forecasts.npz')
    if not np.array_equal(z['ids'],self.ids) or not np.array_equal(z['nodes'],self.nodes):raise ValueError('Benchmark alignment')
    daily=z['prediction'][:,:,self.bottom];scores=weekly_scores(self.actual,weekly(daily));configs.append(dict(calibration=calibration,model=m,structure='BU',configuration=NAMES[m]+' BU',method='Bottom-Up',scores=scores,daily_negative_count=int((daily<0).sum()),daily_airport_records=int(daily.size)))
  return configs
 def run(self,out):
  self.prepare();configs=self.configurations();valid=np.logical_and.reduce([c['scores']['valid'] for c in configs]);nonnegative=np.logical_and.reduce([c['scores']['negative_weekly_count']==0 for c in configs]);summaries=[];pairs=[];negatives=[];checks=[]
  used_origins=self.periods['main_test']|self.periods['followup_2026']
  if not np.all(valid[used_origins]):raise ValueError('Zero weekly forecast/actual total in matched sample. No silent exclusion; inspect forecasts before defining a new protocol.')
  for number,c in enumerate(configs,1):
   print(f'[{number}/{len(configs)}] {c["calibration"]} {c["model"]} {c["configuration"]}',flush=True);s=c['scores'];tags={k:c[k] for k in ['calibration','model','structure','configuration','method']}
   for period,originmask in self.periods.items():
    for lead in ['all','1-7','8-14','15-21','22-28']:
     lm=np.ones(4,bool) if lead=='all' else np.arange(4)==['1-7','8-14','15-21','22-28'].index(lead);mask=originmask[:,None]&lm[None,:]&valid
     for sample,keep in [('primary_nonnegative_weekly',mask),('common_no_negative_weeks',mask&nonnegative)]:
      if keep.any():summaries.append(dict(**tags,period=period,lead_band=lead,sample=sample,**aggregate(s,keep)))
     if lead=='all':negatives.append(dict(**tags,period=period,daily_negative_count_all192=c['daily_negative_count'],daily_airport_records_all192=c['daily_airport_records'],weekly_pairs=int(mask.sum()),weekly_pairs_with_negative=int((s['negative_weekly_count'][mask]>0).sum()),negative_weekly_airport_count=int(s['negative_weekly_count'][mask].sum()),negative_weekly_mass=float(s['negative_weekly_mass'][mask].sum()),native_vs_clipped_total_max_difference=float(np.abs(s['native_total'][mask]-s['forecast_total'][mask]).max())))
    for i in np.flatnonzero(originmask):
     for week in range(4):
      pairs.append(dict(**tags,period=period,origin_id=int(self.ids[i]),first_target=str(self.dates[self.ids[i]].date()),lead_band=['1-7','8-14','15-21','22-28'][week],week_first_target=str(self.dates[self.ids[i]+7*week].date()),week_last_target=str(self.dates[self.ids[i]+7*week+6].date()),allocation_fraction=s['allocation'][i,week],actual_total=s['actual_total'][i,week],predicted_total=s['forecast_total'][i,week],native_predicted_total=s['native_total'][i,week],total_abs_error=s['volume_abs_error'][i,week],airport_under=s['airport_under'][i,week],airport_over=s['airport_over'][i,week],airport_abs_error=s['airport_abs_error'][i,week],negative_airports=int(s['negative_weekly_count'][i,week]),negative_mass=s['negative_weekly_mass'][i,week]))
   checks.append(dict(**tags,passed=True,volume_total_rebuilt_from_nonnegative_weekly_airports=True,share_simplex_and_U_plus_O_checked=True))
  d=pd.DataFrame(summaries);d.to_csv(out/'weekly_metrics.csv',index=False);pd.DataFrame(pairs).to_csv(out/'origin_week_metrics.csv',index=False);pd.DataFrame(negatives).to_csv(out/'negative_impact.csv',index=False);pd.DataFrame(checks).to_csv(out/'checks.csv',index=False)
  self.comparisons(out,d)
  dump(out/'protocol_explanation_ko.json',dict(question='표본 총량 전망이 좋아진 구성이 공항별 비중도 더 잘 맞혔는가?',scope='153개 Test 원점과 35개 2026년 후속 원점을 분리. 연말 경계 4개 제외. 71개 표본 공항의 합계이며 유럽 전체 네트워크 아님.',weekly='각 발행 원점의 다음 28일을 1–7·8–14·15–21·22–28일로 각각 합산. 기존 일별 WAPE와 다른 지표.',negative_rule='모든 구성과 BU 기준에 동일하게 공항별 7일 합계부터 계산한 뒤 음수 주간 합계를 0으로 절단. 그 공항 합으로 Total을 재구성하여 주 지표 두 개를 함께 계산. 일별 0 절단은 하지 않음. 원본 예측은 변경하지 않음.',negative_sensitivity='native_volume_wape_pct는 원래 coherent Total의 주간 오차. 공통 무음수 주 집합(common_no_negative_weeks)도 같은 표본에서 비교. 모든 구성·calibration·기준의 교집합이며 축소 범위를 확인해야 함.',zero_total_rule='실제 또는 처리 후 예측 총합이 0인 원점-주가 하나라도 있으면 분석 중단. 구성별 선택적 제외나 균등 비중 대체는 하지 않음.',volume='100*sum(abs(predicted weekly total-actual weekly total))/sum(actual weekly total)',share='D_alloc=0.5*sum(abs(actual airport shares-predicted airport shares)). 실제 총량은 비중과 평가 가중치 계산에만 사용. 발행 시점에 실제 총량을 안다고 가정하지 않음.',primary_share_summary='100*sum(actual weekly total*D_alloc)/sum(actual weekly total), actual-volume weighted mean. 산술평균·중앙값·Q1·Q3·IQR도 별도 기록.',interpretation='D_alloc=0.03이면 같은 총량에서 비중을 맞추기 위해 3%를 다른 공항 몫으로 재배분해야 하는 수학적 거리. 실제 공항 자원을 이전할 수 있다는 의미 아님.',no_additive_decomposition='총량 오차와 비중 오차를 더해서 Airport WAPE를 복원하지 않음. 주간 airport_under+airport_over=주간 Airport WAPE만 검산.',quadrant='가로: Minimal volume WAPE - 해당 구성 volume WAPE. 세로: Minimal weighted allocation error - 해당 구성 weighted allocation error. 둘 다 양수이면 동시 개선. 단위 %p.',dependence='주별 발행의 28일 창은 서로 중첩. 같은 대상 주라도 발행 시점과 시차가 다른 예측을 평가함. 반복 관측을 독립 표본으로 간주하거나 p값을 산출하지 않음.',selection='이미 열람한 Test와 후속기간의 사후 진단. 총량·비중 결과로 사전 운용 선택 규칙이나 자원 배정 정책이 검증됐다고 주장하지 않음.',calibrations=self.a.calibrations,models=self.a.models,forecaster_training=False))
  self.figures(out)
 def comparisons(self,out,d):
  keys=['calibration','model','period','lead_band','sample'];base=d[(d.structure=='2')&(d.method=='MinT-S')][keys+['volume_wape_pct','allocation_weighted_pct','native_volume_wape_pct']].rename(columns={x:'minimal_'+x for x in ['volume_wape_pct','allocation_weighted_pct','native_volume_wape_pct']})
  g=d[(d.method=='MinT-S')&(d.structure!='2')].merge(base,on=keys,validate='many_to_one');g['volume_gain_pp']=g.minimal_volume_wape_pct-g.volume_wape_pct;g['allocation_gain_pp']=g.minimal_allocation_weighted_pct-g.allocation_weighted_pct;g['native_volume_gain_pp']=g.minimal_native_volume_wape_pct-g.native_volume_wape_pct;g['quadrant']=[quadrant(x,y) for x,y in zip(g.volume_gain_pp,g.allocation_gain_pp)];g.to_csv(out/'minimal_comparison.csv',index=False)
  rows=[]
  for ref in ['ets_ana_weekly','sarima_auto_weekly']:
   benchmark=d[(d.model==ref)&(d.method=='Bottom-Up')];keys=['calibration','period','lead_band','sample'];r=benchmark[keys+['volume_wape_pct','allocation_weighted_pct']].rename(columns={'volume_wape_pct':'benchmark_volume_wape_pct','allocation_weighted_pct':'benchmark_allocation_weighted_pct'})
   c=d[d.method=='MinT-S'].merge(r,on=keys,validate='many_to_one');c['benchmark']=NAMES[ref]+' BU';c['volume_gain_vs_benchmark_pp']=c.benchmark_volume_wape_pct-c.volume_wape_pct;c['allocation_gain_vs_benchmark_pp']=c.benchmark_allocation_weighted_pct-c.allocation_weighted_pct;c['comparison']=[quadrant(x,y) for x,y in zip(c.volume_gain_vs_benchmark_pp,c.allocation_gain_vs_benchmark_pp)];rows.append(c)
  pd.concat(rows,ignore_index=True).to_csv(out/'benchmark_comparison.csv',index=False)
 def figures(self,out):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from matplotlib.lines import Line2D
  g=pd.read_csv(out/'minimal_comparison.csv');colors=plt.get_cmap('tab20');markers={'3-state':'^','3-region':'s','4':'o'}
  for calibration in self.a.calibrations:
   fig,axes=plt.subplots(1,2,figsize=(12,5.6))
   for ax,period,title in zip(axes,['main_test','followup_2026'],['Test 2023–2025 (153 origins)','Follow-up 2026 (35 origins)']):
    f=g[(g.calibration==calibration)&(g.period==period)&(g.lead_band=='all')&(g['sample']=='primary_nonnegative_weekly')]
    for i,m in enumerate(self.a.models):
     for structure,marker in markers.items():
      r=f[(f.model==m)&(f.structure==structure)]
      if len(r)!=1:raise ValueError('Missing figure comparison')
      r=r.iloc[0];ax.scatter(r.volume_gain_pp,r.allocation_gain_pp,marker=marker,color=colors(i),s=50,edgecolor='white',linewidth=.4)
      if m=='xgboost':ax.annotate('XGB '+STRUCTURES[structure],(r.volume_gain_pp,r.allocation_gain_pp),xytext=(5,5 if structure!='3-region' else -11),textcoords='offset points',fontsize=7)
    ax.axhline(0,color='grey',lw=.8);ax.axvline(0,color='grey',lw=.8);ax.set(title=title,xlabel='Weekly Total WAPE improvement vs Minimal (pp)',ylabel='Weighted airport-share error improvement (pp)');ax.grid(alpha=.15)
   handles=[Line2D([0],[0],marker='o',linestyle='',color=colors(i),label=NAMES[m]) for i,m in enumerate(self.a.models)]+[Line2D([0],[0],marker=marker,linestyle='',color='black',label=STRUCTURES[k]) for k,marker in markers.items()];fig.legend(handles=handles,loc='center right',fontsize=8);fig.tight_layout(rect=[0,0,.88,1]);fig.savefig(out/f'volume_share_quadrants_{calibration}.png',dpi=200);fig.savefig(out/f'volume_share_quadrants_{calibration}.pdf');plt.close(fig)

def parse(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--full',type=Path,default=ROOT/'outputs/atm_full_period_all11_2026Sep_v1');p.add_argument('--periods',type=Path,default=ROOT/'outputs/atm_test2023_2025_followup2026_20261123_all11');p.add_argument('--output',type=Path,default=ROOT/'outputs/atm_volume_share_20261201');p.add_argument('--models',nargs='+',default=MODELS.copy());p.add_argument('--calibrations',nargs='+',choices=['weekly','daily'],default=['weekly']);p.add_argument('--dry-run',action='store_true');a=p.parse_args(argv)
 if not a.models or len(a.models)!=len(set(a.models)) or set(a.models)-set(MODELS) or len(set(a.calibrations))!=len(a.calibrations):p.error('Invalid models/calibrations')
 for source in [a.full,a.periods]:
  if a.output.resolve()==source.resolve() or a.output.resolve().is_relative_to(source.resolve()):p.error('Output must be outside source results')
 return a

def main():
 a=parse();r=Analysis(a);signature={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items() if k!='dry_run'};signature['script_sha256']=sha(Path(__file__))
 if a.dry_run:
  r.prepare();print(json.dumps(dict(**signature,main_origins=153,followup_origins=35,analysis_executed=False,training=False),ensure_ascii=False,indent=2));return
 a.output.mkdir(parents=True,exist_ok=True)
 with (a.output/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);snapshot=a.output/'protocol.json';marker=a.output/'completion.json'
  if snapshot.exists() and json.loads(snapshot.read_text())!=signature:raise ValueError('Settings changed; choose another output')
  if marker.exists():
   d=json.loads(marker.read_text())
   for p,h in {**d['source_sha256'],**d['artifact_sha256']}.items():
    if sha(Path(p))!=h:raise ValueError('Completed file changed: '+p)
   print('Skip completed:',a.output);return
  dump(snapshot,signature);r.run(a.output)
  for p,h in r.inputs.items():
   if sha(Path(p))!=h:raise ValueError('Source changed during run: '+p)
  artifacts={str(p.resolve()):sha(p) for p in a.output.glob('*') if p.is_file() and p.name not in ['completion.json','.run.lock']};dump(marker,dict(status='complete',source_sha256=r.inputs,artifact_sha256=artifacts,forecaster_training=False,new_base_inference=False));print('Completed:',a.output,flush=True)
if __name__=='__main__':main()
