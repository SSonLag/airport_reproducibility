#!/usr/bin/env python3
"""Twelve predeclared planning-proxy diagnostics from frozen airport forecasts. No forecaster fitting."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/airport-decision-scenarios-mpl')
import argparse,json,fcntl,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from run_atm_full_period import FullPeriod,parse as full_parse,sha,dump,save_npz
from src.prospective_experiment import shrink_covariance,mint_projection
from run_atm_feedback2 import MODELS,STRUCTURES
LABELS={'2':'Minimal','3-state':'+State','3-region':'+Region','4':'Full'}
PROTOCOL_KO={
 'purpose':'발행 시점에 정한 검토·경보·준비 규칙을 고정하고 실제값은 사후 평가에만 사용한다.',
 'scope':'주 Test 2023–2025 153원점, 후속2026 35원점. 연말 경계4개 제외. 71개 표본 공항의 움직임이며 실제 ATFM 용량·직원·운영 비용 효과의 실증이 아님.',
 'high_day':'2016–2021년 공항별·요일별 실제 운항량 90% 분위수 초과. 95% 민감도. 임계값 하한1 movement. 수용량 초과나 운영 장애를 뜻하지 않음.',
 'negative':'모든 공항의 일별 예측을 0 이상으로 절단하고, 표본 Total 및 국가·지역은 해당 공항 합으로 다시 계산. 원래 예측은 변경하지 않고 보정량을 기록.',
 '01':'원점별 28×71개 공항-날짜의 예측/역사임계값 비율 상위5·10·20%를 검토. 실제 고수요일 TP·FN·FP 및 놓친 초과움직임. 순위가 높으면 임계값 미만이어도 고정 예산 검토목록에 포함.',
 '02':'향후28일 예측 고수요일 수가 많은 공항 K=5·10·20. 동률은 정규화 예측초과량, 고정 공항 순서. 실제 Top-K와 고수요일·초과움직임 포착.',
 '03':'다음4개 주의 예측 Total 순위로 K=1·2개 주를 검토. 실제 고수요 주 임계값은 학습기간 비중첩 월요일 시작 7일 Total의90% 분위수. 최고주 적중도 별도.',
 '04':'공항-날짜가 10% 검토목록에 처음 든 발행일에서 대상일까지 남은 일수. 네 번의 주별 발행 기회를 모두 가진 대상일만 사용해 양끝 검열 통제. 고수요일 미포착·7/14/21일 이상 선행 포착·거짓 경보도 함께 보고. 실제 용량 경보가 아닌 검토목록 포함을 경보로 정의.',
 '05':'동시에 역사 고수요 임계값을 초과하는 공항 수를 예측. 동시사건 기준은 학습기간 실제 동시 공항 수90% 분위수 이상, 최소1. TP·FP·FN·TN과 FPR.',
 '06':'국가5·10개 또는 지역1·2개를 예측 고수요일 수 순서로 검토. 그룹별 초과량과 고정 순서로 동률 해결. 실제 고수요일·미선정 공항·놓친 초과량. 그룹 크기가 달라 선정 공항 수도 기록하며 국가와 지역 예산을 동등하게 간주하지 않음.',
 '07':'학습기간 주간 Total의75·90% 분위수로 준비등급0·1·2. 부족등급 한 단계 비용2 또는5, 과잉 한 단계 비용1. 실제 금전 비용이 아닌 선호 시나리오.',
 '08':'예측 공항 합이0인 주는 균등 비중으로 배분하고 해당 주 수를 진단한다. 움직임-equivalent 준비 예산. 모든 구성에 동일한 학습 주간 Total90% 분위수 예산을 예측 공항 비중으로 배분. 별도 common_cap 시나리오는 같은 상한 안에서 예측 Total만큼 사용. 두 시나리오를 혼합하지 않음. 부족·배정 후 미사용·미배정 여력 및 역사 평균 상위10개 공항 부족 기록. 실제 자원 환산 계수 없음.',
 '09':'날짜당 상위ceil(71×10%) 공항 검토계획. 새 발행과 겹치는21일에서 유지·항상변경·예측정규화초과량 이득이 변경비용보다 클 때 변경. 각 정책은 자신의 지난 계획을 순차 유지. 새7일은 모두 현재 예측으로 초기화. 변경비용0.01·0.05는 정규화 초과량 단위 가정. 실제값으로 변경 여부를 정하지 않음.',
 '10':'고수요일의 과소예측 WAPE·95분위·최대값, 일별 모든 공항 부족 합 최대 및 부족2/5·과잉1 비대칭 손실. Test에서 유리한 구성을 자동 선택하지 않음.',
 '11':'2022상반기 h=1 오차로 구조별 shrinkage 행렬. 하반기22원점으로 Total(주간 총량 부족2·과잉1 손실) 또는 Airport(10%검토목록의 놓친 실제 초과량 비율) 목적별 구조를 고정 선택. 목표는 외부에서 주어지는 것으로 평가하며 목적의 주별 자동 전환 정책을 검증하지 않음.',
 '12':'11과 같은 시간순 분할. 하반기 Airport WAPE가 Minimal+허용폭0/0.1/0.5%p 이내인 구조 중 주간Total WAPE 최소 선택. Minimal은 항상 후보. 허용폭은 하반기 선택 제약이며 미래 공항 성능 보장이 아님. Test·후속의 제약 위반도 보고.',
 'selection_fairness':'11·12와 그 고정 Minimal·Full 비교는 모두 같은 상반기 보정행렬을 사용. 기존2022전체 행렬 결과와 섞어 선택 성능 주장하지 않음.',
 'dependence':'원점별 28일 창이 중첩한다. 04만 대상일을 중복 제거. 나머지는 발행-시차 판단 수를 평가하며 독립 관측 수나 실제 고유 장애일 수로 해석하지 않음.',
 'statistics':'탐색적 시나리오·기술통계. p값·비용의 실측·인과적 운영 이익을 주장하지 않음. 이미 열람한 Test와 후속기간임을 유지.',
 'ties':'고정 입력 순서(날짜·공항, 국가·지역 순서). 구조 선택 동률은 Minimal,+State,+Region,Full 순.',
 'primary_parameters':'공항 고수요q=.90, 검토10%, Top-K=10, 주선정K=1, 국가5·지역1, 부족비용2, 고정예산, 변경비용.05, Airport허용폭.1%p. 나머지는 사전 지정 민감도.'}

def rate(a,b):return float(a/b) if b else float('nan')
def top_mask(scores,k):
 values=np.asarray(scores);order=np.argsort(-values.ravel(),kind='stable');mask=np.zeros(values.size,bool);mask[order[:min(k,len(order))]]=True;return mask.reshape(values.shape)
def risk_order(count,excess):return np.lexsort((np.arange(len(count)),-np.asarray(excess),-np.asarray(count)))
def event_counts(actual,chosen):
 actual=np.asarray(actual,bool);chosen=np.asarray(chosen,bool);tp=int((actual&chosen).sum());fp=int((~actual&chosen).sum());fn=int((actual&~chosen).sum());tn=int((~actual&~chosen).sum())
 return dict(tp=tp,fp=fp,fn=fn,tn=tn,recall=rate(tp,tp+fn),precision=rate(tp,tp+fp),false_positive_rate=rate(fp,fp+tn))
def review_metrics(y,p,tau,fraction=.1):
 selected=np.stack([top_mask(score,int(np.ceil(score.size*fraction))) for score in p/tau]);actual=y>tau;excess=np.maximum(y-tau,0)
 return dict(**event_counts(actual,selected),review_items=int(selected.sum()),actual_high_days=int(actual.sum()),missed_excess=float(excess[~selected].sum()),total_excess=float(excess.sum()),missed_excess_rate=rate(excess[~selected].sum(),excess.sum())),selected

def revision_decision(pred,tau,previous,mode,penalty):
 """No actual values allowed in the decision function. previous is this policy's own state."""
 n=pred.shape[1];k=int(np.ceil(n*.1));candidate=np.stack([top_mask(x,k) for x in pred/tau]);plan=candidate.copy()
 if previous is None:return plan,0,0
 old=previous[7:].copy();new=candidate[:21];risk=np.maximum(pred[:21]/tau[:21]-1,0)
 if mode=='hold':plan[:21]=old
 elif mode=='gated':
  changes=(new!=old).sum(1);gain=(risk*(new.astype(int)-old.astype(int))).sum(1);update=gain>penalty*changes;plan[:21]=np.where(update[:,None],new,old)
 changed=int((plan[:21]!=old).sum());added=int((plan[:21]&~old).sum());return plan,changed,added

def first_warning(y,p,tau,ids,dates):
 _,selected=review_metrics(y,p,tau,.1);targets=ids[:,None]+np.arange(28)[None,:];unique=np.unique(targets);rows=[]
 for day in unique:
  i,h=np.where(targets==day)
  if len(i)!=4:continue
  a=y[i[0],h[0]]>tau[i[0],h[0]];calls=selected[i,h];leads=h+1;maxlead=np.max(np.where(calls,leads[:,None],0),axis=0);detected=maxlead>0
  if not np.array_equal(y[i,h],np.broadcast_to(y[i[0],h[0]],y[i,h].shape)):raise ValueError('Duplicate target actual differs')
  rows.append((a,maxlead,detected,calls))
 if not rows:return dict(eligible_target_days=0)
 a=np.concatenate([r[0] for r in rows]);lead=np.concatenate([r[1] for r in rows]);hit=a&(lead>0);false=np.concatenate([(~r[0])&r[2] for r in rows]);calls_false=sum(int((r[3]&~r[0]).sum()) for r in rows)
 return dict(eligible_target_days=len(rows),eligible_airport_days=len(a),actual_high_days=int(a.sum()),detected_high_days=int(hit.sum()),missed_high_days=int((a&~hit).sum()),recall=rate(hit.sum(),a.sum()),first_lead_mean_hit=float(lead[hit].mean()) if hit.any() else np.nan,first_lead_median_hit=float(np.median(lead[hit])) if hit.any() else np.nan,first_lead_mean_with_misses_zero=rate(lead[a].sum(),a.sum()),recall_lead7=rate((a&(lead>=7)).sum(),a.sum()),recall_lead14=rate((a&(lead>=14)).sum(),a.sum()),recall_lead21=rate((a&(lead>=21)).sum(),a.sum()),false_alarm_unique_airport_days=int(false.sum()),false_alarm_issue_items=calls_false)

def objective_scores(y,p,tau):
 yweek=y.reshape(len(y),4,7,y.shape[2]).sum(2);pweek=p.reshape(len(p),4,7,p.shape[2]).sum(2);total=yweek.sum(2);forecast=pweek.sum(2);review,_=review_metrics(y,p,tau,.1)
 return dict(total_weekly_wape_pct=100*np.abs(forecast-total).sum()/total.sum(),total_asymmetric_loss_pct=100*(2*np.maximum(total-forecast,0).sum()+np.maximum(forecast-total,0).sum())/total.sum(),airport_wape_pct=100*np.abs(p-y).sum()/y.sum(),missed_excess_rate=review['missed_excess_rate'],miss_rate=1-review['recall'])
def choose_structure(scores,objective,epsilon=None):
 labels=list(STRUCTURES)
 if epsilon is None:feasible=labels
 else:feasible=[k for k in labels if scores[k]['airport_wape_pct']<=scores['2']['airport_wape_pct']+epsilon+1e-12]
 key=('total_weekly_wape_pct' if epsilon is not None else 'total_asymmetric_loss_pct') if objective=='Total' else 'missed_excess_rate'
 finite=[k for k in feasible if np.isfinite(scores[k][key])]
 if not finite:return '2',feasible
 selected=min(finite,key=lambda k:(scores[k][key],labels.index(k)));return selected,feasible

class Scenarios:
 def __init__(self,a):self.a=a;self.sources={};self.expected={};self.rows=[];self.negative=[];self.selection_rows=[];self.selection_metrics=[];self.audit=[]
 def track(self,p):
  p=Path(p).resolve();h=sha(p)
  if str(p) in self.expected and self.expected[str(p)]!=h:raise ValueError('Verified source changed: '+str(p))
  self.sources[str(p)]=h;return p
 def j(self,p):return json.loads(self.track(p).read_text())
 def z(self,p):
  with np.load(self.track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
 def prepare(self):
  self.full=FullPeriod(full_parse(['--models','all','--device','cuda']));self.full.prepare_data();self.sources.update(self.full.inputs);self.values=self.full.values;self.dates=self.full.dates;self.nodes=self.full.nodes;self.bottom=self.full.bottom;self.s=self.full.s;self.levels=self.full.levels
  for root in [self.a.full,self.a.periods]:
   done=self.j(root/'completion.json')
   if done['status']!='complete':raise ValueError('Incomplete source')
   for key in ['source_sha256','artifact_sha256']:
    self.expected.update({str(Path(p).resolve()):h for p,h in done.get(key,{}).items()})
  z=self.z(self.a.full/'actuals.npz');self.ids=z['ids'];self.actual=z['actual'][:,:,self.bottom];catalog=pd.read_csv(self.track(self.a.periods/'period_origins.csv'))
  if not np.array_equal(catalog.origin_id,self.ids) or not np.array_equal(self.ids,self.full.ids):raise ValueError('Origin mismatch')
  self.period_masks={p:(catalog.period==p).to_numpy() for p in ['main_test','followup_2026']}
  if tuple(int(x.sum()) for x in self.period_masks.values())!=(153,35):raise ValueError('Period counts')
  history=(self.dates>='2016-01-01')&(self.dates<='2021-12-31');v=self.values[history][:,self.bottom];days=self.dates[history];self.thresholds={}
  for q in [.9,.95]:self.thresholds[q]=np.stack([np.maximum(np.quantile(v[days.dayofweek==d],q,axis=0),1.) for d in range(7)])
  starts=np.flatnonzero((self.dates>='2016-01-01')&(self.dates+pd.Timedelta(days=6)<='2021-12-31')&(self.dates.dayofweek==0));weekly=np.array([self.values[i:i+7,self.bottom].sum() for i in starts]);self.week_high=float(np.quantile(weekly,.9));self.grade=np.quantile(weekly,[.75,.9]);self.budget=self.week_high;self.risk_airports=np.argsort(-v.mean(0),kind='stable')[:10]
  self.concurrent={q:max(1,int(np.ceil(np.quantile((v>self.thresholds[q][days.dayofweek]).sum(1),.9)))) for q in [.9,.95]}
  self.groups={level:(np.flatnonzero(self.levels==level),self.s[np.flatnonzero(self.levels==level)]) for level in ['state','region']}
  if any(not np.array_equal(inc.sum(0),np.ones(len(self.bottom))) for _,inc in self.groups.values()):raise ValueError('Groups do not partition airports')
  save_npz(self.a.output/'thresholds.npz',airport_weekday_q90=self.thresholds[.9],airport_weekday_q95=self.thresholds[.95],nodes=self.nodes[self.bottom],weekly_grade_thresholds=self.grade,weekly_high_threshold=np.array(self.week_high),budget=np.array(self.budget),historical_top10_airports=self.risk_airports)
  dump(self.a.output/'protocol_ko.json',PROTOCOL_KO)
 def tau(self,ids,q):return self.thresholds[q][np.array([self.dates[i:i+28].dayofweek for i in ids])]
 def emit(self,tags,task,param,**metrics):self.rows.append(dict(**tags,task=task,parameter=param,**metrics))
 def evaluate(self,model,structure,p,method='MinT-S'):
  for period,mask in self.period_masks.items():
   y=self.actual[mask];pred=np.maximum(p[mask],0);ids=self.ids[mask]
   self.negative.append(dict(model=model,structure=structure,method=method,period=period,negative_count=int((p[mask]<0).sum()),negative_mass=float(-np.minimum(p[mask],0).sum()),total_records=int(p[mask].size),zero_predicted_weeks=int((pred.reshape(len(pred),4,7,len(self.bottom)).sum((2,3))==0).sum())))
   for quantile in [.9,.95]:
    tags=dict(model=model,structure=structure,method=method,period=period,high_quantile=quantile);tau=self.tau(ids,quantile);actualhigh=y>tau;ph=pred>tau;excess=np.maximum(y-tau,0);normalized=np.maximum(y/tau-1,0);prisk=np.maximum(pred/tau-1,0)
    for budget in [.05,.1,.2]:
     score,_=review_metrics(y,pred,tau,budget);self.emit(tags,'01_review_list',str(budget),**score)
    for k in [5,10,20]:
     counts=dict(tp=0,fp=0,fn=0,tn=0);miss=0.;overlap=0;useful=0
     for a,e,forecast,pe in zip(actualhigh,excess,ph,prisk):
      chosen=risk_order(forecast.sum(0),pe.sum(0))[:k];oracle=risk_order(a.sum(0),(e/np.maximum(tau[0],1)).sum(0))[:k];selected=np.zeros_like(a);selected[:,chosen]=True;r=event_counts(a,selected)
      for key in counts:counts[key]+=r[key]
      miss+=e[~selected].sum();overlap+=len(set(chosen)&set(oracle));useful+=int(a[:,chosen].any(0).sum())
     self.emit(tags,'02_airport_topk',str(k),**counts,recall=rate(counts['tp'],counts['tp']+counts['fn']),topk_overlap=rate(overlap,len(y)*k),selected_airport_precision=rate(useful,len(y)*k),missed_excess=miss,missed_excess_rate=rate(miss,excess.sum()))
    yw=y.reshape(len(y),4,7,len(self.bottom)).sum(2);pw=pred.reshape(len(pred),4,7,len(self.bottom)).sum(2);yt=yw.sum(2);pt=pw.sum(2)
    for k in [1,2]:
     chosen=np.stack([top_mask(v,k) for v in pt]);true=yt>self.week_high;score=event_counts(true,chosen);# Highest actual week is used only for evaluation.
     self.emit(tags,'03_week_priority',str(k),**score,peak_week_capture=float(np.mean([bool(sel[np.argmax(v)]) for sel,v in zip(chosen,yt)])),review_weeks=int(chosen.sum()))
    self.emit(tags,'04_first_warning','review10pct_full4issues',**first_warning(y,pred,tau,ids,self.dates))
    c=self.concurrent[quantile];self.emit(tags,'05_concurrent',f'at_least_{c}_airports',**event_counts(actualhigh.sum(2)>=c,ph.sum(2)>=c),actual_concurrent_days=int((actualhigh.sum(2)>=c).sum()),predicted_concurrent_days=int((ph.sum(2)>=c).sum()))
    for level,(ix,inc) in self.groups.items():
     for k in ([5,10] if level=='state' else [1,2]):
      k=min(k,len(ix));tp=0;fn=0;selectedairports=0;omitted=0;miss=0.;overlap=0
      for a,e,forecast,pe in zip(actualhigh,excess,ph,prisk):
       chosen=risk_order(forecast.sum(0)@inc.T,pe.sum(0)@inc.T)[:k];oracle=risk_order(a.sum(0)@inc.T,e.sum(0)@inc.T)[:k];covered=inc[chosen].sum(0)>0;tp+=int(a[:,covered].sum());fn+=int(a[:,~covered].sum());miss+=e[:,~covered].sum();omitted+=int((a.any(0)&~covered).sum());selectedairports+=int(covered.sum());overlap+=len(set(chosen)&set(oracle))
      self.emit(tags,'06_group_priority',f'{level}_{k}',tp=tp,fn=fn,recall=rate(tp,tp+fn),missed_excess=miss,missed_excess_rate=rate(miss,excess.sum()),selected_airports_mean=selectedairports/len(y),omitted_high_airports_per_origin=omitted/len(y),actual_topgroup_overlap=rate(overlap,len(y)*k))
    actualgrade=np.searchsorted(self.grade,yt,side='right');decision=np.searchsorted(self.grade,pt,side='right')
    for cost in [2,5]:self.emit(tags,'07_readiness',f'under{cost}_over1',mean_loss=float((cost*np.maximum(actualgrade-decision,0)+np.maximum(decision-actualgrade,0)).mean()),undergrade_rate=float((decision<actualgrade).mean()),overgrade_rate=float((decision>actualgrade).mean()),accuracy=float((decision==actualgrade).mean()))
    shares=np.divide(pw,pt[:,:,None],out=np.full_like(pw,1/len(self.bottom)),where=pt[:,:,None]>0)
    for mode in ['fixed_same_budget','forecast_sized_common_cap']:
     spent=np.full_like(pt,self.budget) if mode=='fixed_same_budget' else np.minimum(pt,self.budget);allocation=spent[:,:,None]*shares;under=np.maximum(yw-allocation,0);over=np.maximum(allocation-yw,0);unassigned=self.budget-spent;total_under=under.sum();riskden=yw[:,:,self.risk_airports].sum()
     self.emit(tags,'08_budget_allocation',mode,shortage_movements=float(total_under),shortage_pct=100*total_under/yw.sum(),allocated_unused_movements=float(over.sum()),unassigned_capacity=float(unassigned.sum()),budget_cap=float(self.budget),spent_mean=float(spent.mean()),risk_top10_shortage_pct=100*under[:,:,self.risk_airports].sum()/riskden,scenario_loss_pct=100*(total_under+.25*(over.sum()+unassigned.sum()))/yw.sum())
    for mode,penalty in [('hold',0.),('always',.01),('always',.05),('gated',.01),('gated',.05)]:
     previous=None;changes=added=tpnew=lost=0;loss=0.;miss=0.;steps=0
     for i,(forecast,threshold,a,actualrisk) in enumerate(zip(pred,tau,actualhigh,normalized)):
      if i and ids[i]-ids[i-1]!=7:previous=None
      old=previous[7:].copy() if previous is not None else None;plan,nchange,nadd=revision_decision(forecast,threshold,previous,mode,penalty)
      if old is not None:
       steps+=1;changes+=nchange;added+=nadd;tpnew+=int((a[:21]&plan[:21]&~old).sum());lost+=int((a[:21]&old&~plan[:21]).sum());short=float(actualrisk[:21][~plan[:21]].sum());miss+=short;loss+=short+penalty*nchange
      previous=plan
     self.emit(tags,'09_plan_revision',f'{mode}_{penalty}',decision_updates=steps,changed_items=changes,added_items=added,newly_captured_high_days=tpnew,lost_high_days=lost,missed_normalized_excess=miss,scenario_loss=loss,loss_per_update=rate(loss,steps))
    under=np.maximum(y-pred,0);over=np.maximum(pred-y,0)
    for cost in [2,5]:self.emit(tags,'10_large_underprediction',f'under{cost}_over1',airport_wape_pct=100*np.abs(y-pred).sum()/y.sum(),total_weekly_wape_pct=100*np.abs(pt-yt).sum()/yt.sum(),high_day_under_pct=100*under[actualhigh].sum()/y[actualhigh].sum() if actualhigh.any() else np.nan,high_day_under_mean=float(under[actualhigh].mean()) if actualhigh.any() else np.nan,high_day_under_p95=float(np.quantile(under[actualhigh],.95)) if actualhigh.any() else np.nan,max_airport_day_shortage=float(under.max()),max_daily_all_airport_shortage=float(under.sum(2).max()),asymmetric_loss_pct=100*(cost*under.sum()+over.sum())/y.sum())
 def select(self,m,base):
  source,_,candidate,_,_=self.full.config(m);cal=self.z(source/'base'/m/f'candidate_{candidate}'/'calibration.npz');ci=cal['ids'];y=np.stack([self.values[i:i+28,self.bottom] for i in ci]);train=self.dates[ci]<='2022-06-30';validation=(self.dates[ci]>='2022-07-01')&(self.dates[ci+27]<='2022-12-31');tau=self.tau(ci[validation],.9)
  if not train.any() or not validation.any() or self.dates[ci[train]].max()>=self.dates[ci[validation]].min():raise ValueError('Selection chronology')
  scores={};projections={};diagnostics=[]
  for k,include in STRUCTURES.items():
   ix=np.flatnonzero(np.isin(self.levels,include));error=self.values[ci[train]][:,ix]-cal['prediction'][train,0][:,ix];w,_,audit=shrink_covariance(error);p=mint_projection(self.s[ix],w);loc=pd.Index(ix).get_indexer(self.bottom);q=np.maximum(cal['prediction'][validation][:,:,ix]@p[loc].T,0);scores[k]=objective_scores(y[validation],q,tau);projections[k]=(ix,p,loc);path=self.a.output/'selection_matrices'/m/f'{k}.npz';path.parent.mkdir(parents=True,exist_ok=True);save_npz(path,P=p,W=w,node_indices=ix,calibration_ids=ci[train]);diagnostics.append(dict(model=m,structure=k,calibration_origins=int(train.sum()),validation_origins=int(validation.sum()),fit_h1_last_target=str(self.dates[ci[train]].max().date()),selection_first_target=str(self.dates[ci[validation]].min().date()),selection_last_target=str(self.dates[ci[validation]+27].max().date()),**audit,**scores[k]))
  choices=[]
  for objective in ['Total','Airport']:
   choice,feasible=choose_structure(scores,objective);choices.append(dict(task='11_objective_selection',objective=objective,epsilon_pp=None,chosen=choice,feasible='|'.join(feasible)))
  for epsilon in [0.,.1,.5]:
   choice,feasible=choose_structure(scores,'Total',epsilon);choices.append(dict(task='12_airport_guardrail',objective='Total',epsilon_pp=epsilon,chosen=choice,feasible='|'.join(feasible)))
  # Persist selection BEFORE accessing any held-out-period score for these choices.
  dump(self.a.output/'choices'/f'{m}.json',dict(model=m,selection_data_end='2022-12-25',scores={k:{name:(float(value) if np.isfinite(value) else None) for name,value in row.items()} for k,row in scores.items()},choices=choices))
  self.audit.extend(diagnostics)
  held={}
  for k,(ix,p,loc) in projections.items():
   q=np.maximum(base[:,:,ix]@p[loc].T,0)
   for period,mask in self.period_masks.items():held[(k,period)]=objective_scores(self.actual[mask],q[mask],self.tau(self.ids[mask],.9))
  for c in choices:
   self.selection_rows.append(dict(model=m,**c))
   for period in self.period_masks:
    actual=held[(c['chosen'],period)];minimal=held[('2',period)];full=held[('4',period)]
    self.selection_metrics.append(dict(model=m,period=period,**c,**actual,total_gain_vs_minimal_pp=minimal['total_weekly_wape_pct']-actual['total_weekly_wape_pct'],total_gain_vs_full_pp=full['total_weekly_wape_pct']-actual['total_weekly_wape_pct'],total_loss_gain_vs_minimal_pp=minimal['total_asymmetric_loss_pct']-actual['total_asymmetric_loss_pct'],total_loss_gain_vs_full_pp=full['total_asymmetric_loss_pct']-actual['total_asymmetric_loss_pct'],airport_change_vs_minimal_pp=actual['airport_wape_pct']-minimal['airport_wape_pct'],missed_excess_gain_vs_minimal=minimal['missed_excess_rate']-actual['missed_excess_rate'],missed_excess_gain_vs_full=full['missed_excess_rate']-actual['missed_excess_rate'],guardrail_holds=bool(actual['airport_wape_pct']<=minimal['airport_wape_pct']+c['epsilon_pp']+1e-12) if c['epsilon_pp'] is not None else None))
  self.held_baselines.extend(dict(model=m,period=period,structure=k,**metrics) for (k,period),metrics in held.items())
 def run(self):
  self.prepare();self.held_baselines=[]
  for number,m in enumerate(MODELS,1):
   print(f'[{number}/11] scenarios {m}',flush=True);base=self.z(self.a.full/'base'/m/'forecasts.npz')['prediction']
   for k in STRUCTURES:
    z=self.z(self.a.full/m/'weekly'/k/'forecasts.npz');ix=z['node_indices'];loc=pd.Index(ix).get_indexer(self.bottom)
    if not np.array_equal(z['ids'],self.ids) or (loc<0).any():raise ValueError('Forecast metadata mismatch')
    self.evaluate(m,k,z['MinT-S'][:,:,loc])
   if m in ['ets_ana_weekly','sarima_auto_weekly']:self.evaluate(m,'BU',base[:,:,self.bottom],'Bottom-Up')
   self.select(m,base)
   self.save()
  self.finish()
 def save(self):
  for name,rows in [('scenario_metrics',self.rows),('negative_audit',self.negative),('frozen_choices',self.selection_rows),('selection_period_metrics',self.selection_metrics),('early_calibration_audit',self.audit),('early_matrix_fixed_baselines',self.held_baselines)]:pd.DataFrame(rows).to_csv(self.a.output/(name+'.csv'),index=False)
 def finish(self):
  d=pd.DataFrame(self.rows);main=d[d.high_quantile==.9].copy();primary={'01_review_list':'0.1','02_airport_topk':'10','03_week_priority':'1','04_first_warning':'review10pct_full4issues','06_group_priority':'state_5','07_readiness':'under2_over1','08_budget_allocation':'fixed_same_budget','09_plan_revision':'gated_0.05','10_large_underprediction':'under2_over1'};keep=np.array([str(r.parameter)==primary.get(r.task,str(r.parameter)) for r in main.itertuples(index=False)]);main=main[keep];main.to_csv(self.a.output/'primary_scenarios.csv',index=False)
  dump(self.a.output/'limitations_ko.json',dict(scope='12개 아이디어는 운영 효과가 아니라 고정 예측을 이용한 판단 시나리오의 파일럿이다.',caveats=['①~③·⑤~⑩은 발행-시차별 중첩 관측을 사용하며 고유 사건 수가 아님. ④만 네 번의 발행 기회가 있는 대상일을 중복 제거한다.','실제 고수요 임계값·비용·준비 예산은 모두 가정. 실제 초과수요·관제부하·직원수·지연을 관측하지 않았다.','⑪·⑫는 26개 상반기 오차로 shrinkage 행렬을 추정하는 별도 소표본 선택 실험이다. 주 연구의 48개 전체 행렬과 구분한다.','2022년 하반기는 모델 선택 자료이며 최종 성능 근거는 Test와 후속기간이다. Test·후속을 이미 열람했다는 이력 유지.','목표별 선택은 Total·Airport 목표를 외부에서 지정하는 비교다. 목표를 주별로 자동 전환하는 정책은 구현하지 않았다.','훈련기간의 코로나·공항 변화 등 역사적 구성은 임계값에 영향을 줄 수 있다. q90/q95 민감도로도 모든 비정상성을 제거하지 못한다.','표본 공항 그룹은 실제 ACC·공역 흐름·네트워크 제약이 아니다.']))
  self.figures()
 def figures(self):
  import matplotlib
  matplotlib.use('Agg');import matplotlib.pyplot as plt
  d=pd.DataFrame(self.rows);f=d[(d.high_quantile==.9)&(d.task=='01_review_list')&(d.parameter=='0.1')];fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
  for ax,period,title in zip(axes,['main_test','followup_2026'],['Test 2023–2025','Follow-up 2026']):
   g=f[(f.period==period)&(f.method=='MinT-S')];pivot=g.pivot(index='model',columns='structure',values='recall').reindex(MODELS);x=np.arange(len(MODELS))
   for k,marker in [('2','o'),('3-state','^'),('3-region','s'),('4','D')]:ax.plot(x,100*pivot[k],marker=marker,lw=.7,ms=4,label=LABELS[k])
   ax.set_xticks(x,MODELS,rotation=75,fontsize=7);ax.set(title=title,ylabel='High-demand day recall at 10% review budget (%)');ax.grid(alpha=.2)
  axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(self.a.output/'review_recall.png',dpi=180);fig.savefig(self.a.output/'review_recall.pdf');plt.close(fig)

def parse(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--full',type=Path,default=ROOT/'outputs/atm_full_period_all11_2026Sep_v1');p.add_argument('--periods',type=Path,default=ROOT/'outputs/atm_test2023_2025_followup2026_20261123_all11');p.add_argument('--output',type=Path,default=ROOT/'outputs/atm_decision_scenarios_20261201');return p.parse_args(argv)
def main():
 a=parse();a.output.mkdir(parents=True,exist_ok=True)
 with (a.output/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);protocol={k:str(v.resolve()) for k,v in vars(a).items()};protocol['script_sha256']=sha(Path(__file__));snapshot=a.output/'protocol.json';marker=a.output/'completion.json'
  if snapshot.exists() and json.loads(snapshot.read_text())!=protocol:raise ValueError('Changed protocol: use new output')
  if marker.exists():
   d=json.loads(marker.read_text())
   for p,h in {**d['source_sha256'],**d['artifact_sha256']}.items():
    if sha(Path(p))!=h:raise ValueError('Changed completed file: '+p)
   print('Skip completed:',a.output);return
  dump(snapshot,protocol);dump(a.output/'predeclared_protocol_ko.json',PROTOCOL_KO);r=Scenarios(a);r.run()
  for p,h in r.sources.items():
   if sha(Path(p))!=h:raise ValueError('Changed source: '+p)
  artifacts={str(p.resolve()):sha(p) for p in a.output.rglob('*') if p.is_file() and p.name not in ['completion.json','.run.lock']};dump(marker,dict(status='complete',source_sha256=r.sources,artifact_sha256=artifacts,forecaster_training=False,new_base_inference=False));print('Completed:',a.output,flush=True)
if __name__=='__main__':main()
