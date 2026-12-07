#!/usr/bin/env python3
"""Independent checks and concise comparison tables for the twelve planning-proxy scenarios."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];SRC=ROOT/'outputs/atm_decision_scenarios_20261201';FULL=ROOT/'outputs/atm_full_period_all11_2026Sep_v1';PERIODS=ROOT/'outputs/atm_test2023_2025_followup2026_20261123_all11';OUT=SRC/'summary'
STRUCTURES=['2','3-state','3-region','4']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=True);inputs={};checks=[]
 def track(p):p=Path(p).resolve();inputs[str(p)]=sha(p);return p
 def csv(p):return pd.read_csv(track(p))
 def z(p):
  with np.load(track(p),allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
 def check(name,condition,**tags):
  if not bool(condition):raise ValueError(name+str(tags))
  checks.append(dict(check=name,passed=True,**tags))
 done=json.loads(track(SRC/'completion.json').read_text());check('completed',done['status']=='complete')
 for path,h in done['artifact_sha256'].items():check('artifact_sha256',sha(Path(path))==h,path=path)
 d=csv(SRC/'scenario_metrics.csv');sel=csv(SRC/'selection_period_metrics.csv');audit=csv(SRC/'early_calibration_audit.csv');base=csv(SRC/'early_matrix_fixed_baselines.csv');choices=csv(SRC/'frozen_choices.csv');t=z(SRC/'thresholds.npz');h=z(FULL/'hierarchy.npz');actual=z(FULL/'actuals.npz');catalog=csv(PERIODS/'period_origins.csv');dates=pd.DatetimeIndex(h['dates']);y=actual['actual'][:,:,h['bottom_indices']];ids=actual['ids'];models=list(d[d.method=='MinT-S'].model.drop_duplicates())
 check('all_models',len(models)==11);check('all_tasks',len(d.task.unique())==10 and set(sel.task.unique())=={'11_objective_selection','12_airport_guardrail'})
 def tau(indices,q):return t['airport_weekday_q90' if q==.9 else 'airport_weekday_q95'][np.array([dates[i:i+28].dayofweek for i in indices])]
 ceilings=[]
 for period in ['main_test','followup_2026']:
  mask=(catalog.period==period).to_numpy();n=int(mask.sum());ym=y[mask];im=ids[mask]
  for q in [.9,.95]:
   threshold=tau(im,q);events=ym>threshold
   f=d[(d.period==period)&(d.high_quantile==q)];rows=f[f.task=='01_review_list']
   for r in rows.itertuples(index=False):
    b=int(np.ceil(float(r.parameter)*28*71));check('equal_review_budget',r.review_items==n*b and r.tp+r.fp==n*b,model=r.model,period=period,budget=r.parameter);check('review_actual_event_count',r.tp+r.fn==int(events.sum()),model=r.model,period=period)
   for fraction in [.05,.1,.2]:
    b=int(np.ceil(fraction*28*71));ceiling=np.minimum(events.sum((1,2)),b).sum()/events.sum();ceilings.append(dict(period=period,high_quantile=q,fraction=fraction,actual_high_days=int(events.sum()),actual_airport_day_items=int(events.size),event_prevalence=float(events.mean()),review_items=n*b,oracle_recall_fixed_budget=ceiling))
   targets=im[:,None]+np.arange(28)[None,:];unique,counts=np.unique(targets,return_counts=True);eligible=unique[counts==4];actual_events=0
   for day in eligible:
    i,lead=np.where(targets==day);actual_events+=int(events[i[0],lead[0]].sum())
   for r in f[f.task=='04_first_warning'].itertuples(index=False):check('warning_exposure_and_unique_events',r.eligible_target_days==len(eligible) and r.actual_high_days==actual_events and r.detected_high_days+r.missed_high_days==actual_events,model=r.model,period=period)
 for r in d[d.task=='09_plan_revision'].itertuples(index=False):
  penalty=float(r.parameter.rsplit('_',1)[1]);check('revision_equal_daily_budget',np.isclose(r.changed_items,2*r.added_items),model=r.model,period=r.period);check('revision_cost_identity',np.isclose(r.scenario_loss,r.missed_normalized_excess+penalty*r.changed_items),model=r.model,period=r.period)
 for r in d[(d.task=='08_budget_allocation')&(d.parameter=='fixed_same_budget')].itertuples(index=False):check('same_budget',np.isclose(r.spent_mean,float(t['budget'])) and r.unassigned_capacity==0,model=r.model,period=r.period)
 check('chronological_selection_counts',(audit.calibration_origins==26).all() and (audit.validation_origins==22).all());check('chronological_selection_dates',(pd.to_datetime(audit.fit_h1_last_target)<pd.to_datetime(audit.selection_first_target)).all() and (pd.to_datetime(audit.selection_last_target)<pd.Timestamp('2023-01-01')).all())
 # Independently apply saved early matrices and reconstruct selected-policy evaluation losses.
 for m in models:
  pred=z(FULL/'base'/m/'forecasts.npz')['prediction']
  for k in STRUCTURES:
   mat=z(SRC/'selection_matrices'/m/(k+'.npz'));ix=mat['node_indices'];p=mat['P'];s=h['summing_matrix'][ix];check('early_projection_coherence',np.allclose(p@s,s,atol=1e-6),model=m,structure=k);loc=pd.Index(ix).get_indexer(h['bottom_indices']);qpred=np.maximum(pred[:,:,ix]@p[loc].T,0)
   for period in ['main_test','followup_2026']:
    mask=(catalog.period==period).to_numpy();a=y[mask];q=qpred[mask];n=len(a);tot=a.reshape(n,4,7,71).sum((2,3));est=q.reshape(n,4,7,71).sum((2,3));threshold=tau(ids[mask],.9);truth=a>threshold;excess=np.maximum(a-threshold,0);miss=0.
    for forecast,e in zip(q/threshold,excess):
     order=np.argsort(-forecast.ravel(),kind='stable');chosen=np.zeros(forecast.size,bool);chosen[order[:int(np.ceil(.1*forecast.size))]]=True;miss+=e.ravel()[~chosen].sum()
    vals=dict(total_weekly_wape_pct=100*np.abs(est-tot).sum()/tot.sum(),total_asymmetric_loss_pct=100*(2*np.maximum(tot-est,0).sum()+np.maximum(est-tot,0).sum())/tot.sum(),airport_wape_pct=100*np.abs(q-a).sum()/a.sum(),missed_excess_rate=miss/excess.sum())
    r=base[(base.model==m)&(base.structure==k)&(base.period==period)].iloc[0]
    for metric,value in vals.items():check('early_baseline_metric_replay',np.isclose(value,r[metric],atol=1e-9),model=m,structure=k,period=period,metric=metric)
 # Choices must be optimal on their pre-Test selection table, not on evaluation rows.
 for r in choices.itertuples(index=False):
  scores=audit[audit.model==r.model].set_index('structure');feasible=STRUCTURES if r.task=='11_objective_selection' else [k for k in STRUCTURES if scores.loc[k,'airport_wape_pct']<=scores.loc['2','airport_wape_pct']+r.epsilon_pp+1e-12];key=('total_asymmetric_loss_pct' if r.task=='11_objective_selection' else 'total_weekly_wape_pct') if r.objective=='Total' else 'missed_excess_rate';selected=min(feasible,key=lambda k:(scores.loc[k,key],STRUCTURES.index(k)));check('choice_from_2022_only',selected==r.chosen,model=r.model,task=r.task)
 for r in sel.itertuples(index=False):
  chosen=base[(base.model==r.model)&(base.period==r.period)&(base.structure==r.chosen)].iloc[0];minimal=base[(base.model==r.model)&(base.period==r.period)&(base.structure=='2')].iloc[0]
  check('selected_metrics_match_frozen_choice',np.isclose(chosen.total_weekly_wape_pct,r.total_weekly_wape_pct) and np.isclose(chosen.missed_excess_rate,r.missed_excess_rate),model=r.model,period=r.period,task=r.task)
  if r.task=='12_airport_guardrail':check('future_guardrail_flag',str(r.guardrail_holds).lower()==str(bool(chosen.airport_wape_pct<=minimal.airport_wape_pct+r.epsilon_pp+1e-12)).lower(),model=r.model,period=r.period)
 ceilings=pd.DataFrame(ceilings);ceilings.to_csv(OUT/'review_budget_context.csv',index=False)
 definitions={'01_review_list':('0.1','recall',False),'02_airport_topk':('10','recall',False),'03_week_priority':('1','recall',False),'04_first_warning':('review10pct_full4issues','recall_lead14',False),'05_concurrent':(None,'f1',False),'06_group_priority':('state_5','recall',False),'07_readiness':('under2_over1','mean_loss',True),'08_budget_allocation':('fixed_same_budget','shortage_pct',True),'09_plan_revision':('gated_0.05','loss_per_update',True),'10_large_underprediction':('under2_over1','asymmetric_loss_pct',True)}
 primary=[];comparisons=[]
 for task,(param,metric,lower) in definitions.items():
  f=d[(d.task==task)&(d.high_quantile==.9)].copy()
  if param is not None:f=f[f.parameter==param]
  if task=='05_concurrent':f['f1']=2*f.tp/(2*f.tp+f.fp+f.fn)
  for period in ['main_test','followup_2026']:
   g=f[f.period==period];best=g.sort_values(metric,ascending=lower,kind='stable').iloc[0];primary.append(dict(task=task,period=period,metric=metric,lower_is_better=lower,best_model=best.model,best_structure=best.structure,best_method=best.method,best_value=best[metric],scope='posthoc descriptive minimum/maximum; not a validated choice policy'))
   for m in models:
    z=g[(g.model==m)&(g.method=='MinT-S')].set_index('structure');minimal=z.loc['2',metric]
    for k in ['3-state','3-region','4']:comparisons.append(dict(task=task,period=period,model=m,structure=k,metric=metric,minimal_value=minimal,value=z.loc[k,metric],gain=(minimal-z.loc[k,metric]) if lower else (z.loc[k,metric]-minimal)))
 pd.DataFrame(primary).to_csv(OUT/'primary_scenario_overview.csv',index=False);pd.DataFrame(comparisons).to_csv(OUT/'within_model_comparison.csv',index=False)
 event=d[(d.task=='01_review_list')&(d.parameter=='0.1')&(d.high_quantile==.9)].merge(ceilings[(ceilings.high_quantile==.9)&(ceilings.fraction==.1)][['period','event_prevalence','oracle_recall_fixed_budget']],on='period',validate='many_to_one');event['fraction_oracle_recall']=event.recall/event.oracle_recall_fixed_budget;event.to_csv(OUT/'review_recall_with_budget_ceiling.csv',index=False)
 guards=sel[(sel.task=='12_airport_guardrail')&(sel.epsilon_pp==.1)];guards.to_csv(OUT/'primary_airport_guardrail.csv',index=False)
 pd.DataFrame(checks).to_csv(OUT/'verification_checks.csv',index=False)
 status=dict(status='passed',checks=len(checks),forecaster_training=False,new_base_inference=False,scope='source artifact hashes; equal review budgets; first-warning exposure; revision-cost and same-budget identities; early projection and held-out score replay; calibration-only selection and future guardrail flags')
 (OUT/'verification.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n');artifacts={str(p.resolve()):sha(p) for p in OUT.glob('*') if p.name!='completion.json'};(OUT/'completion.json').write_text(json.dumps(dict(status='complete',source_sha256=inputs,artifact_sha256=artifacts),ensure_ascii=False,indent=2)+'\n');print(status)
if __name__=='__main__':main()
