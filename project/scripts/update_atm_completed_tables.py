#!/usr/bin/env python3
"""Populate the current ATM tables from completed forecasts (no fitting or TeX build)."""
from pathlib import Path
import csv, hashlib, json, re, shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'docs/paper_ATM'
COMBINED=ROOT/'outputs/prospective_atm_selected_12_combined'
ANALYSIS=ROOT/'outputs/atm_structure_events_selected_12_v2'
TD=ROOT/'outputs/atm_top_down_selected_11_v1'
RECOVERY=ROOT/'outputs/seed_metric_recovery_20261110'
MODELS=[('seasonal_naive_364','Seasonal naive'),('ets_ana_weekly','ETS'),('sarima_auto_weekly','SARIMA'),('ridge','Ridge'),('lasso','Lasso'),('xgboost','XGBoost'),('lstm','LSTM'),('linear','Linear'),('nlinear','NLinear'),('dlinear','DLinear'),('olinear','OLinear'),('timemixer','TimeMixer')]
LEARNED=MODELS[1:]
STRUCTURES=['2_airport_europe','3_airport_state_europe','3_airport_region_europe','4_full']
STATS=['wape_pct','mae','rmse']
SOURCES={}
RAW=[]

def source(path):
 path=Path(path);SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest();return path

def read(path):
 return list(csv.DictReader(source(path).open()))

def one(rows,**query):
 matches=[r for r in rows if all(r[k]==v for k,v in query.items())]
 if len(matches)!=1:raise ValueError((query,len(matches)))
 return matches[0]

def fmt(x,d=2):
 if abs(float(x))<.5*10**(-d):x=0.
 return f'{float(x):.{d}f}'

def best(values):
 vmin=min(values)
 return [r'\textbf{'+fmt(v)+'}' if abs(v-vmin)<=1e-8 else fmt(v) for v in values]

def gain(x):
 return r'\wapegain{'+f'{0.0 if abs(x)<.0005 else x:+.3f}'+'}'

def table(name,caption,label,align,heads,rows):
 lines=[r'\begin{table}[htbp]',r'\centering\footnotesize',r'\setlength{\tabcolsep}{3.5pt}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\fitbox{\begin{tabular}{'+align+'}',r'\toprule']+heads+[r'\midrule']+[' & '.join(row)+r' \\' for row in rows]+[r'\bottomrule',r'\end{tabular}}',r'\end{table}']
 (PAPER/'tables'/name).write_text('\n'.join(lines)+'\n')



def mint_best_gap(values):
 """Unsigned Best/MinT-S gap, compact two decimals; dash for an actual best tie."""
 delta=values[-1]-min(values)
 if abs(delta)<=1e-8:return '-'
 return fmt(delta).replace('-0.','-.').removeprefix('0')

def minimal_table(levels,td):
 def value(m,l,method):
  return float(one(levels,model=m,structure=STRUCTURES[0],method=method,level=l,lead='all')['wape_pct'])
 rows=[]
 for m,name in LEARNED:
  # Start each group with the method preserving that level's own Base forecast.
  a=[value(m,'airport','Bottom-Up'),float(one(td,model=m,information='base',structure=STRUCTURES[0],method='TD',level='airport',lead='all')['wape_pct'])]+[value(m,'airport',x) for x in ['OLS','WLS','MinT-S']]
  e=[float(one(td,model=m,information='base',structure=STRUCTURES[0],method='TD',level='europe',lead='all')['wape_pct'])]+[value(m,'europe',x) for x in ['Bottom-Up','OLS','WLS','MinT-S']]
  assert abs(a[0]-value(m,'airport','Unreconciled'))<1e-8
  assert abs(e[0]-value(m,'europe','Unreconciled'))<1e-8
  rows.append([name]+best(a)+[mint_best_gap(a)]+best(e)+[mint_best_gap(e)])
  RAW.append({'table':'minimal','model':m,'airport':a,'europe':e,'airport_best_mint_gap':a[-1]-min(a),'europe_best_mint_gap':e[-1]-min(e)})
 table('minimal.tex','Airport--Europe 2계층 보정 WAPE와 최선 대비 MinT-S 차이','tab:minimal','lrrrrrrrrrrrr',[r' & \multicolumn{6}{c}{Airport} & \multicolumn{6}{c}{Europe} \\',r'\cmidrule(lr){2-7}\cmidrule(lr){8-13}',r'모형 & BU & TD & OLS & WLS & MinT-S & Gap & TD & BU & OLS & WLS & MinT-S & Gap \\'],rows)



def airport_hierarchy_tables(airport):
 """Pair identical airport IDs against two-level MinT-S; use saved metrics only."""
 summaries=[];main_rows=[];details={k:[] for k in STRUCTURES[1:]}
 for m,name in LEARNED:
  subsets={k:{x['airport']:float(x['wape_pct']) for x in airport if x['model']==m and x['structure']==k and x['method']=='MinT-S'} for k in STRUCTURES}
  assert all(len(x)==71 for x in subsets.values())
  records=[]
  for k in STRUCTURES[1:]:
   assert set(subsets[k])==set(subsets[STRUCTURES[0]])
   gs=np.array([subsets[STRUCTURES[0]][i]-subsets[k][i] for i in sorted(subsets[k])])
   plus=int((gs>1e-8).sum());minus=int((gs < -1e-8).sum());zero=int((np.abs(gs)<=1e-8).sum())
   assert plus+minus+zero==71
   q1,median,q3=map(float,np.percentile(gs,[25,50,75],method='linear'))
   rec=dict(model=m,structure=k,improved=plus,worsened=minus,unchanged=zero,improved_pct=100*plus/71,q1_pp=q1,median_pp=median,q3_pp=q3)
   summaries.append(rec);records.append(rec)
   details[k].append([name,str(plus),str(minus),str(zero),fmt(q1,3),fmt(median,3),fmt(q3,3)])
  cells=[]
  for r in records:
   v=f"{r['improved']} ({r['improved_pct']:.2f}\\%)"
   if r['improved']==max(x['improved'] for x in records):v=r'\textbf{'+v+'}'
   cells.extend([v,str(r['worsened']),fmt(r['median_pp'],3)])
  main_rows.append([name]+cells)
 table('heterogeneity.tex','2계층 MinT-S 대비 계층 확장의 공항별 효과','tab:heterogeneity','lrrrrrrrrr',[
  r' & \multicolumn{3}{c}{3-State} & \multicolumn{3}{c}{3-Region} & \multicolumn{3}{c}{4계층} \\',
  r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
  r'모형 & 개선 (\%) & 악화 & 중앙값 & 개선 (\%) & 악화 & 중앙값 & 개선 (\%) & 악화 & 중앙값 \\'],main_rows)
 for k,suffix,title in zip(STRUCTURES[1:],['state','region','full'],['3-State','3-Region','4계층']):
  table('a_airport_hierarchy_'+suffix+'.tex','2계층 대비 '+title+'의 공항별 개선량 분포','tab:app-airport-'+suffix,'lrrrrrr',[
   r'모형 & 개선 & 악화 & 동일 & Q1 & 중앙값 & Q3 \\'],details[k])
 out=PAPER/'airport_hierarchy_comparison.csv'
 with out.open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
 return summaries


def main():
 for path in [ANALYSIS/'verification.json',ANALYSIS/'independent_verification.json',TD/'verification.json']:
  assert json.loads(source(path).read_text())['status']=='passed',path
 assert json.loads(source(COMBINED/'completion.json').read_text())['status']=='complete'
 base=read(COMBINED/'metrics.csv');levels=read(ANALYSIS/'level_metrics.csv');airport=read(ANALYSIS/'airport_metrics.csv');ci=read(ANALYSIS/'bootstrap_intervals.csv');td=read(TD/'level_metrics.csv')
 with np.load(source(COMBINED/'hierarchy.npz')) as h:
  names=h['nodes'].astype(str);lev=h['levels'].astype(str)
 assert list(lev).count('airport')==71
 def bm(m,l,k):
  return float(one(base,model=m,information='base',method='Unreconciled',level=l,group='all')[k])
 def lm(m,k,l,method='MinT-S'):
  return float(one(levels,model=m,structure=k,method=method,level=l,lead='all')['wape_pct'])
 # Replay base metrics from saved actuals and forecast arrays for every model and level.
 seed_stats={};replay=[];summary_rows=[]
 for m,name in MODELS:
  with np.load(source(COMBINED/'test'/m/'forecasts.npz')) as z:
   y=z['actual'];p=z['base__Unreconciled'];ids=z['ids']
  assert y.shape==p.shape==(166,28,103) and np.isfinite(p).all()
  for l in ['airport','state','region','europe']:
   ix=np.flatnonzero(lev==l);yy=y[:,:,ix];e=p[:,:,ix]-yy
   vals=[100*np.abs(e).sum()/np.abs(yy).sum(),np.abs(e).mean(),np.sqrt(np.square(e).mean())]
   for metric,value in zip(STATS,vals):
    assert np.isclose(value,bm(m,l,metric),atol=1e-8,rtol=1e-9),(m,l,metric)
   assert abs(vals[0]-lm(m,'2_airport_europe',l,'Unreconciled'))<1e-8 if l in ['airport','europe'] else True
  if m=='seasonal_naive_364':continue
  if m in ['ets_ana_weekly','sarima_auto_weekly']:
   for l in ['airport','state','region','europe']:
    seed_stats[(m,l)]=([bm(m,l,x) for x in STATS],None)
   continue
  candidate=json.loads(source(COMBINED/'selection'/m/'selection.json').read_text())['candidate_index']
  bundle=COMBINED/'base'/m/f'candidate_{candidate}'/'test_by_seed.npz'
  recovered=not bundle.is_file()
  if recovered:bundle=RECOVERY/f'{m}_test_by_seed.npz'
  with np.load(source(bundle)) as z:
   predictions=z['predictions'] if recovered else z['prediction_by_seed']
   assert np.array_equal(z['ids'],ids) and np.array_equal(z['actual'],y)
   assert np.array_equal(z['seeds'],[2021,2022,2023])
   if not recovered:assert np.array_equal(z['nodes'].astype(str),names) and np.array_equal(z['levels'].astype(str),lev)
  assert predictions.shape==(3,166,28,103) and np.isfinite(predictions).all()
  delta=float(np.max(np.abs(predictions.mean(0)-p)))
  if not recovered:assert np.allclose(predictions.mean(0),p,rtol=1e-8,atol=1e-8),(m,delta)
  replay.append({'model':m,'recovered_weights':recovered,'maximum_ensemble_replay_difference':delta})
  for l in ['airport','state','region','europe']:
   ix=np.flatnonzero(lev==l);yy=y[:,:,ix];e=predictions[:,:,:,ix]-yy
   vals=np.stack([100*np.abs(e).sum(axis=(1,2,3))/np.abs(yy).sum(),np.abs(e).mean(axis=(1,2,3)),np.sqrt(np.square(e).mean(axis=(1,2,3)))],axis=1)
   seed_stats[(m,l)]=(vals.mean(0),vals.std(0,ddof=1))
   for s,v in zip([2021,2022,2023],vals):summary_rows.append(dict(model=m,seed=s,level=l,**dict(zip(STATS,map(float,v)))))
 with (PAPER/'completed_table_seed_metrics.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=['model','seed','level']+STATS);w.writeheader();w.writerows(summary_rows)
 # 4.1 and A: absolute ensemble performance, same model order.
 for filename,labels,caption,tag in [
  ('forecasting.tex',['airport','europe'],'기본 예측 성능','tab:forecasting'),
  ('a_base_intermediate_levels.tex',['state','region'],'State·Region의 기본 예측 성능','tab:app-base-levels')]:
  rows=[[name]+[fmt(bm(m,l,k)) for l in labels for k in STATS] for m,name in MODELS]
  table(filename,caption,tag,'lrrrrrr',[r' & \multicolumn{3}{c}{'+labels[0].title()+r'} & \multicolumn{3}{c}{'+labels[1].title()+r'} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',r'모형 & WAPE (\%) & MAE & RMSE & WAPE (\%) & MAE & RMSE \\'],rows)
 # 4.2: level-preserving benchmarks and Unsigned Best/MinT-S gaps.
 minimal_table(levels,td)
 rows=[];all_gains=[]
 for m,name in LEARNED:
  cells=[];record={'model':m}
  for l in ['airport','europe']:
   vs=[lm(m,k,l) for k in STRUCTURES];g=vs[0]-vs[-1];cells+=best(vs)+[gain(g)];record[l]=g
   RAW.append({'table':'expansion','model':m,'level':l,'wapes':vs,'gain_2_minus_4':g})
  all_gains.append(record);rows.append([name]+cells)
 table('expansion.tex','중간 계층 구성에 따른 MinT-S 성능','tab:expansion','lrrrrrrrrrr',[r' & \multicolumn{5}{c}{Airport} & \multicolumn{5}{c}{Europe} \\',r'\cmidrule(lr){2-6}\cmidrule(lr){7-11}',r'모형 & 2 & 3-State & 3-Region & 4 & $\Delta(2-4)$ & 2 & 3-State & 3-Region & 4 & $\Delta(2-4)$ \\'],rows)
 rows=[];coverage=[]
 for m,name in LEARNED:
  counts=[]
  for k in STRUCTURES:
   rs=[x for x in airport if x['model']==m and x['structure']==k and x['method']=='Unreconciled'];baseline={x['airport']:float(x['wape_pct']) for x in rs}
   rs=[x for x in airport if x['model']==m and x['structure']==k and x['method']=='MinT-S'];assert len(rs)==len(baseline)==71
   counts.append(sum(baseline[x['airport']]-float(x['wape_pct'])>1e-8 for x in rs))
  cells=[f'{v} ({100*v/71:.2f}\\%)' for v in counts];rows.append([name]+[r'\textbf{'+s+'}' if n==max(counts) else s for n,s in zip(counts,cells)])
  coverage.append({'model':m,'counts':counts})
 table('a_base_heterogeneity.tex','계층구조별 Base 대비 개선 공항 수와 비율','tab:app-base-heterogeneity','lrrrr',[r'모형 & 2계층 & 3-State & 3-Region & 4계층 \\'],rows)
 airport_hierarchy_tables(airport)
 for k,suffix,title in [(STRUCTURES[1],'state','3-State'),(STRUCTURES[2],'region','3-Region'),(STRUCTURES[3],'full','4계층')]:
  rows=[]
  for m,name in LEARNED:
   cells=[]
   for l in ['airport','europe']:cells+=best([lm(m,k,l,x) for x in ['Unreconciled','OLS','WLS','MinT-S']])
   rows.append([name]+cells)
  table(f'a_reconciliation_{suffix}.tex',title+' 구조의 보정 WAPE(\\%)','tab:app-reconciliation-'+suffix,'lrrrrrrrr',[r' & \multicolumn{4}{c}{Airport} & \multicolumn{4}{c}{Europe} \\',r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',r'모형 & Base & OLS & WLS & MinT-S & Base & OLS & WLS & MinT-S \\'],rows)
 for labels,suffix in [(['airport','europe'],'common'),(['state','region'],'intermediate')]:
  rows=[]
  for m,name in LEARNED:
   cells=[]
   for l in labels:
    mean,sd=seed_stats[(m,l)]
    cells.extend([fmt(v) for v in mean] if sd is None else [f'${fmt(v)} \\pm {fmt(s)}$' for v,s in zip(mean,sd)])
   rows.append([name]+cells)
  table('a_seed_metrics_'+suffix+'.tex','기본예측의 seed별 지표: '+labels[0].title()+'·'+labels[1].title(),'tab:app-seeds-'+suffix,'lrrrrrr',[r' & \multicolumn{3}{c}{'+labels[0].title()+r'} & \multicolumn{3}{c}{'+labels[1].title()+r'} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',r'모형 & WAPE (\%) & MAE & RMSE & WAPE (\%) & MAE & RMSE \\'],rows)
 for l in ['airport','europe']:
  rows=[]
  for m,name in LEARNED:
   delta=lm(m,STRUCTURES[0],l)-lm(m,STRUCTURES[-1],l);cells=[gain(delta)]
   for b in ['4','8','13']:
    r=one(ci,model=m,level=l,contrast='MinT-S_4_minus_2',block_origins=b)
    assert abs(delta+float(r['delta_wape_pp']))<1e-8
    lo,hi=-float(r['ci_high_pp']),-float(r['ci_low_pp']);assert lo<=hi
    cells.append(f'$[{lo:+.3f}, {hi:+.3f}]$')
   rows.append([name]+cells)
  table('a_hierarchy_intervals_'+l+'.tex',l.title()+'의 2−4 개선량과 블록 길이별 95\\% 구간(\\%p)','tab:app-intervals-'+l,'lrrrr',[r'모형 & $\Delta(2-4)$ & 블록 4 & 블록 8 & 블록 13 \\'],rows)
 report={'status':'passed','models_base':12,'models_reconciliation':11,'origins':166,'leads':28,'airports':71,'base_metrics_recomputed_from_forecasts':True,'seed_replay':replay,'gains':all_gains,'improved_airports':coverage,'source_sha256':SOURCES,'raw_table_values':RAW,'compiled':False,'training_performed':False}
 (PAPER/'completed_tables_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({k:report[k] for k in ['status','gains','improved_airports']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
