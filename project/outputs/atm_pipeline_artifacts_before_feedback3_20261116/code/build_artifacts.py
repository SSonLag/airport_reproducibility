#!/usr/bin/env python3
"""Read verified ATM handoff; create paper assets without fitting or manuscript edits."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_artifact_mpl')
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
from pathlib import Path
import json,hashlib,re,shutil,sys
sys.dont_write_bytecode=True
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.lines import Line2D
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/atm_pipeline_artifacts';H=ROOT/'outputs/atm_pipeline_handoff';P=ROOT/'outputs/atm_feedback2_20261111';B=ROOT/'outputs/prospective_atm_selected_12_combined';AN=ROOT/'outputs/atm_structure_events_selected_12_v2';D=ROOT/'outputs/atm_feedback2_dense_20261111/sensitivity';NEG=ROOT/'outputs/atm_negative_impact_20261112';PAPER=ROOT/'docs/paper_ATM_eng'
MODELS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer'];ALL=['seasonal_naive_364']+MODELS
N=dict(zip(ALL,['Seasonal naive','ETS','SARIMA','Ridge','Lasso','XGBoost','LSTM','Linear','NLinear','DLinear','OLinear','TimeMixer']))
KS=['2','3-state','3-region','4'];EXP=KS[1:];LONG=dict(zip(KS,['2_airport_europe','3_airport_state_europe','3_airport_region_europe','4_full']));KN=dict(zip(KS,['2 levels','3-State','3-Region','4 levels']));LS=['airport','europe'];LN={'airport':'Airport','europe':'Sample total','state':'State','region':'Region'};COL=['#4477aa','#cc9933','#8866aa']
SOURCES={};ITEMS=[];CHECKS={};CAPTIONS=[]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
CM=LinearSegmentedColormap.from_list('gain',['#b95057','#f7f5ee','#398367'])
for sub in ['tables','figures/pdf','figures/png','data','previews','reproducibility']:(OUT/sub).mkdir(parents=True,exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def track(p):
 p=Path(p).resolve();SOURCES[str(p)]=sha(p);return p
def read(p):return pd.read_csv(track(p))
def add(p,kind,sources,units,definition,**kw):
 ITEMS.append(dict(path=str(Path(p).resolve()),kind=kind,source_results=[str(Path(s).resolve()) for s in sources],units=units,calculation_definition=definition,**kw));return p
def csv(df,name,sources,units,definition):
 p=OUT/'data'/f'{name}.csv';df.to_csv(p,index=False);add(p,'csv',sources,units,definition);return p
def fmt(v,d=2,sign=False):
 v=float(v)
 if abs(v)<.5*10**(-d):v=0.
 return f'{v:+.{d}f}' if sign else f'{v:.{d}f}'
def best(v):
 return [r'\textbf{'+fmt(x)+'}' if abs(x-min(v))<=1e-8 else fmt(x) for x in v]
def gain(v):
 text=fmt(v,3,True)
 if abs(v)<.01:return text
 return r'\cellcolor[RGB]{'+('225,242,227' if v>=.01 else '250,226,226')+'}'+text

def table(name,caption,align,heads,rows,df,sources,definition,notes='',placement='appendix',original=None):
 lines=['% Dependencies: booktabs, graphicx; expansion additionally xcolor with table option.',r'\begin{table}[!htbp]',r'\centering\footnotesize',r'\setlength{\tabcolsep}{3.5pt}',r'\caption{'+caption+'}',r'\label{tab:artifact-'+name.replace('_','-')+'}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{'+align+'}',r'\toprule']+heads+[r'\midrule']+[' & '.join(row)+r' \\' for row in rows]+[r'\bottomrule',r'\end{tabular}}']
 if notes:lines += [r'\par\vspace{3pt}\begin{minipage}{\linewidth}\scriptsize '+notes+r'\end{minipage}']
 lines += [r'\end{table}']
 p=OUT/'tables'/f'{name}.tex';p.write_text('\n'.join(lines)+'\n');add(p,'tex_table',sources,'WAPE %; WAPE differences pp; counts as labelled',definition,caption=caption,placement=placement,original_table=original)
 csv(df,name,sources,'Column-specific units in data_dictionary.json',definition)
 CAPTIONS.append(dict(id=name,type='table',caption=caption,placement=placement))
 return p

def figure(name,fig,df,sources,caption,definition,placement,reading):
 for sub,ext in [('pdf','pdf'),('png','png')]:
  p=OUT/'figures'/sub/f'{name}.{ext}';fig.savefig(p,bbox_inches='tight',**({'dpi':240} if ext=='png' else {}));add(p,'figure_'+ext,sources,'WAPE % or gains pp, as labelled',definition,caption=caption,placement=placement,reading=reading)
 plt.close(fig);csv(df,name,sources,'Axis and column units as labelled',definition);CAPTIONS.append(dict(id=name,type='figure',caption=caption,placement=placement,reading=reading));print(name,flush=True)

def verify_input():
 ready=json.loads(track(H/'EXPERIMENT_READY.json').read_text());assert ready['status']=='ready'
 for k in ['experiment_handoff','experiment_manifest','integration_verification']:
  x=ready[k];assert sha(x['path'])==x['sha256'];track(x['path'])
 manifest=json.loads((H/'experiment_manifest.json').read_text());assert manifest['status']=='verified'
 for x in manifest['files']:assert sha(x['path'])==x['sha256'],x['path']
 CHECKS['input_manifest_files_verified']=len(manifest['files'])
 assert json.loads((H/'integration_verification.json').read_text())['status']=='passed'
 assert ready['models']==MODELS and ready['random_repetitions']==30
 return ready

def main():
 assert not (OUT/'ARTIFACTS_READY.json').exists(),'Completed output already exists; preserve it before rebuilding.'
 ready=verify_input()
 manuscript_before={str(p):sha(p) for folder in [ROOT/'docs/paper_ATM_eng',ROOT/'docs/paper_ATM'] for p in folder.rglob('*') if p.is_file() and p.suffix in ['.tex','.bib','.bst','.png','.pdf']}
 maintext=(PAPER/'elsarticle-template-harv.tex').read_text();assert r'\input{sections/04_results/40_results}' in maintext and 'kotex' not in maintext
 for p in PAPER.rglob('*.tex'):track(p)
 # Check manuscript model order in the actual Methods source.
 models_prose=(PAPER/'sections/03_experimental_design/33_base_models.tex').read_text().split('The base comparison includes 12 models: ',1)[1].split('.',1)[0]
 assert all(models_prose.index(N[m])<models_prose.index(N[n]) for m,n in zip(ALL,ALL[1:]))
 base=read(B/'metrics.csv');lev=read(AN/'level_metrics.csv');td=read(ROOT/'outputs/atm_top_down_selected_11_v1/level_metrics.csv');airport=read(AN/'airport_metrics.csv');can=read(P/'postprocess/cancellation.csv');can['structure']=can.structure.astype(str)
 # Replay all base statistics from unchanged saved prediction arrays.
 with np.load(track(B/'hierarchy.npz')) as z:levels=z['levels'].astype(str)
 for m in ALL:
  with np.load(track(B/f'test/{m}/forecasts.npz')) as z:
   y=z['actual'];pred=z['base__Unreconciled'];assert y.shape==pred.shape==(166,28,103)
  for l in ['airport','state','region','europe']:
   ix=levels==l;e=pred[:,:,ix]-y[:,:,ix];vals=[100*np.abs(e).sum()/np.abs(y[:,:,ix]).sum(),np.abs(e).mean(),np.sqrt(np.square(e).mean())]
   q=base[(base.model==m)&(base.information=='base')&(base.method=='Unreconciled')&(base.level==l)&(base.group=='all')].iloc[0]
   assert np.allclose(vals,q[['wape_pct','mae','rmse']].astype(float),atol=1e-8,rtol=1e-9)
 CHECKS['base_metric_arrays_replayed']=12*4*3
 def bm(m,l):return base[(base.model==m)&(base.information=='base')&(base.method=='Unreconciled')&(base.level==l)&(base.group=='all')].iloc[0]
 def lm(m,k,l,method='MinT-S'):return float(lev[(lev.model==m)&(lev.structure==LONG[k])&(lev.method==method)&(lev.level==l)&(lev.lead=='all')].wape_pct.iloc[0])
 # Main Table 1 and intermediate-level appendix.
 for name,labels,caption,orig in [('T01_forecasting',LS,'Base forecasting accuracy','forecasting.tex'),('S01_base_intermediate',['state','region'],'Base accuracy at intermediate levels','a_base_intermediate_levels.tex')]:
  df=pd.DataFrame([dict(model=m,name=N[m],level=l,**{k:float(bm(m,l)[k]) for k in ['wape_pct','mae','rmse']}) for m in ALL for l in labels])
  rows=[[N[m]]+[fmt(bm(m,l)[k]) for l in labels for k in ['wape_pct','mae','rmse']] for m in ALL]
  heads=[r' & \multicolumn{3}{c}{'+LN[labels[0]]+r'} & \multicolumn{3}{c}{'+LN[labels[1]]+r'} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',r'Model & WAPE (\%) & MAE & RMSE & WAPE (\%) & MAE & RMSE \\']
  table(name,caption,'lrrrrrr',heads,rows,df,[B/'metrics.csv'],'Ensemble forecasts for repeated-seed models; single forecasts for Seasonal naive, ETS and SARIMA. WAPE ratio over issued forecasts; MAE/RMSE in movement counts.',placement='4.1' if name.startswith('T') else 'appendix A',original=orig)
 # Table 2.
 rows=[];data=[]
 for m in MODELS:
  cells=[]
  for l in LS:
   methods=['BU','TD','OLS','WLS','MinT-S'] if l=='airport' else ['TD','BU','OLS','WLS','MinT-S'];vs=[]
   for method in methods:
    if method=='TD':q=td[(td.model==m)&(td.information=='base')&(td.structure==LONG['2'])&(td.level==l)&(td.lead=='all')].iloc[0];v=float(q.wape_pct)
    else:v=lm(m,'2',l,'Bottom-Up' if method=='BU' else method)
    vs.append(v)
   gap=vs[-1]-min(vs);cells+=best(vs)+(['-'] if gap<=1e-8 else [fmt(gap).removeprefix('0')])
   assert abs(vs[0]-float(bm(m,l).wape_pct))<1e-8
   data.extend(dict(model=m,name=N[m],level=l,method=method,wape_pct=v,is_best=abs(v-min(vs))<=1e-8,mint_gap_pp=gap) for method,v in zip(methods,vs))
  rows.append([N[m]]+cells)
 table('T02_minimal','Two-level reconciliation WAPE (\%) and MinT-S gap (pp)','l'+'r'*12,[r' & \multicolumn{6}{c}{Airport} & \multicolumn{6}{c}{Sample total} \\',r'\cmidrule(lr){2-7}\cmidrule(lr){8-13}',r'Model & BU & TD & OLS & WLS & MinT-S & Gap & TD & BU & OLS & WLS & MinT-S & Gap \\'],rows,pd.DataFrame(data),[AN/'level_metrics.csv',ROOT/'outputs/atm_top_down_selected_11_v1/level_metrics.csv'],'Gap=MinT-S WAPE minus minimum WAPE across displayed methods; unsigned pp. Dash for a best tie within 1e-8 pp. Bold uses full precision.','Gap is the nonnegative distance from the best method; a dash denotes MinT-S tied for best.',placement='4.2',original='minimal.tex')
 # Table 3.
 rows=[];data=[]
 for m in MODELS:
  cells=[]
  for l in LS:
   vs=[lm(m,k,l) for k in KS];g=vs[0]-vs[-1];cells+=best(vs)+[gain(g)]
   for k,v in zip(KS,vs):
    c=can[(can.model==m)&(can.structure==k)].iloc[0];assert abs(v-c['airport_wape' if l=='airport' else 'total_wape'])<1e-8
    data.append(dict(model=m,name=N[m],level=l,structure=k,wape_pct=v,gain_2_minus_k_pp=vs[0]-v,is_best=abs(v-min(vs))<=1e-8))
  rows.append([N[m]]+cells)
 expansion=pd.DataFrame(data)
 table('T03_expansion','MinT-S accuracy by hierarchy and gains from two to four levels','l'+'r'*10,[r' & \multicolumn{5}{c}{Airport} & \multicolumn{5}{c}{Sample total} \\',r'\cmidrule(lr){2-6}\cmidrule(lr){7-11}',r'Model & 2 & 3-State & 3-Region & 4 & $\Delta(2-4)$ & 2 & 3-State & 3-Region & 4 & $\Delta(2-4)$ \\'],rows,expansion,[AN/'level_metrics.csv',P/'postprocess/cancellation.csv'],'WAPE %, gain=WAPE2−WAPE4 in pp. Bold minimum by model and level. Green/red for full-precision gains >=0.01 / <=−0.01 pp.','WAPE is in \%; gains are in pp. Positive gains indicate improvement. Shading uses unrounded gains with magnitude at least 0.01 pp.',placement='4.3',original='expansion.tex')
 # Table 4 airport pairs and exact IQR.
 ap=airport[(airport.method=='MinT-S')&airport.model.isin(MODELS)].copy();ap['structure']=ap.structure.map({v:k for k,v in LONG.items()});paired=[];summary=[];rows=[]
 for m in MODELS:
  cells=[];ref=ap[(ap.model==m)&(ap.structure=='2')].set_index('airport').wape_pct;assert len(ref)==71
  for k in EXP:
   alt=ap[(ap.model==m)&(ap.structure==k)].set_index('airport').wape_pct;assert set(ref.index)==set(alt.index)
   g=ref-alt;num=int((g>1e-8).sum());q1,med,q3=g.quantile([.25,.5,.75]);iqr=q3-q1
   summary.append(dict(model=m,name=N[m],structure=k,improved=num,improved_pct=100*num/71,median_pp=med,q1_pp=q1,q3_pp=q3,iqr_pp=iqr))
   paired.extend(dict(model=m,structure=k,airport=i,gain_pp=v,two_level_wape_pct=ref[i],expanded_wape_pct=alt[i]) for i,v in g.items());cells += [f'{num} ({100*num/71:.2f}\\%)',fmt(med,3),fmt(iqr,3)]
  rows.append([N[m]]+cells)
 pair=pd.DataFrame(paired);summary=pd.DataFrame(summary)
 csv(pair,'airport_paired_gains',[AN/'airport_metrics.csv'],'WAPE %; gain pp','Airport-specific gain=WAPE2−WAPEk for the same model and airport.')
 table('T04_heterogeneity','Airport-specific gains relative to two-level MinT-S','l'+'r'*9,[r' & \multicolumn{3}{c}{3-State} & \multicolumn{3}{c}{3-Region} & \multicolumn{3}{c}{4 levels} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',r'Model & Improved (\%) & Median & IQR & Improved (\%) & Median & IQR & Improved (\%) & Median & IQR \\'],rows,summary,[AN/'airport_metrics.csv'],'71 paired airport gains. Improved if gain>1e-8 pp; IQR=Q3−Q1, linear quantiles. No bold or worsened column.','Median and IQR are in pp; IQR is the 75th percentile minus the 25th percentile.',placement='4.4',original='heterogeneity.tex')
 assert r'\textbf' not in (OUT/'tables/T04_heterogeneity.tex').read_text()
 # Explicit numerical comparison with all four existing Results tables, allowing label-only changes.
 for name,orig in [('T01_forecasting','forecasting'),('T02_minimal','minimal'),('T03_expansion','expansion'),('T04_heterogeneity','heterogeneity')]:
  def rownums(text):
   result=[]
   for line in text.splitlines():
    if any(line.startswith(N[m]+' &') for m in ALL):
     line=re.sub(r'\\cellcolor\[RGB\]\{[^}]*\}','',line)
     result.append(re.findall(r'[+-]?(?:\d+\.\d+|\.\d+|\d+)',line))
   return result
  assert rownums((OUT/'tables'/f'{name}.tex').read_text())==rownums((PAPER/'tables'/f'{orig}.tex').read_text()),name
 CHECKS['existing_results_tables_numeric_match']=4
 # Repeated seed summary replay from saved seed arrays, never infer SD from ensemble accuracy.
 seedrows=[];seed_replay=[]
 for m in MODELS:
  if m in ['ets_ana_weekly','sarima_auto_weekly']:continue
  p=B/f'base/{m}/candidate_0/test_by_seed.npz'
  recovered=not p.exists()
  if recovered:p=ROOT/f'outputs/seed_metric_recovery_20261110/{m}_test_by_seed.npz'
  with np.load(track(p)) as z:
   preds=z['predictions'] if recovered else z['prediction_by_seed'];yy=z['actual'];seeds=z['seeds'];assert np.array_equal(seeds,[2021,2022,2023])
  with np.load(B/f'test/{m}/forecasts.npz') as z:assert np.array_equal(yy,z['actual']);difference=float(np.max(abs(preds.mean(0)-z['base__Unreconciled'])))
  seed_replay.append(dict(model=m,recovered=recovered,ensemble_max_abs_movement_difference=difference))
  for l in ['airport','state','region','europe']:
   ix=levels==l;e=preds[:,:,:,ix]-yy[:,:,ix]
   stats=np.stack([100*abs(e).sum(axis=(1,2,3))/abs(yy[:,:,ix]).sum(),abs(e).mean(axis=(1,2,3)),np.sqrt(np.square(e).mean(axis=(1,2,3)))],axis=1)
   for seed,v in zip(seeds,stats):seedrows.append(dict(model=m,seed=int(seed),level=l,wape_pct=v[0],mae=v[1],rmse=v[2]))
 seeddf=pd.DataFrame(seedrows);oldseed=read(ROOT/'docs/paper_ATM/completed_table_seed_metrics.csv')
 assert np.allclose(seeddf.sort_values(['model','seed','level'])[['wape_pct','mae','rmse']],oldseed.sort_values(['model','seed','level'])[['wape_pct','mae','rmse']],atol=1e-8)
 csv(seeddf,'seed_metrics_individual',[Path(x) for x in SOURCES if 'test_by_seed.npz' in x],'WAPE %; MAE/RMSE movement counts','Each seed evaluated separately; seed is distinct from random mapping.')
 (OUT/'reproducibility/seed_replay.json').write_text(json.dumps(seed_replay,indent=2)+'\n')
 seedsource=[Path(x) for x in SOURCES if 'test_by_seed.npz' in x]
 for name,labels in [('S02_seed_common',LS),('S03_seed_intermediate',['state','region'])]:
  rows=[];data=[]
  for m in MODELS:
   cells=[]
   for l in labels:
    for metric in ['wape_pct','mae','rmse']:
     z=seeddf[(seeddf.model==m)&(seeddf.level==l)][metric]
     if len(z):mean=z.mean();sd=z.std(ddof=1);cells.append(f'${fmt(mean)} \\pm {fmt(sd)}$');n=3
     else:mean=float(bm(m,l)[metric]);sd=np.nan;cells.append(fmt(mean));n=1
     data.append(dict(model=m,level=l,metric=metric,mean=mean,sample_sd=sd,seeds=n))
   rows.append([N[m]]+cells)
  table(name,'Seed-wise base accuracy: '+LN[labels[0]]+' and '+LN[labels[1]],'lrrrrrr',[r' & \multicolumn{3}{c}{'+LN[labels[0]]+r'} & \multicolumn{3}{c}{'+LN[labels[1]]+r'} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',r'Model & WAPE (\%) & MAE & RMSE & WAPE (\%) & MAE & RMSE \\'],rows,pd.DataFrame(data),seedsource,'Mean and sample SD across seeds 2021,2022,2023 (ddof=1); ETS/SARIMA single fit.','Means and sample SDs summarize seed-wise metrics. DLinear and OLinear seed forecasts are recovered bundles; see seed\_replay.json for their ensemble differences.',placement='appendix C')
 # A intervals, exact verified family scope.
 joint=read(P/'inference/A_simultaneous_intervals.csv');individual=read(ROOT/'outputs/atm_level_gain_contrast_20261111/level_gain_contrast.csv');method=json.loads(track(P/'inference/method.json').read_text());assert joint.family_size.eq(11).all()
 for name,blocks in [('S04_A_simultaneous',[4,8,13])]:
  rows=[]
  for m in MODELS:
   z=joint[joint.model==m].set_index('block_origins');cells=[fmt(z.loc[8,'A_pp'],3,True)]
   for b in blocks:cells.append(f'$[{fmt(z.loc[b,"simultaneous_low_pp"],3,True)}, {fmt(z.loc[b,"simultaneous_high_pp"],3,True)}]$')
   rows.append([N[m]]+cells)
  table(name,'Paired gain contrast and approximate simultaneous 95\% intervals (pp)','lrrrr',[r'Model & $A$ & Block 4 & Block 8 & Block 13 \\'],rows,joint,[P/'inference/A_simultaneous_intervals.csv',P/'inference/method.json'],'A=sample-total gain−Airport gain. Centered nonstudentized max-absolute circular block bootstrap. Family=11 model A values separately per block length;4000 reps;seed20261111.','Eight-origin blocks are primary. Each block length defines a separate 11-model family; intervals are conditional on fixed forecasts and projections.',placement='4.3 or appendix C')
 # Individual intervals for both gains, preserving inversion of the original 4−2 contrast.
 ci=read(AN/'bootstrap_intervals.csv');ci=ci[ci.model.isin(MODELS)&ci.contrast.eq('MinT-S_4_minus_2')].copy();ci['gain_pp']=-ci.delta_wape_pp;ci['gain_low_pp']=-ci.ci_high_pp;ci['gain_high_pp']=-ci.ci_low_pp
 for l in LS:
  rows=[]
  for m in MODELS:
   z=ci[(ci.model==m)&(ci.level==l)].set_index('block_origins');v=expansion[(expansion.model==m)&(expansion.level==l)&(expansion.structure=='4')].gain_2_minus_k_pp.iloc[0];assert np.allclose(z.gain_pp,v)
   rows.append([N[m],fmt(v,3,True)]+[f'$[{fmt(z.loc[b,"gain_low_pp"],3,True)}, {fmt(z.loc[b,"gain_high_pp"],3,True)}]$' for b in [4,8,13]])
  table('S05_intervals_'+l,LN[l]+' hierarchy gain and individual 95\% intervals (pp)','lrrrr',[r'Model & $\Delta(2-4)$ & Block 4 & Block 8 & Block 13 \\'],rows,ci[ci.level==l],[AN/'bootstrap_intervals.csv'],'Paired circular block percentile intervals; original4−2 contrast inverted to2−4;4000rep seed20261106.','Individual percentile intervals, conditional on fixed forecasts and projections.',placement='appendix C')
 # Random handoff full 11-model data, exact mean-based definition and tolerant ranks.
 rnd=read(H/'random_metrics_11models.csv');rnd['structure']=rnd.structure.astype(str);actual=read(H/'actual_vs_random_11models.csv');actual['structure']=actual.structure.astype(str);hg=read(H/'hierarchy_gains_11models.csv');hg['structure']=hg.structure.astype(str)
 assert len(rnd)==2640 and not rnd.duplicated(['model','condition','structure','level']).any();assert rnd.groupby(['model','structure','level']).size().eq(30).all()
 csv(rnd,'random_metrics_all11',[H/'random_metrics_11models.csv'],'WAPE %; mapping index0–29','Unchanged handoff table,11×30×4×2 rows.')
 for (m,l),z in rnd[rnd.structure=='2'].groupby(['model','level']):
  assert np.ptp(z.wape_pct)<1e-8
  q=actual[(actual.model==m)&(actual.level==l)&(actual.structure=='2')].iloc[0];assert q.tie_count==30 and q.actual_better_count==0 and q.random_better_count==0
 for _,q in actual.iterrows():
  z=rnd[(rnd.model==q.model)&(rnd.structure==q.structure)&(rnd.level==q.level)].wape_pct;assert abs(z.mean()-q.random_mean_wape_pct)<1e-8;assert abs(z.std(ddof=1)-q.random_sd_pp)<1e-8
  assert int((z<q.actual_wape_pct-1e-8).sum())==q.random_better_count;assert int((z>q.actual_wape_pct+1e-8).sum())==q.actual_better_count
  assert int((abs(z-q.actual_wape_pct)<=1e-8).sum())==q.tie_count
 rows=[]
 for m in MODELS:
  cells=[]
  for l in LS:
   q=actual[(actual.model==m)&(actual.structure=='4')&(actual.level==l)].iloc[0];cells += [fmt(q.actual_wape_pct,3),f'${fmt(q.random_mean_wape_pct,3)} \\pm {fmt(q.random_sd_pp,3)}$',fmt(q.actual_advantage_vs_random_mean_pp,3,True),str(int(q.random_better_count))+'/30']
  rows.append([N[m]]+cells)
 table('S06_random_full','Actual and random four-level hierarchies','l'+'r'*8,[r' & \multicolumn{4}{c}{Airport} & \multicolumn{4}{c}{Sample total} \\',r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',r'Model & Actual & Random mean $\pm$ SD & Advantage & Random better & Actual & Random mean $\pm$ SD & Advantage & Random better \\'],rows,actual,[H/'actual_vs_random_11models.csv',H/'random_metrics_11models.csv'],'Advantage=random mean WAPE−actual WAPE(pp); WAPE%;SD across30 mappings;random better count uses tolerance1e-8pp.','WAPE is in \%; advantage is in pp. SD describes 30 random mappings. Counts are descriptive; ties use $10^{-8}$ pp.',placement='random comparison appendix')
 CHECKS.update(random_rows=2640,random_model_mapping_pairs=330,two_level_all_ties=True,random_mean_sd_counts_recomputed=True)
 # Sensitivity table all28days, three models only.
 sens=read(D/'A_sensitivity.csv');whole=sens[sens.lead.isin(['common-h1','all'])];conds=['weekly-h1','daily-h1','weekly-bands','daily-bands'];condnames=['48 / h=1','330 / h=1','48 / bands','330 / bands'];reps=['ets_ana_weekly','xgboost','linear'];rows=[]
 for m in reps:
  for c,cn in zip(conds,condnames):
   z=whole[(whole.model==m)&(whole.condition==c)].iloc[0];assert abs(z.europe-z.airport-z.A_pp)<1e-9;rows.append([N[m],cn,fmt(z.airport,3,True),fmt(z.europe,3,True),fmt(z.A_pp,3,True)])
 table('S07_sensitivity','Reconciliation-estimation sensitivity: two-to-four-level gains (pp)','llrrr',[r'Model & Origins / weighting & Airport & Sample total & $A$ \\'],rows,whole,[D/'A_sensitivity.csv',D/'estimation_audit.csv'],'Common full28day evaluation;h1=weight-estimation horizon;bands four7-day matrices;48weekly/330dailyorigins.','All rows evaluate 28 horizons. The bands settings pool 336 or 2310 error rows. Linear shared-origin calibration forecasts differ by at most 0.0012341 movements.',placement='sensitivity appendix')
 # Negative diagnostic tables: all methods in CSV; only MinT-S concise appendix table.
 neg=read(NEG/'level_impact.csv');neg['structure']=neg.structure.astype(str);ng=read(NEG/'hierarchy_gain_sensitivity.csv');nodes=read(NEG/'affected_nodes.csv');nodes['structure']=nodes.structure.astype(str)
 csv(neg,'negative_all_methods_levels',[NEG/'level_impact.csv'],'Rates %; WAPE %; gains pp; magnitude movement counts','Saved actual-hierarchy diagnostic, no changes to original forecasts.')
 csv(nodes,'negative_affected_nodes',[NEG/'affected_nodes.csv'],'Rates %; WAPE gain pp; magnitude movement counts','Affected-node diagnosis, including all methods and levels.')
 rows=[];nm=neg[(neg.method=='MinT-S')&(neg.level=='airport')]
 for m in MODELS:
  for k in KS:
   z=nm[(nm.model==m)&(nm.structure==k)].iloc[0];assert abs(z.wape_original_pct-z.wape_nodewise_zero_pct-z.nodewise_zero_gain_pp)<1e-8
   rows.append([N[m],KN[k],str(int(z.negative_count)),fmt(z.negative_pct,5),fmt(z.minimum,3),fmt(z.nodewise_zero_gain_pp,6)])
 table('S08_negative_mints','Negative MinT-S airport forecasts and diagnostic zeroing effects','llrrrr',[r'Model & Structure & Negative count & Rate (\%) & Minimum & WAPE gain (pp) \\'],rows,nm,[NEG/'level_impact.csv'],'Count of issued negative forecasts; negative_count/(166×28×71); zeroing effect=originalWAPE−nodewisezeroWAPE.','Rates count issued airport forecasts. Zeroing effects are diagnostic; original results are retained.',placement='appendix diagnostic')
 rows=[]
 for m in MODELS:
  z=ng[ng.model==m].set_index('variant');cells=[]
  for v in ['original','bottom_zero_then_sum']:cells += [fmt(z.loc[v,col],6,True) for col in ['airport_gain_2_minus_4_pp','total_gain_2_minus_4_pp','A_pp']]
  assert np.array_equal(np.sign(z.loc['original',['airport_gain_2_minus_4_pp','total_gain_2_minus_4_pp','A_pp']].astype(float)),np.sign(z.loc['bottom_zero_then_sum',['airport_gain_2_minus_4_pp','total_gain_2_minus_4_pp','A_pp']].astype(float)))
  rows.append([N[m]]+cells)
 table('S09_negative_gain_sensitivity','Hierarchy gains before and after coherent diagnostic zeroing (pp)','lrrrrrr',[r' & \multicolumn{3}{c}{Original} & \multicolumn{3}{c}{Airport zeroing and reaggregation} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',r'Model & Airport & Sample total & $A$ & Airport & Sample total & $A$ \\'],rows,ng,[NEG/'hierarchy_gain_sensitivity.csv'],'bottom_zero_then_sum=max(airportforecast,0) then rebuild aggregates; saved diagnosis only.','Zeroing airport forecasts followed by reaggregation retains coherence. These are diagnostic transformations of actual-hierarchy forecasts.',placement='appendix diagnostic')
 # Selected figures from the existing pack, reused exactly after checking original source hashes.
 old=ROOT/'docs/paper_ATM/feedback2_figures_20261112';oldv=json.loads(track(old/'validation.json').read_text());assert oldv['status']=='passed'
 reuse=[('F01_level_gains','M01','4.3 main','Gains from two to four levels and paired differences in gains. Intervals are individual 95% percentile and approximate simultaneous 95% intervals for 11 model contrasts, using eight-origin blocks and 4,000 replications.','왼쪽은 두 수준의 개선량, 오른쪽은 A와 개별·동시 구간. 양수 A와 양쪽 수준의 개선을 구분한다.'),('F04_airport_distribution','G04','4.4 appendix or main alternative','Airport-specific WAPE gains from two levels to each expanded hierarchy. Horizontal ranges vary across model panels.','71개 공항의 개선량 누적분포로 중앙값·IQR과 개선 공항 수의 관계를 읽는다.'),('F05_calibration_sensitivity','G08','sensitivity main','Sensitivity of two-to-four-level gains to calibration origins and weighting. All cells evaluate 28 forecast horizons; h=1 refers to matrix estimation.','48/330 원점과 h1/구간별 추정의 조합. ETS·XGBoost·Linear 세 모형만 해당한다.'),('F06_airport_thresholds','G06','appendix','Airport improvement coverage under four gain thresholds, from two to four levels. Thresholds are in percentage points.','τ 변화에 따른 개선·유사·악화 비율. 학습 seed나 배치의 변동 그림이 아니다.')]
 for name,oldid,placement,caption,reading in reuse:
  rec=next(x for x in oldv['figures'] if x['id']==oldid);src=[]
  for s in rec['sources']:
   p=ROOT/s
   if p.is_file():assert sha(p)==oldv['source_sha256'][s];track(p);src.append(p)
  for sub,ext in [('pdf','pdf'),('png','png')]:
   source=track(old/sub/f"{rec['stem']}.{ext}");p=OUT/'figures'/sub/f'{name}.{ext}';shutil.copyfile(source,p);add(p,'figure_'+ext,src,'WAPE differences pp; cumulative or percentage axes as labelled',rec['notes'],caption=caption,placement=placement,reading=reading,reused_from=str(source))
  plot=read(old/'data'/f"{rec['stem']}.csv");csv(plot,name,src,'pp and plotted fractions/percentages as labelled',rec['notes'])
  CAPTIONS.append(dict(id=name,type='figure',caption=caption,placement=placement,reading=reading))
 # Verify reused figure data against independent handoff datasets.
 g01=read(old/'data/level_gain_components.csv').set_index('model')
 for m in MODELS:
  ga=expansion[(expansion.model==m)&(expansion.level=='airport')&(expansion.structure=='4')].gain_2_minus_k_pp.iloc[0];gt=expansion[(expansion.model==m)&(expansion.level=='europe')&(expansion.structure=='4')].gain_2_minus_k_pp.iloc[0]
  assert np.allclose([g01.loc[m,'airport'],g01.loc[m,'total'],g01.loc[m,'A']],[ga,gt,gt-ga],atol=1e-9)
  c=can[can.model==m].set_index('structure');assert abs((gt-ga)-(c.loc['4','C_pp']-c.loc['2','C_pp']))<1e-8
 csv(can,'cancellation_accounting',[P/'postprocess/cancellation.csv'],'WAPE %, C pp','C=AirportWAPE−SampleTotalWAPE;A=C4−C2. Arithmetic decomposition, no causal identification.')
 # Full random distributions in three compact pages.
 random_sources=[H/'random_metrics_11models.csv',H/'actual_vs_random_11models.csv']
 random_plot=rnd.merge(actual[['model','structure','level','actual_wape_pct']],on=['model','structure','level'],validate='many_to_one')
 baseline_plot=actual[actual.structure=='2'][['model','level','actual_wape_pct']].rename(columns={'actual_wape_pct':'fixed_two_level_wape_pct'})
 random_plot=random_plot.merge(baseline_plot,on=['model','level'],validate='many_to_one')
 for page,models in enumerate([MODELS[:4],MODELS[4:8],MODELS[8:]],1):
  fig,axs=plt.subplots(len(models),2,figsize=(8.6,2.15*len(models)+.65),layout='constrained',squeeze=False);rng=np.random.default_rng(20261113)
  for i,m in enumerate(models):
   for ax,l in zip(axs[i],LS):
    for pos,k,c in zip(range(3),EXP,COL):
     z=rnd[(rnd.model==m)&(rnd.level==l)&(rnd.structure==k)].wape_pct;ax.boxplot(z,positions=[pos],widths=.42,showfliers=False,manage_ticks=False,patch_artist=True,boxprops={'facecolor':c,'alpha':.18},medianprops={'color':'black'})
     ax.scatter(pos+rng.uniform(-.15,.15,30),z,s=10,c=c,alpha=.65);q=actual[(actual.model==m)&(actual.level==l)&(actual.structure==k)].iloc[0];ax.scatter(pos,q.actual_wape_pct,marker='*',s=65,c='black',zorder=5)
    baseline=actual[(actual.model==m)&(actual.level==l)&(actual.structure=='2')].actual_wape_pct.iloc[0];ax.axhline(baseline,ls='--',c='.4',lw=.8);ax.set(title=N[m]+' / '+LN[l],xticks=range(3),xticklabels=[KN[k] for k in EXP],ylabel='WAPE (%)');ax.grid(alpha=.15)
  fig.suptitle(f'Geographic and matched random hierarchies ({page}/3)',fontsize=12)
  fig.legend(handles=[Line2D([0],[0],marker='*',c='black',ls='',label='Actual geographic'),Line2D([0],[0],marker='o',c='.5',ls='',label='Random mapping'),Line2D([0],[0],ls='--',c='.4',label='Fixed two-level')],loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,frameon=False)
  figure(f'F02_random_distributions_{page}',fig,random_plot[random_plot.model.isin(models)],random_sources,'Actual geographic and 30 matched random hierarchies. Stars identify actual WAPE; boxes show random quartiles and medians; the dashed line is the fixed two-level reference.','BoxQ1,Q3;whiskers1.5IQR;all30 dots. Sampletotal=71airports.2levelfixed,notranked.','random comparison appendix','별을 점선과 비교하면 2계층 대비 효과, 상자와 비교하면 실제 지리적 구성의 상대적 위치다. 패널별 y축은 다르다.')
 # Mean-based summary, not the median-based preliminary G13.
 fig,axs=plt.subplots(1,2,figsize=(9,7.6),layout='constrained');lim=max(abs(actual[actual.structure!='2'].actual_advantage_vs_random_mean_pp))
 for ax,l in zip(axs,LS):
  v=actual[actual.level==l].pivot(index='model',columns='structure',values='actual_advantage_vs_random_mean_pp').loc[MODELS,EXP].to_numpy();im=ax.imshow(v,cmap=CM,norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
  for i,m in enumerate(MODELS):
   for j,k in enumerate(EXP):
    z=actual[(actual.model==m)&(actual.level==l)&(actual.structure==k)].iloc[0];ax.text(j,i,fmt(v[i,j],3,True)+'\n'+str(int(z.random_better_count))+'/30',ha='center',va='center',fontsize=8,color='white' if abs(v[i,j])>.72*lim else '#222')
  ax.set(xticks=range(3),xticklabels=[KN[k] for k in EXP],yticks=range(11),yticklabels=[N[m] for m in MODELS],title=LN[l]);ax.tick_params(length=0)
 fig.colorbar(im,ax=axs,shrink=.7,label='Random mean minus actual WAPE (pp)');fig.suptitle('Geographic advantage relative to random mappings')
 figure('F03_geographic_advantage',fig,actual[actual.structure!='2'],random_sources,'Geographic advantage over the random mean (pp). Counts show random mappings with lower WAPE than the actual hierarchy, using a tolerance of 1e-8 pp.','Advantage=random mean−actual,positive means actual lowerWAPE;counts strictbetter after1e-8pptolerance;notpvalues.','random comparison main','이번 최종본은 인계 정의에 맞춰 평균−실제를 사용한다. 이전 G13의 중앙값−실제와 구분한다. 둘째 줄은 실제보다 우수한 배치 수다.')
 # A small standalone accounting CSV and paired bias CSV support interpretation without redundant plots.
 bias=read(P/'postprocess/airport_bias.csv');csv(bias,'airport_bias_and_volume',[P/'postprocess/airport_bias.csv'],'bias %; historical mean movement counts; group0/1/2','Signed bias=100sum(pred−actual)/sumactual. Volume mean from2016–2021;rank split24/24/23,not official airport size.')
 # Negative diagnostics: appendix plot only, all zero cases retained in heatmaps.
 fig,axs=plt.subplots(1,2,figsize=(10,7),layout='constrained')
 for ax,column,title in zip(axs,['negative_pct','nodewise_zero_gain_pp'],['Negative issued forecasts (%)','Diagnostic WAPE reduction (pp)']):
  v=nm.pivot(index='model',columns='structure',values=column).loc[MODELS,KS].to_numpy();im=ax.imshow(v,cmap='YlOrRd',vmin=0,aspect='auto')
  for i in range(11):
   for j in range(4):ax.text(j,i,fmt(v[i,j],4 if column=='negative_pct' else 6),ha='center',va='center',fontsize=7,color='white' if v[i,j]>.65*v.max() else '#222')
  ax.set(xticks=range(4),xticklabels=[KN[k] for k in KS],yticks=range(11),yticklabels=[N[m] for m in MODELS],title=title);ax.tick_params(length=0);fig.colorbar(im,ax=ax,shrink=.7)
 fig.suptitle('Actual-hierarchy MinT-S: negative airport forecasts')
 figure('F07_negative_diagnostics',fig,nm,[NEG/'level_impact.csv'],'Negative airport forecast rates and diagnostic WAPE reductions after nodewise zeroing. Values refer to actual-hierarchy MinT-S forecasts.','negative_pct of166×28×71issuedforecasts;WAPE reduction original−nodewisezero, pp.','appendix only','음수의 발생 빈도와 제거 가능한 WAPE를 구분한다. 전체 공항 영향과 개별 공항 집중은 S08 및 affected-node CSV를 함께 읽는다.')
 # Captions and figure snippets; all stand-alone inputs, no changes to main.
 for rec in CAPTIONS:
  if rec['type']!='figure':continue
  p=OUT/'figures'/f"{rec['id']}.tex";cap=rec['caption'].replace('%',r'\%').replace('1e-8',r'$10^{-8}$')
  p.write_text('\n'.join([r'\begin{figure}[!htbp]',r'\centering',r'\includegraphics[width=\linewidth]{figures/pdf/'+rec['id']+r'.pdf}',r'\caption{'+cap+'}',r'\label{fig:artifact-'+rec['id'].replace('_','-')+'}',r'\end{figure}','']))
  add(p,'tex_figure',[], 'See matched figure and CSV','Portable snippet relative to artifact root; graphicx required.',caption=rec['caption'],placement=rec['placement'])
 pd.DataFrame(CAPTIONS).to_csv(OUT/'captions.csv',index=False)
 # Concise bilingual data definitions and reproducibility materials.
 dictionary={'wape_pct':'100*sum absolute forecast error / sum absolute observed movements over level nodes, issued origins and horizons; repeated target dates retained. Unit %.', 'gain_2_minus_k_pp':'WAPE2−WAPEk; pp; positive=improvement.', 'A_pp':'sample-total two-to-four gain minus Airport two-to-four gain; pp.', 'C_pp':'Airport WAPE−sample-total WAPE; A=C4−C2.', 'actual_advantage_vs_random_mean_pp':'Mean random WAPE−actual geographic WAPE; pp; positive=actual better.', 'random_sd_pp':'Sample SD across30random mappings(ddof=1),not training-seed SD.', 'random_better_count':'Number of random WAPEs < actual−1e-8pp. Descriptive; not p-value.', 'tie_count':'abs(random−actual)<=1e-8pp; all30 two-level mappings tied.', 'sample_sd':'Sample SD of seed-wise metric across2021,2022,2023,ddof=1.', 'iqr_pp':'Q3−Q1 of71airport gains; NumPy/pandas linear quantile interpolation.', 'negative_pct':'100*number of negative issued forecasts / number of issued forecasts.', 'nodewise_zero_gain_pp':'Original WAPE minus WAPE after each negative prediction set to zero, diagnostic only; may break coherence.', 'bottom_zero_then_sum':'Zero airport negatives then rebuild aggregates; saved coherent diagnostic only.', 'sample_total':'Sum of arrivals+departures at71sampleairports; internal ID europe retained only in CSVs for traceability.'}
 (OUT/'data_dictionary.json').write_text(json.dumps(dictionary,ensure_ascii=False,indent=2)+'\n')
 (OUT/'reproducibility/interval_method.json').write_text(json.dumps(method,indent=2)+'\n')
 shutil.copyfile(track(P/'inference/method.json'),OUT/'reproducibility/source_interval_method.json')
 # Source generator of reused figures is included as a reference, not a runnable artifact-root driver.
 shutil.copyfile(track(ROOT/'scripts/build_atm_feedback2_figures.py'),OUT/'code/reused_figure_generator_reference.py')
 (OUT/'code/requirements.txt').write_text(f'numpy=={np.__version__}\npandas=={pd.__version__}\nmatplotlib=={matplotlib.__version__}\nPillow=={__import__("PIL").__version__}\n')
 (OUT/'code/README.md').write_text('Run from any directory with the airport Python environment:\n\n`python outputs/atm_pipeline_artifacts/code/build_artifacts.py`\n\nThe verified input tree and existing figure pack must remain available. To preserve a completed pack, move the output directory aside and place this code at the same project-relative path before rebuilding. The driver rejects an existing ARTIFACTS_READY.json. No fitting, projection estimation, raw-data edits or TeX compilation occurs. Reused original figure-generator source is a reference and writes historical locations if run directly; use build_artifacts.py as the only entrypoint.\n')
 # Contact sheets; compact overview for visual checks.
 figs=[r for r in CAPTIONS if r['type']=='figure']
 for start in range(0,len(figs),4):
  fig,axs=plt.subplots(2,2,figsize=(13,12),layout='constrained')
  for ax in axs.flat:ax.axis('off')
  for ax,rec in zip(axs.flat,figs[start:start+4]):ax.imshow(plt.imread(OUT/'figures/png'/f"{rec['id']}.png"));ax.set_title(rec['id'])
  fig.savefig(OUT/'previews'/f'contact_{start//4+1:02}.png',dpi=140,bbox_inches='tight');plt.close(fig)
 # Cross-check artifact images and finite numeric payloads; source immutability.
 for p in (OUT/'figures/png').glob('*.png'):
  with Image.open(p) as img:img.verify()
 for p in (OUT/'tables').glob('*.tex'):
  t=p.read_text();assert r'\citet' not in t and 'Europe' not in t and t.count(r'\begin{table}')==t.count(r'\end{table}')==1
  assert t.count(r'\begin{tabular}')==t.count(r'\end{tabular}')==1
 CHECKS.update(figures=len(figs),tables=len(list((OUT/'tables').glob('*.tex'))),reused_figures=4,figures_readable=True,latex_not_compiled=True,seed_metrics_replayed=True,cancellation_identity=True,negative_gain_signs_preserved=True)
 assert all(sha(p)==h for p,h in manuscript_before.items());CHECKS['manuscripts_unchanged']=True
 assert all(sha(p)==h for p,h in SOURCES.items());CHECKS['tracked_inputs_unchanged']=True
 import importlib.util
 spec=importlib.util.spec_from_file_location('artifact_cross_verifier',OUT/'code/verify_artifacts.py');verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
 cross=verifier.verify();assert cross['status']=='passed';CHECKS['independent_artifact_cross_verification']=True
 report={'status':'passed','checks':CHECKS,'source_sha256':SOURCES,'manuscript_snapshot':manuscript_before,'interval_scope':method,'seed_recovery_findings':seed_replay,'training_performed':False,'manuscript_modified':False,'tex_compiled':False}
 (OUT/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 write_handoff(CAPTIONS,CHECKS,actual,ng,seed_replay)
 # Inventory every output including code; manifest and READY excluded to avoid recursive hashes.
 known={a['path']:a for a in ITEMS}
 for p in sorted(OUT.rglob('*')):
  if not p.is_file() or p.name in ['artifact_manifest.json','ARTIFACTS_READY.json'] or '__pycache__' in p.parts:continue
  key=str(p.resolve());entry=known.get(key,dict(path=key,kind='generation_code' if '/code/' in key else 'documentation_or_validation',source_results=list(SOURCES),units='See data_dictionary.json',calculation_definition='Generated from verified handoff and tracked existing paper assets.'))
  entry.update(sha256=sha(p),bytes=p.stat().st_size,generation_code=str(Path(__file__).resolve()));known[key]=entry
 manifest={'status':'verified','created_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'project_root':str(ROOT),'input_ready_path':str(H/'EXPERIMENT_READY.json'),'input_ready_sha256':sha(H/'EXPERIMENT_READY.json'),'active_manuscript':str(PAPER/'elsarticle-template-harv.tex'),'definitions':dictionary,'upstream_manifest':ready['experiment_manifest'],'source_results':[dict(path=p,sha256=h) for p,h in SOURCES.items()],'artifacts':[known[k] for k in sorted(known)]}
 mf=OUT/'artifact_manifest.json';mf.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 # Re-read all delivered hashes before the final atomic marker.
 for x in manifest['artifacts']:assert sha(x['path'])==x['sha256']
 final={'status':'ready','created_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'input_experiment_ready':{'path':str(H/'EXPERIMENT_READY.json'),'sha256':sha(H/'EXPERIMENT_READY.json')},'input_EXPERIMENT_READY_sha256':sha(H/'EXPERIMENT_READY.json'),'artifact_handoff':{'path':str(OUT/'artifact_handoff.md'),'sha256':sha(OUT/'artifact_handoff.md')},'artifact_manifest':{'path':str(mf),'sha256':sha(mf)},'validation':{'path':str(OUT/'validation.json'),'sha256':sha(OUT/'validation.json')},'models':MODELS,'random_repetitions':30,'checks':CHECKS}
 tmp=OUT/'.ARTIFACTS_READY.json.tmp';tmp.write_text(json.dumps(final,ensure_ascii=False,indent=2)+'\n')
 with tmp.open('rb') as f:os.fsync(f.fileno())
 os.replace(tmp,OUT/'ARTIFACTS_READY.json');print(json.dumps(CHECKS,ensure_ascii=False),flush=True)

def write_handoff(captions,checks,actual,ng,seed_replay):
 lines=['# ATM 논문 산출물 인계','','작성일: 2026-11-13 (Asia/Seoul). 입력 EXPERIMENT_READY의 검증된 11모형·30배치 완료 범위를 사용했다.','', '## 활성 원고 판단','','활성 원고는 `docs/paper_ATM_eng/elsarticle-template-harv.tex`다. 인계 문서의 지정, 사용자 영문판 우선 지시, 실제 main의 영문 abstract·Results 입력 연결, 영문판에만 반영된 placeins/flafter 및 최신 표 배치 설정이 일치한다. `paper_ATM`은 한국어 대응 원고와 기존 분석 자료의 보관 경로다. 두 원고 모두 변경하지 않았다.','', '## 공통 규칙','','- 표본 총계는 선택한 71개 공항의 일별 IFR 도착+출발 합이다. 모든 표·그림의 표시명은 Sample total이며 원본 CSV의 europe 내부 ID는 추적을 위해 유지한다.','- WAPE는 %, 차이는 pp. Δ(2−k)=WAPE2−WAPEk, 양수는 개선이다. A=Δ총계−Δ공항, C=공항WAPE−총계WAPE, A=C4−C2다.','- 실제 구성 우위는 인계 정의인 무작위 **평균** WAPE−실제 WAPE다. 이전 10모형 G13은 중앙값 기준이므로 이번 F03과 수치를 혼용하지 않는다.','- 모형 순서는 Seasonal naive, ETS, SARIMA, Ridge, Lasso, XGBoost, LSTM, Linear, NLinear, DLinear, OLinear, TimeMixer다. Seasonal naive는 T01과 중간수준 Base 표에만 포함한다.','- T02는 Airport BU·TD·OLS·WLS·MinT-S, 총계 TD·BU·OLS·WLS·MinT-S 순서다. Gap은 MinT-S와 최선 사이의 비음수 거리다. T03은 모형·수준별 최저 WAPE에 볼드, 절대 개선량 0.01 pp 이상에 연한 색을 적용한다. T04에는 볼드와 Worsened 열이 없다.','', '## 산출물 및 배치 제안','','| ID | 목적 / 권장 배치 | 파일 |','|---|---|---|']
 for r in captions:
  loc='tables/'+r['id']+'.tex' if r['type']=='table' else 'figures/pdf/'+r['id']+'.pdf'
  lines.append(f'| {r["id"]} | {r["placement"]} | [{r["type"]}]({loc}) · [CSV](data/{r["id"]}.csv) |')
 lines += ['', '표와 그림의 label은 artifact 접두어로 독립 지정했다. 기존 표를 교체할 때에는 원고의 기존 label을 유지하거나 참조를 함께 맞춘다. 각 그림은 PDF·PNG와 독립 figure TeX를 제공한다. figure TeX의 경로는 산출물 루트를 기준으로 하므로 원고에 옮길 때 경로를 맞춘다. 표는 booktabs·graphicx가 필요하고 T03은 xcolor의 table 옵션을 추가한다. 본문에는 F01·F03·F05를 우선 검토하고 공항 분포 F04는 4.4의 표와 함께 선택한다. F02 세 장은 F03의 전체 분포 근거로 부록에 배치한다. F06과 F07은 부록 우선이다. 상쇄·편향은 기반 CSV를 제공하며 F01과 중복되는 그림은 추가하지 않았다.','', '## 주요 해석','', '### 4.3 수준별 개선과 다중비교','','F01은 기존 검증 그림 M01을 그대로 재사용했다. 양수 A는 총계의 개선량이 더 크거나 악화량이 더 작다는 뜻이다. NLinear는 두 수준에서 모두 악화하면서 A가 양수다. S04는 11개 A의 근사 동시 구간을 주 블록 8과 민감도 4·13으로 제공한다. 주 설정에서 LSTM·Linear·DLinear·OLinear의 동시 구간 하한이 0보다 크며 Linear 하한은 0에 가깝다.','', '중심화 비학생화 max-absolute circular block bootstrap, 4,000회, seed20261111을 사용한 저장 결과다. 각 블록 길이 안의 11개 A가 하나의 family이며 세 길이 전체를 공동 보장하는 구간으로 쓰지 않는다. 고정 예측과 보정행렬에 조건부인 근사 평가기간 변동 구간이다. 개별 percentile 구간은 seed20261106의 별도 계산이며, Holm p값·max-t 구간으로 명명하지 않는다.','', '### 실제 계층과 무작위 대조','','F02의 별은 실제 지리적 구성, 점은 배치 30개, 상자는 Q1–Q3와 중앙값, 점선은 고정 2계층이다. 2계층은 모든 배치가 동일하므로 boxplot과 우열 순위를 만들지 않았다. F03의 첫 숫자는 평균−실제(pp), 둘째 숫자는 허용치 1e-8 pp를 적용해 실제보다 낮은 WAPE를 낸 무작위 배치 수/30이다. 빈도는 기술적 비교이며 p값 또는 미래 성능 확률이 아니다.','', '| 모형 | 4계층 Airport 실제 우위(pp) | 4계층 총계 실제 우위(pp) |','|---|---:|---:|']
 for m in MODELS:
  v=actual[(actual.model==m)&(actual.structure=='4')].set_index('level').actual_advantage_vs_random_mean_pp;lines.append(f'| {N[m]} | {v.airport:+.3f} | {v.europe:+.3f} |')
 lines += ['', '실제 4계층은 두 수준 모두 각각 9/11모형에서 무작위 평균보다 낮은 WAPE다. 그러나 2계층 대비 실제 계층의 개선은 공항 5/11, 총계 9/11이다. ETS의 극소 개선은 방향 집계에만 포함하고 실질적 효과로 강조하지 않는다. 무작위 재배치는 집계 패턴과 새 중간 예측을 함께 바꾸므로, 지리적 의미만의 순수 인과효과로 해석하지 않는다.','', '### 공항 분포와 상쇄·편향','','T04와 F04는 동일 공항에 대해 계산한 2계층 대비 개선량 분포다. 전체 Airport WAPE는 운항량을 가중하지만 개선 공항 비율은 공항에 같은 비중을 준다. IQR은 Q3−Q1의 폭이며 Q1–Q3 구간 자체와 구분한다. F06은 τ를 바꾼 개선 범위의 민감도다. cancellation_accounting.csv의 C 변화와 A는 항등식이며 원인 분리의 증거가 아니다. airport_bias_and_volume.csv는 편향 방향과 학습기간 운항량을 제공한다. 규모 그룹은 2016–2021 평균 운항량 순위의 24/24/23 분할이다.','', '### 보정 민감도','','F05·S07은 ETS·XGBoost·Linear 세 모형의 네 조건이다. h1은 보정행렬 추정 시차이며 모든 셀은 28시차 평가다. 주별/일별 원점 수는48/330, 구간별 오차 행은336/2310이다. 의존하는 행 수를 독립 표본 수로 쓰지 않는다. Linear 추가 calibration은 공통 원점에서 원래 예측과 최대0.0012340785 movements 차이가 있어, 모든 차이를 원점 수 증가만의 효과로 쓰지 않는다.','', '### seed 변동','','T01은 평균 예측의 정확도이며 S02·S03은 seed별 지표의 평균±표본 SD다. 두 값은 일반적으로 같지 않다. ETS·SARIMA는 단일 적합이다. DLinear·OLinear의 seed 예측은 기존 복구 bundle이며 원래 ensemble과 최대 절대 차이는 각각0.0022918601·0.1673939366 movements다. 복구 seed의 변동을 원래 ensemble의 완전 일치 재현으로 쓰지 않는다. 무작위 배치 SD와 학습 seed SD는 별개다.','', '### 음수 진단의 배치','','본문에는 필요한 경우 전체 수준 영향과 핵심 방향 유지에 관한 짧은 언급만 권한다. F07·S08·S09와 affected-node CSV는 부록용이다. MinT-S 공항의 nodewise zeroing WAPE 개선 최대는0.00202716 pp이며 OLinear·3-Region·LGSA에는305/4648개 음수(6.562%)와0.587009 pp의 공항별 제거 가능 WAPE가 집중된다. 전체 공항 수준의 작은 영향과 특정 공항의 집중을 나누어 설명한다.','', '각 노드 0 처리는 정합성을 보장하지 않는다. 공항 0 처리 후 재합산은 정합 진단이며 두 처리는 새 주 방법으로 선택된 결과가 아니다. 비교된 모든 방법의 표본 총계에 음수는 없다. OLS의 영향은 MinT-S보다 클 수 있으므로 MinT-S의 작은 영향을 모든 방법에 일반화하지 않는다. 무작위 전 배치와 민감도 전 조건의 음수 검사는 인계 범위 밖이다.','', '## 재현·검증','','[artifact_manifest.json](artifact_manifest.json)에 모든 산출물·생성 코드의 절대경로·SHA256·출처·계산 정의를 기록했다. [validation.json](validation.json)은 입력 해시·수치 대조·원고 불변 검사를 기록한다. CSV는 반올림 전 수치를 저장하며 표와 그림 표시만 반올림했다. 생성 코드는 [code/build_artifacts.py](code/build_artifacts.py), 실행 설명은 [code/README.md](code/README.md)다. 기존 그림의 원 생성 코드도 참고용으로 포함했다.','', '검증 범위: 인계 manifest4090개 파일 해시,12모형×4수준 Base 지표144개 배열 재계산,기존 Results4표 수치 일치,seed별 지표 재계산과 기존 CSV 일치,11×30 무작위 전체성·평균·SD·동률 재계산,실제 계층 참조 일치,상쇄 항등식,음수 진단 개선 부호,PDF/PNG 존재와 이미지 읽기,TeX 구조 정적 점검. 별도 검산 코드 verify_artifacts.py가 최종 표·그림 CSV를 원본 결과와 교차 대조하며 상세 기록은 reproducibility/artifact_cross_verification.json에 있다. 전체 원고 및 독립 TeX의 컴파일은 수행하지 않았다.','', 'E8 새 기간·운영 시나리오는 미수행 범위로 유지했다. 통계 구간의 실제 coverage를 새로 입증하지 않았고, 원래 실험 검산 보고서의 보장 범위를 확장하지 않았다. 본문·원자료·예측·원본 통계 파일은 변경하지 않았다. ARTIFACTS_READY는 모든 파일 해시 검증 후 마지막에 원자적으로 생성한다.','', '## 짧은 영문 캡션','']
 for r in captions:
  if r['type']=='figure':lines += [f'**{r["id"]}.** {r["caption"]}','']
 (OUT/'artifact_handoff.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
