#!/usr/bin/env python3
"""Standardize active table precision from saved unrounded results; no experiments or compile."""
from pathlib import Path
import json,hashlib,re,csv,shutil,os
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np,pandas as pd
R=next(p for p in Path(__file__).resolve().parents if (p/'src/prospective_experiment.py').is_file());P=R/'docs/paper_ATM_eng';O=R/'outputs/atm_pipeline_artifacts';BACK=R/'outputs/atm_table_precision_20261116'
MS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer'];N=dict(zip(['seasonal_naive_364']+MS,['Seasonal naive','ETS','SARIMA','Ridge','Lasso','XGBoost','LSTM','Linear','NLinear','DLinear','OLinear','TimeMixer']));KS=['2','3-state','3-region','4'];LONG=dict(zip(KS,['2_airport_europe','3_airport_state_europe','3_airport_region_europe','4_full']));changed=[];sources={};display=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(name):
 p=O/'data'/f'{name}.csv';sources[str(p)]=sha(p);return pd.read_csv(p)
def f(x,d=3,sign=False):
 x=float(x)
 if abs(x)<.5*10**(-d):
  if sign:return f'{(0.0 if x==0 else x):+.{d}f}'
  return f'{0:.{d}f}'
 return f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
def best(v):return [r'\textbf{'+f(x)+'}' if abs(x-min(v))<=1e-8 else f(x) for x in v]
def write(rel,text):
 p=P/rel
 if p.read_text()==text:return
 q=BACK/'before'/rel
 if not q.exists():q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
 p.write_text(text);changed.append(str(p))
def rows(name,callback):
 p=P/'tables'/name;out=[];n=0
 for line in p.read_text().splitlines():
  match=next((m for m,nm in N.items() if line.startswith(nm+' & ')),None)
  if match is not None:
   old=line.split(' & ');new=callback(match,old);assert len(new)==len(old),(name,match,len(new),len(old));line=' & '.join(new)
   for col,cell in enumerate(new[1:],1):display.append(dict(table=name,model=match,column=col,displayed_cell=re.sub(r'\\\\\s*$','',cell)))
   n+=1
  out.append(line)
 assert n>0,name
 write('tables/'+name,'\n'.join(out)+'\n')
def end(cells):return cells+[r' \\'] if False else cells[:-1]+[cells[-1]+r' \\']
def main():
 BACK.mkdir(exist_ok=True)
 if (O/'ARTIFACTS_READY.json').exists():
  ready=json.loads((O/'ARTIFACTS_READY.json').read_text());(O/'ARTIFACTS_READY.json').unlink()
 else:
  ready=dict(status='ready',artifact_handoff=dict(path=str(O/'artifact_handoff.md'),sha256=sha(O/'artifact_handoff.md')),artifact_manifest=dict(path=str(O/'artifact_manifest.json'),sha256=sha(O/'artifact_manifest.json')),input_EXPERIMENT_READY_sha256=sha(R/'outputs/atm_pipeline_handoff/EXPERIMENT_READY.json'),checks=json.loads((O/'validation.json').read_text()).get('main_layout',{}))
 base=read('source_base_metrics');levels=read('source_reconciliation_metrics');td=read('source_top_down_metrics');seed=read('source_seed_metrics');pairs=read('airport_paired_changes');levelci=read('source_individual_level_intervals');aci=read('source_individual_contrast_intervals');joint=read('bootstrap_baseline_4000');sens=read('calibration_sensitivity_changes')
 def bm(m,l,metric):return float(base[(base.model==m)&(base.level==l)&(base['group']=='all')&(base.information=='base')&(base.method=='Unreconciled')][metric].iloc[0])
 def lm(m,k,l,method):return float(levels[(levels.model==m)&(levels.structure==LONG[k])&(levels.level==l)&(levels.method==method)&(levels.lead=='all')].wape_pct.iloc[0])
 for name,lev in [('forecasting.tex',['airport','europe']),('a_base_intermediate_levels.tex',['state','region'])]:
  rows(name,lambda m,c:end([N[m]]+[f(bm(m,l,metric),3 if metric=='wape_pct' else 2) for l in lev for metric in ['wape_pct','mae','rmse']]))
 def minimal(m,c):
  result=[N[m]]
  for l in ['airport','europe']:
   methods=['BU','TD','OLS','WLS','MinT-S'] if l=='airport' else ['TD','BU','OLS','WLS','MinT-S'];v=[]
   for method in methods:
    if method=='TD':x=float(td[(td.model==m)&(td.information=='base')&(td.structure==LONG['2'])&(td.level==l)&(td.lead=='all')].wape_pct.iloc[0])
    else:x=lm(m,'2',l,'Bottom-Up' if method=='BU' else method)
    v.append(x)
   gap=v[-1]-min(v);result+=best(v)+(['-'] if gap<=1e-8 else [f(gap).removeprefix('0')])
  return end(result)
 rows('minimal.tex',minimal)
 def expansion(m,c):
  result=[N[m]]
  for l in ['airport','europe']:
   v=[lm(m,k,l,'MinT-S') for k in KS];change=v[-1]-v[0];s=f(change,3,True)
   if abs(change)>=.01:s=r'\cellcolor[RGB]{'+('225,242,227' if change<0 else '250,226,226')+'}'+s
   result+=best(v)+[s]
  return end(result)
 rows('expansion.tex',expansion)
 p=P/'tables/expansion.tex';t=p.read_text().replace('changes smaller than 0.0005 pp in magnitude are shown as 0.000.', 'changes smaller than 0.0005 pp in magnitude retain their unrounded signs (e.g., $-0.000$).')
 if 'All WAPE values and error changes use three decimal places.' not in t:t=t.replace('WAPE is in \\%; error changes are in pp.', 'WAPE is in \\%; error changes are in pp. All WAPE values and error changes use three decimal places; changes smaller than 0.0005 pp in magnitude retain their unrounded signs (e.g., $-0.000$).')
 write('tables/expansion.tex',t)
 for name,k in [('a_reconciliation_state.tex','3-state'),('a_reconciliation_region.tex','3-region'),('a_reconciliation_full.tex','4')]:
  rows(name,lambda m,c:end([N[m]]+sum([best([lm(m,k,l,x) for x in ['Unreconciled','OLS','WLS','MinT-S']]) for l in ['airport','europe']],[])))
 for name,lev in [('a_seed_metrics_common.tex',['airport','europe']),('a_seed_metrics_intermediate.tex',['state','region'])]:
  def seeded(m,c):
   result=[N[m]]
   for l in lev:
    for metric in ['wape_pct','mae','rmse']:
     z=seed[(seed.model==m)&(seed.level==l)][metric];d=3 if metric=='wape_pct' else 2
     result.append('$'+f(z.mean(),d)+r' \pm '+f(z.std(ddof=1),d)+'$' if len(z) else f(bm(m,l,metric),d))
   return end(result)
  rows(name,seeded)
 # Ordinary airport summary differences at 3 decimals, shares at 2 decimals.
 def hetero(m,c):
  result=[N[m]]
  for k in KS[1:]:
   v=pairs[(pairs.model==m)&(pairs.structure==k)].error_change_pp;n=int((v<-1e-8).sum());result += [f'{n} ({100*n/71:.2f}\\%)',f(v.median(),3,True),f(v.quantile(.75)-v.quantile(.25))]
  return end(result)
 rows('heterogeneity.tex',hetero)
 for name,k in [('a_airport_hierarchy_state.tex','3-state'),('a_airport_hierarchy_region.tex','3-region'),('a_airport_hierarchy_full.tex','4')]:
  def quartile(m,c):
   v=pairs[(pairs.model==m)&(pairs.structure==k)].error_change_pp
   return end([N[m],str(int((v<-1e-8).sum())),str(int((v>1e-8).sum())),str(int((abs(v)<=1e-8).sum()))]+[f(x,3,True) for x in v.quantile([.25,.5,.75])])
  rows(name,quartile)
 # All point estimates AND interval endpoints in inference tables use 6 decimals.
 for name,l in [('a_hierarchy_intervals_airport.tex','airport'),('a_hierarchy_intervals_europe.tex','europe')]:
  def individual(m,c):
   z=levelci[(levelci.model==m)&(levelci.level==l)&levelci.contrast.eq('MinT-S_4_minus_2')].set_index('block_origins');v=float(z.loc[8,'delta_wape_pp'])
   return end([N[m],f(v,6,True)]+['$['+f(z.loc[b,'ci_low_pp'],6,True)+', '+f(z.loc[b,'ci_high_pp'],6,True)+']$' for b in [4,8,13]])
  rows(name,individual)
 def contrast(m,c):
  z=aci[aci.model==m].set_index('block_origins');return end([N[m],f(-z.loc[8,'europe_minus_airport_gain_pp'],6,True)]+['$['+f(-z.loc[b,'ci_high_pp'],6,True)+', '+f(-z.loc[b,'ci_low_pp'],6,True)+']$' for b in [4,8,13]])
 rows('a_level_gain_contrast.tex',contrast)
 def simultaneous(m,c):
  z=joint[joint.model==m].set_index('block');return end([N[m],f(z.loc[8,'A'],6,True)]+['$['+f(z.loc[b,'low'],6,True)+', '+f(z.loc[b,'high'],6,True)+']$' for b in [4,8,13]])
 rows('a_simultaneous.tex',simultaneous)
 # Sensitivity design columns stay separated; ordinary changes have 3 decimals.
 for_model={}
 for m in ['ets_ana_weekly','xgboost','linear']:
  z=sens[sens.model==m].set_index('condition');for_model[m]=z
 def sensitivity(m,c):
  origin=c[1];weight=c[2];cond=('weekly' if origin=='48' else 'daily')+('-h1' if weight=='h=1' else '-bands');z=for_model[m].loc[cond]
  return end([N[m],origin,weight]+[f(z[x],3,True) for x in ['airport_change_pp','total_change_pp','A_change_pp']])
 rows('a_sensitivity.tex',sensitivity)
 # Reconstruct rounded-zero signs from unrounded airport-size and bias results.
 def size_summary(m,c):
  z=pairs[(pairs.model==m)&(pairs.structure=='4')];out=[N[m]]
  for group in [0,1,2]:
   v=z[z.volume_group==group].error_change_pp;out += [f(v.median(),3,True),str(int((v<-1e-8).sum()))+'/'+str(len(v))]
  return end(out)
 rows('a_size_paired_gains.tex',size_summary)
 def bias_summary(m,c):
  z=pairs[(pairs.model==m)&(pairs.structure=='4')];v=z.absolute_bias_change_pp
  return end([N[m],f(z.two_level_bias_pct.median(),3,True),f(z.bias_pct.median(),3,True),f(v.median(),3,True),str(int((v<-1e-8).sum()))+'/71'])
 rows('a_bias_changes.tex',bias_summary)
 # Other numeric columns retain their established precision; zero changes stay signed.
 active=set()
 def walk(p):
  t=re.sub(r'(?<!\\)%[^\n]*','',p.read_text())
  for x in re.findall(r'\\input\{([^}]+)\}',t):
   q=P/x
   if not q.suffix:q=q.with_suffix('.tex')
   if q.parent==P/'tables':active.add(q)
   walk(q)
 walk(P/'elsarticle-template-harv.tex');active_n=len(active);float_n=sum(p.read_text().count(r'\begin{table}') for p in active)
 for p in sorted(active):
  t=p.read_text();out=[]
  for line in t.splitlines():
   if ' & ' in line and not line.startswith(('Model &',chr(92), ' & ')):
    if p.name=='a_negative_mints.tex':
     line=re.sub(r' & (0\.0+)(\s*\\\\)$',r' & +\1\2',line)
   out.append(line)
  write('tables/'+p.name,'\n'.join(out)+'\n')
 rel='sections/appendix/03_seed_variability_and_intervals.tex';t=(P/rel).read_text();t=t.replace("Endpoints are shown to three decimal places, with six decimals for Linear's near-zero upper endpoints under eight- and 13-origin blocks.", 'Point estimates and interval endpoints are shown uniformly to six decimal places.');write(rel,t)
 # Source values are unchanged. Audit the final numeric columns in all active files.
 assert all(sha(p)==h for p,h in sources.items())
 audit=[]
 for p in sorted(active):
  text=p.read_text();data_rows=[];inside=False;part=0
  for line in text.splitlines():
   if r'\begin{table}' in line:part+=1
   if r'\midrule' in line:inside=True;continue
   if r'\bottomrule' in line:inside=False
   if not inside or ' & ' not in line:continue
   cells=line.split(' & ');data_rows.append(dict(table_part=part,row_index=len(data_rows),cells_json=json.dumps([re.sub(r'\\\\\s*$','',x).strip() for x in cells],ensure_ascii=False)))
  columns={}
  for row in data_rows:
   for j,cell in enumerate(json.loads(row['cells_json'])[1:],1):
    for token in re.findall(r'[+-]?(?:\d+\.\d+|(?<!\d)\.\d+)',cell):columns.setdefault(j,set()).add(len(token.split('.')[1]))
  policy='parameter settings (not accuracy statistics)' if p.name=='a_model_settings.tex' else 'consistent per metric column'
  for j,digits in columns.items():
   if p.name!='a_model_settings.tex':assert len(digits)==1,(p.name,j,digits)
   audit.append(dict(table=p.name,column=j,decimal_places='/'.join(map(str,sorted(digits))),policy=policy))
  shutil.copyfile(p,O/'tables'/p.name);pd.DataFrame(data_rows).to_csv(O/'data'/f'table_cells_{p.stem}.csv',index=False)
 # Confirm Table3 is all three decimals, Table4 still has no bold, interval signs remain visible.
 for p in ['forecasting.tex','minimal.tex','expansion.tex']:
  for row in [a for a in audit if a['table']==p]:
   if p=='forecasting.tex':continue
   assert row['decimal_places']=='3'
 assert r'\textbf' not in (P/'tables/heterogeneity.tex').read_text()
 assert '-0.000608' in (P/'tables/a_simultaneous.tex').read_text() and '-0.000286' in (P/'tables/a_simultaneous.tex').read_text()
 pd.DataFrame(audit).to_csv(O/'data/decimal_precision_audit.csv',index=False);pd.DataFrame(display).to_csv(O/'data/table_precision_regenerated_cells.csv',index=False)
 policy={'WAPE_percent':3,'ordinary_change_pp':3,'MAE_RMSE_movements':2,'airport_share_percent':2,'individual_and_simultaneous_interval_tables':6,'bootstrap_stability':6,'negative_rate_percent':5,'negative_zeroing_change_pp':6,'seed_reinference_max_prediction_difference':6,'reconstruction_impact_pp':9,'final_fit_replication_diagnostics':6,'correlation':3,'raw_example_error_movements':1,'counts_origins_seeds':'integers','model_hyperparameters':'unchanged','rounded_zero':'Original sign retained for signed changes, including -0.000 and +0.000; exact zero displayed +0.000; unsigned metrics stay unsigned'}
 (O/'decimal_precision_policy.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2)+'\n')
 changed=sorted(set(globals()['changed']+[str(P/x.relative_to(BACK/'before')) for x in (BACK/'before').rglob('*.tex') if x.read_bytes()!=(P/x.relative_to(BACK/'before')).read_bytes()]));(O/'decimal_precision_changed_files.json').write_text(json.dumps(changed,ensure_ascii=False,indent=2)+'\n')
 lines=['# 표 소수점 표기 전면 점검','',f'활성 표 파일{active_n}개(표{float_n}개)를 점검했다. 같은 지표·열의 자릿수를 통일하고 원자료에서 다시 반올림했다. 원자료·예측·통계 계산은 변경하지 않았다.','','- WAPE·일반 변화량: 세 자리. Table3의 절대 WAPE와 Δ 모두 세 자리.','- MAE·RMSE: 두 자리. 공항 비율: 두 자리, 개수: 정수.','- 개별·동시구간 표: 점추정과 모든 끝점을 여섯 자리. Linear만 자릿수를 늘리는 예외를 없앴다.','- 음수 진단·bootstrap 안정성: 열별로 기존 다섯·여섯 자리 유지.','- 복원 영향 진단: 작은 수치 차이를 확인하는 목적에 맞춰 해당 열 전체에 여섯·아홉 자리 유지.','- 반올림 후 0인 변화량도 원값의 부호를 유지하여 +0.000 또는 −0.000으로 표시한다. 정확히 0인 변화량은 +0.000으로 표시하며, WAPE·비율 등 비음수 지표에는 부호를 추가하지 않는다.','- 학습률·dropout 등 모형 설정값은 결과 지표가 아니므로 변경하지 않았다.','','## 수정된 Overleaf 파일','']+['- ['+str(Path(p).relative_to(P))+']('+p+')' for p in changed]
 lines += ['', '전체 열별 점검: [decimal_precision_audit.csv](data/decimal_precision_audit.csv). 생성 코드: [standardize_atm_table_precision.py](code/standardize_atm_table_precision.py). 전체 컴파일은 수행하지 않았다.','']
 (O/'decimal_precision_review.md').write_text('\n'.join(lines)+'\n')
 # Refresh reproducibility records and atomic READY.
 rp=O/'code/README.md';rt=rp.read_text();step='\nFinal table-display step: run scripts/standardize_atm_table_precision.py after any earlier generation/layout step. It applies the column precision policy without changing unrounded statistics.\n'
 if 'Final table-display step:' not in rt:rp.write_text(rt+step)
 prior=json.loads((O/'changed_files.json').read_text());(O/'changed_files.json').write_text(json.dumps(sorted(set(prior+changed)),ensure_ascii=False,indent=2)+'\n');shutil.copyfile(__file__,O/'code/standardize_atm_table_precision.py')
 v=json.loads((O/'validation.json').read_text());v['decimal_precision']={'active_table_files':active_n,'table_floats':float_n,'all_numeric_result_columns_uniform':True,'source_statistics_unchanged':True,'changed_files':changed,'policy':policy};(O/'validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
 guide=(O/'artifact_handoff.md').read_text()
 if '## 表示' not in guide and '## 표 소수점' not in guide:guide+='\n## 표 소수점\n\n[소수점 표기 검토 및 수정 파일](decimal_precision_review.md)을 적용했다. 이전에 기재한 개별 셀의 자릿수 예외 대신 decimal_precision_policy.json의 열별 기준을 따른다.\n'
 (O/'artifact_handoff.md').write_text(guide)
 mf=json.loads((O/'artifact_manifest.json').read_text());old={x['path']:x for x in mf['artifacts']};items=[]
 for p in sorted(O.rglob('*')):
  if not p.is_file() or p.name in ['artifact_manifest.json','ARTIFACTS_READY.json']:continue
  key=str(p.resolve());entry=old.get(key,dict(path=key,generation_code=str(O/'code/standardize_atm_table_precision.py'),source_results=list(sources),units='See decimal_precision_policy.json',calculation_definition='Display rounding only, based on unchanged unrounded source results.'));entry.update(sha256=sha(p),bytes=p.stat().st_size);items.append(entry)
 mf['artifacts']=items;mf['decimal_precision_policy']=policy;mf['revision']='main_layout_precision_20261116';(O/'artifact_manifest.json').write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n')
 for x in items:assert sha(x['path'])==x['sha256']
 ready['revision']=mf['revision'];ready['created_kst']=datetime.now(ZoneInfo('Asia/Seoul')).isoformat();ready['artifact_manifest']['sha256']=sha(O/'artifact_manifest.json');ready['artifact_handoff']['sha256']=sha(O/'artifact_handoff.md');ready['checks']['table_precision_uniform']=True
 tmp=O/'.ARTIFACTS_READY.json.tmp';tmp.write_text(json.dumps(ready,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,O/'ARTIFACTS_READY.json');print(json.dumps({'active_tables_checked':active_n,'changed_files':changed},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
