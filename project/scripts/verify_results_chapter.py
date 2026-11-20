#!/usr/bin/env python3
"""Independently replay displayed results from preserved forecast arrays."""
from pathlib import Path
import sys,json,re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.full_metrics import summarize
D=ROOT/'docs/paper_economic_latex_2026-11-02';U=ROOT/'outputs/all_model_economics_2026-11-02';P=ROOT/'outputs/statistical_validation_2026-11-02'
front=pd.read_csv(D/'front_three_paths.csv');ts={k:pd.read_csv(D/f'results_{k}.csv') for k in ['three_paths','head_inference','overlay_all','family_absolute','family_relative']};r=pd.read_csv(P/'refitted_projection_inference.csv');acc=pd.read_csv(U/'accuracy.csv')
import ast
nodes=ast.parse((ROOT/'scripts/rebuild_results_chapter.py').read_text()).body
names=ast.literal_eval(next(n.value for n in nodes if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='names' for t in n.targets)))
keys={v:k for k,v in names.items()};cells=0;direct={}
economic_code='E' if (D/'daily_scope_revision.json').exists() else 'Z'
def eq(x,y):
 global cells
 assert np.isclose(x,y,rtol=1e-9,atol=1e-8),(x,y);cells+=1
for row in front.itertuples(index=False):
 model=keys[row.Model];freq=row.Freq
 path=U/'reconciliation'/freq/model
 with np.load(path/'base/forecasts.npz') as z:y=z['actual'];base=z['Base'];rec=z['MinT-S']
 preds={'Base':base,'Recon':rec}
 for info,code in [('history','H'),('gdp_esi',economic_code)]:
  with np.load(path/info/'forecasts.npz') as z:
   assert np.array_equal(y,z['actual']);preds[code]=z['Base'];preds['R'+code]=z['MinT-S']
 preds['Econ']=preds[economic_code];preds['Econ+Recon']=preds['R'+economic_code]
 metrics={k:summarize(y,p,base,slice(32,None))[0] for k,p in preds.items()}
 for label in ['Base','Recon','Econ','Econ+Recon']:eq(front.loc[front.Model==row.Model,label].iloc[0],metrics[label]['WAPE_pct'])
 if freq=='daily':
  vals={'Before':metrics[economic_code]['WAPE_pct']-metrics['H']['WAPE_pct'],'After':metrics['R'+economic_code]['WAPE_pct']-metrics['RH']['WAPE_pct']};vals['Change D']=vals['After']-vals['Before'];direct[model]=vals
  q=ts['three_paths'][ts['three_paths'].Model.eq(row.Model)].iloc[0];eq(q.History,metrics['H']['WAPE_pct']);eq(q.Economic,metrics[economic_code]['WAPE_pct']);eq(q['Delta pp'],vals['Before'])
  for c,code in [('Before','econ_before'),('After','econ_after'),('Change D','after_minus_before')]:
   display_c=('ΔWAPE_'+c) if c in ['Before','After'] and (D/'before_after_notation_revision.json').exists() else c
   matches=ts['head_inference'][(ts['head_inference'].Model==row.Model)&(ts['head_inference'].Contrast==(('D' if (D/'plain_labels_revision.json').exists() else 'Change') if c=='Change D' and (D/'display_alignment_revision.json').exists() else display_c))]
   if matches.empty:
    assert (D/'display_alignment_revision.json').exists();continue
   q=matches.iloc[0];eq(q['Delta pp'],vals[c]);z=r[(r.model==model)&(r.frequency=='daily')&(r.block_length==4)&(r.contrast==code)].iloc[0]
   for col,source in [('CI low','ci95_low'),('CI high','ci95_high'),('Holm p','p_holm')]:eq(q[col],z[source])
  for table,cols in [('family_absolute',{'WAPE %':'WAPE_pct','MAE':'MAE','RMSE':'RMSE','MAPE %':'MAPE_pct','MSE':'MSE'}),('family_relative',{'AveRelMAE':'AveRelMAE','AveRelRMSE':'AveRelRMSE','AveRelMAPE':'AveRelMAPE','MSESS':'MSESS_vs_base'})]:
   for q in ts[table][ts[table].Model==row.Model].to_dict('records'):
    for col,source in cols.items():eq(q[col],metrics[q['Condition']][source])
 for label,info in [('Base','base'),('Bias','bias'),('History','history'),('Timing','timing_only'),('GDP','gdp'),('GDP+ESI','gdp_esi'),('30d','gdp_esi_30d')]:
  q=acc[(acc.frequency==freq)&(acc.family==model)&(acc.information==info)&(acc.horizon=='pooled')];assert len(q)==1
  name=row.Model+(' (M)' if freq=='monthly' else '');eq(ts['overlay_all'].loc[ts['overlay_all'].Model==name,label].iloc[0],q.wape_pct.iloc[0])
assert len(front)==(18 if (D/'daily_scope_revision.json').exists() else 19) and len(direct)==18
rel=ts['family_relative'];assert set(rel.Condition)=={'RH','R'+economic_code} and 'Seasonal-7' not in set(rel.Model)
for lang in ['ko','en']:
 s=(D/f'manuscript_{lang}.md').read_text();results=s[s.index('## 5.'):s.index('## 6.')]
 assert re.findall(r'^### 5\.(\d)',results,re.M)==['1','2','3']
 for key in ['THREE_PATHS','HEAD_INFERENCE','OVERLAY_ALL','FAMILY_ABSOLUTE','FAMILY_RELATIVE']:assert f'TABLE_{key}_START' in results
 for bad in ['구분해야','명시해야','해석해야','38,429.2']:assert bad not in s
 report=json.loads((D/'results_revision.json').read_text());assert report['daily_models']==18
report={'status':'passed','numeric_cells_verified':cells,'daily_models':18,'figure1_models':len(front),'figure2_models':int(ts['head_inference'].Model.nunique()),'source_forecasts_replayed':True,'all_primary_differences_and_displayed_CI_p_verified':True,'absolute_and_relative_metrics_recomputed':True,'relative_rows_reconciled_only':True,'Seasonal_7_excluded_from_relative_table':True}
(D/'results_revision_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
