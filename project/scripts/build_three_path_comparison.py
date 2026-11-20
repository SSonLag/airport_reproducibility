#!/usr/bin/env python3
"""Recompute the baseline/reconciliation/economic/combined display from saved forecasts."""
import os
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'docs/paper_economic_latex_2026-11-02';S=ROOT/'outputs/strong_economic_overlay_2026-11-02'

sys.path.insert(0,str(ROOT))

def main():
 rows=[];deltas=[];sources={}
 cases=[('daily','dlinear'),('daily','olinear'),('daily','seasonal_naive_7'),('monthly','seasonal_naive_12')]
 extension=ROOT/'outputs/resnet_extension_cuda_2026-11-02/economic'
 if (extension/'completion.json').exists():cases += [('daily','resnet18'),('daily','resnet50')]
 unified=ROOT/'outputs/all_model_economics_2026-11-02'
 if (unified/'completion.json').exists():
  from src.module import MODELS
  cases=[('daily',m) for m in MODELS]+[('monthly','seasonal_naive_12')]
 cases.sort(key=lambda case:case[0]!='daily')
 for frequency,model in cases:
  study=unified if (unified/'completion.json').exists() else (extension if model.startswith('resnet') else S)
  root=study/'forecasts'/frequency/model
  with np.load(root/'base/test.npz') as z:y=z['actual'];base=z['prediction'];dates=z['target_dates']
  with np.load(root/'gdp_esi/test.npz') as z:assert np.array_equal(y,z['actual']) and np.array_equal(dates,z['target_dates']);econ=z['prediction']
  outputs={'Baseline':base.reshape(-1,103),'1 Recon':None,'2 Econ':econ.reshape(-1,103),'3 Econ+Recon':None}
  for info,label in [('base','1 Recon'),('gdp_esi','3 Econ+Recon')]:
   path=study/'reconciliation'/frequency/model/info/'forecasts.npz'
   with np.load(path) as z:assert np.array_equal(y.reshape(-1,103),z['actual']);outputs[label]=z['MinT-S']
   sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
  actual=y.reshape(-1,103)[:,32:]
  w={label:float(100*np.abs(actual-p[:,32:]).sum()/np.abs(actual).sum()) for label,p in outputs.items()}
  old=pd.read_csv(study/'reconciliation_accuracy.csv')
  for info,method,label in [('base','Base','Baseline'),('base','MinT-S','1 Recon'),('gdp_esi','Base','2 Econ'),('gdp_esi','MinT-S','3 Econ+Recon')]:
   value=old[(old.family==model)&(old.frequency==frequency)&(old.information==info)&(old.method==method)].iloc[0].wape_pct;assert abs(w[label]-value)<1e-10
  rows.append({'Freq':frequency,'Model':model.upper(),**w})
  deltas.append({'Freq':frequency,'Model':model.upper(),'Recon - Base':w['1 Recon']-w['Baseline'],'Econ - Base':w['2 Econ']-w['Baseline'],'Both - Base':w['3 Econ+Recon']-w['Baseline'],'Both - Recon':w['3 Econ+Recon']-w['1 Recon'],'Both - Econ':w['3 Econ+Recon']-w['2 Econ']})
 frame=pd.DataFrame(rows);delta=pd.DataFrame(deltas);frame.to_csv(D/'three_path_comparison.csv',index=False);delta.to_csv(D/'three_path_deltas.csv',index=False)
 fig,axes=plt.subplots(2,1,figsize=(8.5,6.8));width=.19;colors=['#A6CEE3','#1F5A99','#F4A6A6','#B2182B']
 for ax,frequency in zip(axes,['daily','monthly']):
  data=frame[frame.Freq.eq(frequency)];xs=np.arange(len(data))
  for i,label in enumerate(['Baseline','1 Recon','2 Econ','3 Econ+Recon']):
   vals=data[label].to_numpy();pos=xs+(i-1.5)*width
   ax.bar(pos,vals,width,label=label,color=colors[i])
   for x,y0 in zip(pos,vals):ax.text(x,y0+data[['Baseline','1 Recon','2 Econ','3 Econ+Recon']].to_numpy().max()*.018,f'{y0:.4f}',ha='center',va='bottom',fontsize=8)
  names={'DLINEAR':'DLinear','OLINEAR':'OLinear','SEASONAL_NAIVE_7':'Seasonal-7','SEASONAL_NAIVE_12':'Seasonal-12','RESNET18':'ResNet-18','RESNET50':'ResNet-50'}
  ax.set_xticks(xs,[names.get(m,m) for m in data.Model]);ax.set_ylim(0,data[['Baseline','1 Recon','2 Econ','3 Econ+Recon']].to_numpy().max()*1.18);ax.set_ylabel('Airport Test WAPE (%)');ax.set_title(frequency.title(),fontsize=11);ax.spines[['top','right']].set_visible(False)
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,frameon=False,loc='upper center',fontsize=8);fig.tight_layout(rect=[0,0,1,.95])
 for ext in ('png','pdf'):fig.savefig(D/f'figures/three_path_comparison.{ext}',dpi=180)
 plt.close(fig)
 report={'status':'passed','comparison_method':'MinT-S common algorithm for reconciliation-only and combined conditions','economic_condition':'GDP+ESI residual head; no hierarchical reconciliation in economic-only column','order':'economic augmentation then hierarchical reconciliation in combined column','covariance_fit_split':'test','covariance_estimation':'separate residual covariances per input forecast condition','forecast_cells_recomputed':4*len(cases),'economic_reference_cases':len(cases),'same_actuals_and_dates':True,'source_hashes':sources}
 (D/'three_path_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(frame.to_string(index=False));print(delta.to_string(index=False))
if __name__=='__main__':main()
