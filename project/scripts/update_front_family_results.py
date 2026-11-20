#!/usr/bin/env python3
"""Expose all existing family results in Tables 1-3/Figures 1-2, without inventing economics."""
import os
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
from pathlib import Path
import sys,json,re
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.economic_experiment import gain_interval
from src.reexperiment import markdown_table
D=ROOT/'docs/paper_economic_latex_2026-11-02';A=ROOT/'outputs/full_metrics_2026-11-02';E=ROOT/'outputs/resnet_extension_cuda_2026-11-02';S=ROOT/'outputs/strong_economic_overlay_2026-11-02'
fam=json.loads((D/'family_coverage_verification.json').read_text())['families'];cases=[(x['family'],'daily',m) for x in fam for m in x['representatives']];cases+=[('Linear DL','daily','dlinear'),('Seasonal','monthly','seasonal_naive_12')]
names={'seasonal_naive_7':'Seasonal-7','seasonal_naive_12':'Seasonal-12','arima':'ARIMA','lasso':'Lasso','lightgbm':'LightGBM','olinear':'OLinear','lstm':'LSTM','autoformer':'Autoformer','timemixer':'TimeMixer','resnet18':'ResNet-18','resnet50':'ResNet-50','dlinear':'DLinear'}
a=pd.read_csv(A/'airport_metrics.csv');r1=[];r2=[];r3=[];plot=[];sources=[]
for family,freq,model in cases:
 unified=ROOT/'outputs/all_model_economics_2026-11-02'
 study=unified if (unified/'completion.json').exists() else (E/'economic' if model.startswith('resnet') else S)
 eco=study/'forecasts'/freq/model/'gdp_esi/test.npz';available=eco.exists()
 basepath=(E/'reconciliation'/model/'forecasts.npz') if freq=='daily' else study/'reconciliation'/freq/model/'base/forecasts.npz'
 with np.load(basepath) as z:y=z['actual'].reshape(-1,28 if freq=='daily' else 6,103);base=z['Base'].reshape(y.shape);recon=z['MinT-S'].reshape(y.shape)
 def w(p):return float(100*np.abs(y[:,:,32:]-p[:,:,32:]).sum()/np.abs(y[:,:,32:]).sum())
 values=[w(base),w(recon),np.nan,np.nan]
 if available:
  with np.load(eco) as z:assert np.array_equal(y,z['actual']);econ=z['prediction']
  with np.load(study/'reconciliation'/freq/model/'gdp_esi/forecasts.npz') as z:assert np.array_equal(y.reshape(-1,103),z['actual']);both=z['MinT-S'].reshape(y.shape)
  values[2:]=[w(econ),w(both)]
 r1.append({'Family':family,'Freq':freq,'Model':names[model],**dict(zip(['Base','Recon','Econ','Econ+Recon'],values))})
 points={};length=4 if freq=='daily' else 6
 comparisons=[('Recon','base',base,recon)]
 if available:
  with np.load(study/'forecasts'/freq/model/'history/test.npz') as z:history=z['prediction']
  comparisons += [('Econ','base',base,econ),('Econ','history',history,econ)]
 for path,control,b,p in comparisons:
  g=gain_interval(y[:,:,32:],b[:,:,32:],p[:,:,32:],length)
  row={'Family':family,'Model':names[model],'Path':path,'Control':control,'Delta pp':-g['improvement_pp'],'CI low':-g['ci95_high'],'CI high':-g['ci95_low']};r2.append(row)
  if control=='base':points[path]=row
  if path=='Econ' and control=='history':points['Econ vs history']=row
 info={'Family':family,'Freq':freq,'Model':names[model],'Base':values[0]}
 for label,code in [('Bias','bias'),('History','history'),('Timing','timing_only'),('GDP','gdp'),('GDP+ESI','gdp_esi'),('30d','gdp_esi_30d')]:
  file=study/'forecasts'/freq/model/code/'test.npz'
  if file.exists():
   with np.load(file) as z:assert np.array_equal(y,z['actual']);info[label]=w(z['prediction'])
  else:info[label]=np.nan
 r3.append(info);plot.append((f'{names[model]} ({"M" if freq=="monthly" else "D"})',values,points));sources.append({'family':family,'model':model,'frequency':freq,'economic_experiment_available':available,'base_source':str(basepath)})
def frame_table(rows):
 frame=pd.DataFrame(rows)
 for col in frame:
  if pd.api.types.is_numeric_dtype(frame[col]):frame[col]=frame[col].map(lambda v:'—' if pd.isna(v) else f'{(0. if abs(v)<.00005 else v):.4f}')
 return markdown_table(frame)
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';text=p.read_text()
 for key,rows in [('THREE_PATHS',r1),('HEAD_INFERENCE',r2),('OVERLAY_ALL',r3)]:text=re.sub(r'<!-- TABLE_'+key+r'_START -->.*?<!-- TABLE_'+key+r'_END -->',lambda m:'<!-- TABLE_'+key+'_START -->\n'+frame_table(rows)+'\n<!-- TABLE_'+key+'_END -->',text,flags=re.S)
 note=('표 1–3과 그림 1–2는 아홉 계열의 대표 모형을 공통으로 포함한다. —는 해당 경제정보 실험을 수행하지 않은 조건이다. 이 조건에서는 기준·계층 보정 결과만 표시한다. 그림의 D/M은 일별/월별을 뜻한다. 표 2와 그림 2의 차이는 처리 후−대조군 WAPE이며 구간은 개별 95% moving-block bootstrap 구간이다.' if lang=='ko' else 'Tables 1–3 and Figures 1–2 include representatives from all nine families. A dash denotes an economic experiment that was not performed; these cases display raw and reconciled forecasts. D/M in figures denotes daily/monthly forecasts. Differences in Table 2 and Figure 2 are processed minus control WAPE, with pointwise 95% moving-block bootstrap intervals.')
 text=re.sub(r'<!-- FRONT_FAMILY_NOTE_START -->.*?<!-- FRONT_FAMILY_NOTE_END -->\s*','',text,flags=re.S)
 pos=text.index('<!-- TABLE_THREE_PATHS_START -->');text=text[:pos]+'<!-- FRONT_FAMILY_NOTE_START -->\n'+note+'\n<!-- FRONT_FAMILY_NOTE_END -->\n\n'+text[pos:]
 text=text.replace('![그림 2. 경제정보 추가만 적용한 예측의 오차 증가량과 개별 95% 구간.]','![그림 2. 계열 대표 모형의 계층 보정 및 경제정보 추가에 따른 WAPE 변화와 개별 95% 구간.]').replace('![Figure 2. Economic-only error increases and individual 95% intervals.]','![Figure 2. Reconciliation and economic-augmentation WAPE changes with pointwise 95% intervals.]')
 text=text.replace('표 2. 경제정보만 추가한 예측과 기준 예측/history의 ΔWAPE 및 개별 95% 구간.','표 2. 계열 보정 및 경제정보 추가의 대조군 대비 ΔWAPE와 개별 95% 구간.')
 p.write_text(text)
colors=['#A6CEE3','#1F5A99','#F4A6A6','#B2182B'];ys=np.arange(len(plot));width=.18
fig,ax=plt.subplots(figsize=(8.5,8.2))
for j,label in enumerate(['Base','Recon','Econ','Econ+Recon']):ax.barh(ys+(j-1.5)*width,[v[1][j] for v in plot],height=width,label=label,color=colors[j])
ax.set_yticks(ys,[v[0] for v in plot]);ax.invert_yaxis();ax.set_xlabel('Airport Test WAPE (%)');ax.legend(ncol=4,loc='lower right',fontsize=9);ax.spines[['top','right']].set_visible(False);fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(D/f'figures/three_path_comparison.{ext}',dpi=180)
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,7.6),sharey=True)
for ax,path in zip(axes,['Econ vs history','Recon']):
 for i,(_,_,points) in enumerate(plot):
  if path in points:
   q=points[path];ax.errorbar(q['Delta pp'],i,xerr=[[q['Delta pp']-q['CI low']],[q['CI high']-q['Delta pp']]],fmt='o',capsize=3,color=('#B2182B' if path=='Econ vs history' else '#1F5A99'))
  else:ax.text(.52,i,'Not run',transform=ax.get_yaxis_transform(),ha='center',fontsize=8,color='gray')
 ax.axvline(0,ls='--',color='gray');ax.set_title('Economic information vs history' if path=='Econ vs history' else 'Reconciliation vs raw base');ax.set_xlabel('WAPE change (percentage points)');ax.spines[['top','right']].set_visible(False)
axes[0].set_yticks(ys,[v[0] for v in plot]);axes[0].invert_yaxis();fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(D/f'figures/front_family_changes.{ext}',dpi=180)
plt.close(fig)
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';text=p.read_text().replace('(figures/strong_deterioration.png)','(figures/front_family_changes.png)');p.write_text(text)
for name,rows in [('front_three_paths',r1),('front_intervals',r2),('front_information',r3)]:pd.DataFrame(rows).to_csv(D/f'{name}.csv',index=False)
(D/'front_family_coverage.json').write_text(json.dumps({'status':'passed','families':9,'cases':len(cases),'economic_cases':sum(v['economic_experiment_available'] for v in sources),'missing_economics':'explicit dash / Not run, never zero','tables':[1,2,3],'figures':[1,2],'sources':sources},ensure_ascii=False,indent=2))
print('Tables 1-3 and Figures 1-2 now cover all families; unrun economic cases marked explicitly')
