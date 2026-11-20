#!/usr/bin/env python3
"""Sort by Base WAPE and display matched family representatives in Table/Figure 2."""
import os
os.environ["MPLCONFIGDIR"]="/tmp/airport-matplotlib"
from pathlib import Path
import re,json,sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.figure_path_overlay import draw
D=ROOT/'docs/paper_economic_latex_2026-11-02'
f=pd.read_csv(D/'front_three_paths.csv').sort_values(['Base','Model'],kind='stable').reset_index(drop=True);f.to_csv(D/'front_three_paths.csv',index=False);draw(f,D)
# One/two per architecture family: both seasonal periods, boosting implementations and CNN depths.
selected={'Seasonal-7','Seasonal-364','ARIMA','Lasso','XGBoost','LightGBM','OLinear','LSTM','Autoformer','TimeMixer','ResNet-18','ResNet-50'}
source=D/'results_head_inference_all_daily.csv'
current=pd.read_csv(D/'results_head_inference.csv')
if not source.exists() or current.Model.nunique()==18:current.to_csv(source,index=False)
t=pd.read_csv(source);t['Contrast']=t.Contrast.replace({'Change D':'Change'})
order=f[f.Model.isin(selected)].Model.tolist();ranks={m:i for i,m in enumerate(order)};contrast_order={'Before':0,'After':1,'Change':2}
t=t[t.Model.isin(selected)].copy();t['_rank']=t.Model.map(ranks);t['_contrast']=t.Contrast.map(contrast_order);t=t.sort_values(['_rank','_contrast']).drop(columns=['_rank','_contrast']).reset_index(drop=True);t.to_csv(D/'results_head_inference.csv',index=False);t.to_csv(D/'front_intervals.csv',index=False)
def table(df):
 def cell(v):return f'{0 if abs(v)<.00005 else v:.4f}' if isinstance(v,(float,np.floating)) else str(v)
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(cell(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))
change=r'\Delta\Delta\mathrm{WAPE}'
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text()
 s=re.sub(r'<!-- TABLE_HEAD_INFERENCE_START -->.*?<!-- TABLE_HEAD_INFERENCE_END -->',lambda m:'<!-- TABLE_HEAD_INFERENCE_START -->\n'+table(t)+'\n<!-- TABLE_HEAD_INFERENCE_END -->',s,flags=re.S)
 s=s.replace(r'\Delta_{\mathrm{before}}',r'\Delta\mathrm{WAPE}_{\mathrm{before}}').replace(r'\Delta_{\mathrm{after}}',r'\Delta\mathrm{WAPE}_{\mathrm{after}}')
 s=s.replace('$D<0$', '$'+change+'<0$').replace('$D$', '$'+change+'$').replace('D&=',change+'&=')
 if lang=='ko':
  s=s.replace('변화량 $'+change+'$','보정 전후 추가효과 차이 $'+change+'$')
  s=s.replace('변화량 D','보정 전후 추가효과 차이 $'+change+'$')
  s=s.replace('두 Δ의 단위는 %p이며 음수는 경제정보 예측의 오차가 더 작다는 뜻이다.',r'보정 전·후 $\Delta\mathrm{WAPE}$가 음수이면 경제정보 예측의 오차가 더 작다.')
  s=s.replace('D가 유의하게 음수인','보정 전후 추가효과 차이가 유의하게 음수인').replace('D는 각각','이 차이는 각각')
  old='표 2와 그림 2는 보정 전 추가효과, 보정 후 추가효과, 보정 전후 추가효과 차이 $'+change+'$를 제시한다.'
  new='표 2와 그림 2는 계열별 대표 12개 모형의 보정 전·후 $\\Delta\\mathrm{WAPE}$와 그 차이 $'+change+'$를 제시한다. Before와 After는 각각 Economic−History의 보정 전·후 차이, Change는 After−Before다. 모형 순서는 그림 1과 같은 Base WAPE 오름차순이다.'
  s=s.replace(old,new)
  marker='두 Δ의 단위는 %p이며'
  definition='보정 전후 추가효과 차이 $'+change+'$는 보정 후 $\\Delta\\mathrm{WAPE}$에서 보정 전 $\\Delta\\mathrm{WAPE}$를 뺀 값이며 단위는 %p다. '
  if definition not in s:s=s.replace(marker,definition+marker)
  s=s.replace('그림 1은 일별 18개 모형의 네 처리 경로를 보여준다.','그림 1은 일별 18개 모형의 네 처리 경로를 Base WAPE가 낮은 순서로 보여준다.')
  s=s.replace('![그림 2. 경제정보 추가효과와 보정 후 변화의 95% 구간.]','![그림 2. 대표 모형의 보정 전후 $\\Delta\\mathrm{WAPE}$와 추가효과 차이.]')
 else:
  s=s.replace('their change D','the change in the economic WAPE difference ($'+change+'$)')
  s=s.replace('D was significantly negative','The change in the economic WAPE difference was significantly negative')
  old='Table 2 and Figure 2 report economic increments before and after reconciliation and the change in the economic WAPE difference ($'+change+'$).'
  new='Table 2 and Figure 2 report 12 family representatives, ordered by ascending Base WAPE as in Figure 1. Before and After are the Economic-minus-History WAPE differences before and after reconciliation; Change is After minus Before, denoted $'+change+'$.'
  s=s.replace(old,new)
  definition='The change in the economic WAPE difference, $'+change+'$, subtracts the pre-reconciliation $\\Delta\\mathrm{WAPE}$ from its post-reconciliation value, in percentage points. '
  if definition not in s:s=s.replace('Both deltas use percentage points;',definition+'Both deltas use percentage points;')
  s=s.replace('Figure 1 presents all 18 daily models.','Figure 1 presents all 18 daily models in ascending order of Base WAPE.')
  s=s.replace('![Figure 2. Economic increments and their post-reconciliation change with 95% intervals.]','![Figure 2. Pre/post-reconciliation $\\Delta\\mathrm{WAPE}$ and its change for representative models.]')
 p.write_text(s)
fig,axes=plt.subplots(1,3,figsize=(10.4,5.6),sharey=True);ys=np.arange(len(order))
for ax,c,title,color in zip(axes,['Before','After','Change'],[r'$\Delta\mathrm{WAPE}_{before}$',r'$\Delta\mathrm{WAPE}_{after}$',r'$\Delta\Delta\mathrm{WAPE}$'],['#F4A6A6','#B2182B','#7F1D1D']):
 for i,model in enumerate(order):
  q=t[(t.Model==model)&(t.Contrast==c)].iloc[0];ax.hlines(i,q['CI low'],q['CI high'],color=color,lw=1.5);ax.plot(q['Delta pp'],i,'o',color=color,ms=4)
 ax.axvline(0,color='gray',ls='--',lw=.8);ax.set_title(title,fontsize=11);ax.set_xlabel('WAPE difference (pp)');ax.spines[['top','right']].set_visible(False)
axes[0].set_yticks(ys,order,fontsize=9);axes[0].invert_yaxis();fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(D/f'figures/front_family_changes.{ext}',dpi=180)
plt.close(fig)
meta={'status':'complete','sort':'Base WAPE ascending','figure1_models':f.Model.tolist(),'table2_models':order,'figure2_models':order,'table2_rows':len(t),'family_counts':t.drop_duplicates('Model').groupby('Family').size().to_dict(),'change_notation':r'\Delta\Delta\mathrm{WAPE}','testing_family_unchanged':54,'all_model_inference_retained':'results_head_inference_all_daily.csv'}
(D/'display_alignment_revision.json').write_text(json.dumps(meta,indent=2))
p=D/'results_revision.json';q=json.loads(p.read_text());q['figure2_cases']=len(order);q['table_rows']['HEAD_INFERENCE']=len(t);p.write_text(json.dumps(q,indent=2))
print(json.dumps({'table2_figure2_models':order,'table2_rows':len(t),'family_counts':meta['family_counts']}))
