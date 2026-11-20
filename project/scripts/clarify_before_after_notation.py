#!/usr/bin/env python3
"""Name WAPE contrasts symbolically; retain D = After - Before and all values."""
from pathlib import Path
import re,json,sys,os
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parents[1]/'docs/paper_economic_latex_2026-11-02'
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text().replace(r'\mathrm{before}',r'\mathrm{Before}').replace(r'\mathrm{after}',r'\mathrm{After}')
 if lang=='ko':
  old='표 2와 그림 2는 계열별 대표 12개 모형의 보정 전·후 $\\Delta\\mathrm{WAPE}$와 그 차이 $D$를 제시한다. Before와 After는 각각 보정 전·후의 $\\Delta\\mathrm{WAPE}$이며, D는 After−Before다.'
  new=r'표 2와 그림 2는 계열별 대표 12개 모형의 $\Delta\mathrm{WAPE}_{\mathrm{Before}}$, $\Delta\mathrm{WAPE}_{\mathrm{After}}$와 $D=\Delta\mathrm{WAPE}_{\mathrm{After}}-\Delta\mathrm{WAPE}_{\mathrm{Before}}$를 제시한다.'
  s=s.replace(old,new).replace('추가효과 변화량가','추가효과 변화량이')
 else:
  old='Table 2 and Figure 2 report 12 family representatives, ordered by ascending Base WAPE as in Figure 1. Before and After are the pre/post-reconciliation $\\Delta\\mathrm{WAPE}$ values; D is After minus Before.'
  new=r'Table 2 and Figure 2 report $\Delta\mathrm{WAPE}_{\mathrm{Before}}$, $\Delta\mathrm{WAPE}_{\mathrm{After}}$ and $D=\Delta\mathrm{WAPE}_{\mathrm{After}}-\Delta\mathrm{WAPE}_{\mathrm{Before}}$ for 12 family representatives in ascending Base WAPE order.'
  s=s.replace(old,new)
 s=s.replace('| Before |','| ΔWAPE_Before |').replace('| After |','| ΔWAPE_After |');p.write_text(s)
t=pd.read_csv(D/'results_head_inference.csv');t.Contrast=t.Contrast.replace({'Before':'ΔWAPE_Before','After':'ΔWAPE_After'});t.to_csv(D/'results_head_inference.csv',index=False);t.to_csv(D/'front_intervals.csv',index=False)
order=t.drop_duplicates('Model').Model.tolist();fig,axes=plt.subplots(1,3,figsize=(10.4,5.6),sharey=True)
for ax,c,title,color in zip(axes,['ΔWAPE_Before','ΔWAPE_After','D'],[r'$\Delta\mathrm{WAPE}_{Before}$',r'$\Delta\mathrm{WAPE}_{After}$','D'],['#F4A6A6','#B2182B','#7F1D1D']):
 for i,m in enumerate(order):
  q=t[(t.Model==m)&(t.Contrast==c)].iloc[0];ax.hlines(i,q['CI low'],q['CI high'],color=color,lw=1.5);ax.plot(q['Delta pp'],i,'o',color=color,ms=4)
 ax.axvline(0,color='gray',ls='--',lw=.8);ax.set_title(title,fontsize=11);ax.set_xlabel(r'$\Delta\mathrm{WAPE}$ (%p)' if c!='D' else 'D (%p)');ax.spines[['top','right']].set_visible(False)
axes[0].set_yticks(np.arange(len(order)),order,fontsize=9);axes[0].invert_yaxis();fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(D/f'figures/front_family_changes.{ext}',dpi=180)
plt.close(fig)
(D/'before_after_notation_revision.json').write_text(json.dumps({'D_definition':'DeltaWAPE_After - DeltaWAPE_Before','numeric_values_changed':False,'standalone_contrast_words_replaced':True},indent=2))
print('Symbolic contrast names applied; D definition and numerical values unchanged')
