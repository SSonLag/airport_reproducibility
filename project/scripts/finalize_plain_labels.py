#!/usr/bin/env python3
"""Use Delta WAPE, retain D for its change and remove redundant frequency labels."""
from pathlib import Path
import re,json,sys,os
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
D=ROOT/'docs/paper_economic_latex_2026-11-02'
def remove_frequency_columns(text):
 lines=text.splitlines();out=[];i=0
 while i<len(lines):
  if not lines[i].startswith('|'):out.append(lines[i]);i+=1;continue
  block=[]
  while i<len(lines) and lines[i].startswith('|'):block.append(lines[i]);i+=1
  rows=[[c.strip() for c in line.strip('|').split('|')] for line in block]
  drop=[j for j,c in enumerate(rows[0]) if c.lower() in ['freq','frequency','빈도']]
  if drop:rows=[[c for j,c in enumerate(row) if j not in drop] for row in rows];block=['| '+' | '.join(row)+' |' for row in rows]
  out.extend(block)
 return '\n'.join(out)+'\n'
def prose(s):
 s=s.replace(r'\Delta\Delta\mathrm{WAPE}','D')
 s=s.replace('추가효과 차이 $D$','추가효과 변화량 $D$')
 s=s.replace('보정 전후 추가효과 차이','보정 전후 추가효과 변화량')
 s=s.replace('Before와 After는 각각 Economic−History의 보정 전·후 차이, Change는 After−Before다.','Before와 After는 각각 보정 전·후의 $\\Delta\\mathrm{WAPE}$이며, D는 After−Before다.')
 s=s.replace('Before and After are the Economic-minus-History WAPE differences before and after reconciliation; Change is After minus Before, denoted $D$.','Before and After are the pre/post-reconciliation $\\Delta\\mathrm{WAPE}$ values; D is After minus Before.')
 s=s.replace('their change for representative models','their change for representative models')
 s=s.replace('Delta pp','ΔWAPE (%p)')
 # Changes in names/frequency are presentation-only; actual day units and publication titles remain.
 s=re.sub(r'\bdaily\s+','',s,flags=re.I);s=re.sub(r'\bdaily-','',s,flags=re.I);s=s.replace('일별 ','')
 return remove_frequency_columns(s)
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text();start=s.index('## References');end=s.index('## 부록 A.' if lang=='ko' else '## Appendix A.',start)
 s=prose(s[:start])+s[start:end]+prose(s[end:])
 # Table 2 includes both WAPE differences and D, with a shared percentage-point unit.
 pattern=r'<!-- TABLE_HEAD_INFERENCE_START -->.*?<!-- TABLE_HEAD_INFERENCE_END -->'
 def head(m):return m.group().replace('ΔWAPE (%p)','ΔWAPE / D (%p)').replace('| Change |','| D |')
 s=re.sub(pattern,head,s,flags=re.S)
 s=s.replace('![그림 2. 대표 모형의 보정 전후 $\\Delta\\mathrm{WAPE}$와 추가효과 차이.]','![그림 2. 대표 모형의 보정 전후 $\\Delta\\mathrm{WAPE}$와 변화량 D.]')
 s=s.replace('![Figure 2. Pre/post-reconciliation $\\Delta\\mathrm{WAPE}$ and its change for representative models.]','![Figure 2. Pre/post-reconciliation $\\Delta\\mathrm{WAPE}$ and change D.]')
 p.write_text(s)
# Internal numeric column names stay stable; display headers are rendered as mathematical notation.
t=pd.read_csv(D/'results_head_inference.csv');t.Contrast=t.Contrast.replace({'Change':'D','Change D':'D'});t.to_csv(D/'results_head_inference.csv',index=False);t.to_csv(D/'front_intervals.csv',index=False)
order=t.drop_duplicates('Model').Model.tolist();fig,axes=plt.subplots(1,3,figsize=(10.4,5.6),sharey=True)
for ax,c,title,color in zip(axes,['Before','After','D'],[r'$\Delta\mathrm{WAPE}_{before}$',r'$\Delta\mathrm{WAPE}_{after}$','D'],['#F4A6A6','#B2182B','#7F1D1D']):
 for i,model in enumerate(order):
  q=t[(t.Model==model)&(t.Contrast==c)].iloc[0];ax.hlines(i,q['CI low'],q['CI high'],color=color,lw=1.5);ax.plot(q['Delta pp'],i,'o',color=color,ms=4)
 ax.axvline(0,color='gray',ls='--',lw=.8);ax.set_title(title,fontsize=11);ax.set_xlabel(r'$\Delta\mathrm{WAPE}$ (%p)' if c!='D' else 'D (%p)');ax.spines[['top','right']].set_visible(False)
axes[0].set_yticks(np.arange(len(order)),order,fontsize=9);axes[0].invert_yaxis();fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(D/f'figures/front_family_changes.{ext}',dpi=180)
plt.close(fig)
p=D/'supplementary_results.tex';s=p.read_text().replace(' / daily / ',' / ').replace('All daily experimental','All experimental');p.write_text(s)
for name in ['display_alignment_revision.json','chapter3_revision.json']:
 p=D/name;q=json.loads(p.read_text())
 if name.startswith('display'):q['change_notation']='D';q['difference_notation']=r'\Delta\mathrm{WAPE}'
 else:q['contrasts']=['Delta_WAPE_before','Delta_WAPE_after','D','within_condition_reconciliation']
 p.write_text(json.dumps(q,indent=2))
(D/'plain_labels_revision.json').write_text(json.dumps({'WAPE_difference':r'\Delta\mathrm{WAPE}','change':'D','frequency_display_labels_removed':True,'numeric_values_unchanged':True},indent=2))
print('Delta WAPE headers, D notation and unlabelled single-frequency presentation applied')
