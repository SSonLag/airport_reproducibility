#!/usr/bin/env python3
"""Ensure every family is visible in Results and complete results remain available."""
from pathlib import Path
import re,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,'/tmp/airport-pdf-review')
import pandas as pd
import pypdfium2 as pdf
D=ROOT/'docs/paper_economic_latex_2026-11-02';coverage=json.loads((D/'family_coverage_verification.json').read_text());f=pd.read_csv(D/'family_representative_results.csv')
a=pd.read_csv(ROOT/'outputs/full_metrics_2026-11-02/airport_metrics.csv');a=a[a.study.eq('forecasters')]
assert len(coverage['families'])==9 and f.Model.nunique()==10 and len(f)==20
assert len({x for family in coverage['families'] for x in family['members']})==18
checked=0
for family in coverage['families']:
 assert family['representatives'] and set(family['representatives'])<=set(family['members'])
 for model in family['representatives']:
  q=f[(f.Family==family['family'])&(f.Model==model)];assert set(q.Method)=={'Base','MinT-S'}
  for row in q.itertuples():
   ref=a[(a.model==model)&(a.method==row.Method)].iloc[0]
   for metric in ['WAPE_pct','MAE','RMSE','MAPE_pct','AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS_vs_base']:assert abs(getattr(row,metric)-ref[metric])<1e-10;checked+=1
for lang,main in [('ko','elsarticle-template-harv'),('en','manuscript_en')]:
 s=(D/f'manuscript_{lang}.md').read_text();results=s[s.index('## 5.'):s.index('## 6.')]
 for table in ['FAMILY_ABSOLUTE','FAMILY_RELATIVE']:
  block=re.search('<!-- TABLE_'+table+'_START -->.*?<!-- TABLE_'+table+'_END -->',results,re.S).group()
  if table=='FAMILY_RELATIVE':
   assert '| Base |' not in block and 'Seasonal-7' not in block
   if (D/'results_revision.json').exists():assert block.count('| RH |')==9 and block.count('| RE |' if (D/'daily_scope_revision.json').exists() else '| RZ |')==9
   else:assert block.count('| MinT-S |')==9
  for family in coverage['families']:
   if table=='FAMILY_RELATIVE' and family['family']=='Seasonal':continue
   assert family['family'] in block
 for table in ['COMPLETE_RECON1','COMPLETE_RECON2']:
  assert 'TABLE_'+table+'_START' not in results
  assert 'TABLE_'+table+'_START' in s.split(('## 부록 F.' if lang=='ko' else '## Appendix F.') if (D/'all_models_paper_summary.json').exists() else ('## 부록 G.' if lang=='ko' else '## Appendix G.'))[1]
 doc=pdf.PdfDocument(D/f'{main}.pdf');texts=[p.get_textpage().get_text_range() for p in doc];table_pages=[]
 for i,t in enumerate(texts):
  for number in [4,5]:
   if re.search(r'(?m)^Table '+str(number)+r'\r?$',t):table_pages.append(i+1)
  if re.search(r'(?m)^Table [45]\r?$',t):
   doc[i].render(scale=1.5).to_pil().save(D/f'family_preview_{lang}_{i+1}.png')
 assert len(table_pages)==2
 coverage[lang+'_representative_table_pages']=table_pages
coverage['absolute_relative_cells_verified']=checked;coverage['results_family_coverage_verified']=True
(D/'family_coverage_verification.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in coverage.items() if k!='families'},ensure_ascii=False,indent=2))
