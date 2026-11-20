#!/usr/bin/env python3
"""Verify full result coverage, fixed placement, caption order, and PDF layout."""
from pathlib import Path
import sys,json,re
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,'/tmp/airport-pdf-review')
import pandas as pd
import pypdfium2 as pdf
from scripts.build_economic_latex import esc
D=ROOT/'docs/paper_economic_latex_2026-11-02';M=ROOT/'outputs/full_metrics_2026-11-02'
a=pd.read_csv(M/'airport_metrics.csv');coverage=json.loads((D/'complete_results_coverage.json').read_text())
if (D/'daily_scope_revision.json').exists():a=a[a.frequency.eq('daily')]
condition_count=len(a[['study','frequency','model','information']].drop_duplicates());assert coverage['supplement_airport_rows']==len(a) and coverage['supplement_conditions']==condition_count
supp=(D/'supplementary_results.tex').read_text();assert supp.count(r'\section{')==condition_count and supp.count(r'\begin{table}[H]')==2*condition_count
# Match every row and all numerical cells against the actual generated supplement.
for _,g in a.groupby(['study','frequency','model','information']):
 for cols in [['method','WAPE_pct','MAE','RMSE','MAPE_pct','MSE'],['method','AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS_vs_base','max_coherence_gap','mean_coherence_gap','normalized_coherence_error']]:
  for row in g[cols].itertuples(index=False,name=None):
   literal=' & '.join(esc(f'{v:.6f}' if isinstance(v,float) else str(v)) for v in row)+r'\\'
   assert literal in supp,literal
report={'status':'passed','supplement_conditions':condition_count,'airport_combinations':len(a),'numerical_cells_verified':len(a)*12,'documents':{}}
for lang,main in [('ko','elsarticle-template-harv'),('en','manuscript_en'),('supplement','supplementary_results')]:
 source=(D/f'{main}.tex').read_text();expanded=source
 if lang!='supplement':
  for rel in re.findall(r'\\input\{([^}]+)\}',source):
   t=(D/(rel+'.tex')).read_text();expanded+='\n'+t
   for table in re.findall(r'\\input\{([^}]+)\}',t):expanded+='\n'+(D/(table+'.tex')).read_text()
  assert expanded.count(r'\begin{table}[H]')+expanded.count(r'\begin{longtable}')==(15 if (D/'all_models_paper_summary.json').exists() else (16 if (D/'family_coverage_verification.json').exists() else 14))
  assert expanded.count(r'\begin{figure}[H]')==2
  for name in ['COMPLETE_RECON1','COMPLETE_RECON2','COMPLETE_ECON']:assert 'TABLE_'+name+'_START' in (D/f'manuscript_{lang}.md').read_text()
 assert '[htbp]' not in expanded
 log=(D/f'{main}.log').read_text()
 for bad in ['Float too large','Too many unprocessed floats','Missing character','Undefined control sequence','undefined references']:assert bad not in log,bad
 doc=pdf.PdfDocument(D/f'{main}.pdf');texts=[page.get_textpage().get_text_range() for page in doc]
 # Float placement is literal in-source. Caption sequence is independently checked in actual PDF text.
 joined='\n'.join(texts);captions=[v.strip() for v in re.findall(r'(?m)^Table[ \t]+(?:Appendix[ \t]+)?(?:[A-G]\.)?\d+[ \t]*\r?$',joined)]
 assert len(captions)==(2*condition_count if lang=='supplement' else (15 if (D/'all_models_paper_summary.json').exists() else (16 if (D/'family_coverage_verification.json').exists() else 14))),(lang,len(captions))
 if lang!='supplement':
  assert captions[:5]==['Table 1','Table 2','Table 3','Table 4','Table 5'],captions[:5]
  for i,t in enumerate(texts):
   if 'Table 4' in t or 'Table 5' in t or 'Table Appendix F.1' in t or 'Figure 1' in t:
    doc[i].render(scale=1.3).to_pil().save(D/f'complete_preview_{lang}_{i+1}.png')
 report['documents'][lang]={'pages':len(doc),'tables':len(captions),'fixed_placement':True,'oversized_float_warnings':0}
(D/'complete_results_layout_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
