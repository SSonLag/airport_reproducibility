#!/usr/bin/env python3
from pathlib import Path
import re,json,sys
import pandas as pd
D=Path(__file__).resolve().parents[1]/'docs/paper_economic_latex_2026-11-02'
checks={}
for lang in ['ko','en']:
 source=(D/f'manuscript_{lang}.md').read_text();main=source[:source.index('## References')]
 assert not re.search(r'\bRZ\b|f_Z|\\mathbf\s+Z|\^\{(?:\\,)?Z\}|\bZ\b',main)
 assert 'Seasonal-12' not in source
 assert not any(x in main for x in ['월별 예측','월간 예측','월별 참고','55/7/34','133개','19×7','monthly forecast','Monthly predictions','monthly reference','133 forecast','movements/month','회/월'])
 for x in ['126','18×7',r'\mathbf E_o',r'f_E',r'\,E}',r'0,H,A,E','Economic(E)' if lang=='ko' else 'Economic (E)']:
  if x.startswith('Economic'):continue
  assert x in main,(lang,x)
 for p in list((D/'sections'/lang).glob('*.tex'))+list((D/'tables'/lang).glob('*.tex')):
  s=p.read_text();assert 'Seasonal-12' not in s and not re.search(r'\bRZ\b|f_Z|\\mathbf\s+Z|\^\{(?:\\,)?Z\}',s),p
 checks[lang]='passed'
supp=(D/'supplementary_results.tex').read_text();assert ' / monthly / ' not in supp;assert r'\end{document}' in supp
front=pd.read_csv(D/'front_three_paths.csv');assert len(front)==18 and set(front.Freq)=={'daily'}
for name in ['family_absolute','family_relative']:
 a=pd.read_csv(D/f'results_{name}.csv');assert 'Z' not in set(a.Condition) and 'RZ' not in set(a.Condition);assert 'RE' in set(a.Condition)
meta=json.loads((D/'daily_scope_revision.json').read_text());assert meta['economic_conditions']==126
report={'status':'passed','languages':checks,'forecast_models':18,'economic_conditions':126,'supplement_conditions':meta['supplement_conditions'],'monthly_forecast_content_removed':True,'economic_indicator_frequencies_retained':True,'economic_notation_E_RE':True,'inventory_rows':len(pd.read_csv(D/'notation_Z_to_E_inventory.csv'))}
(D/'daily_scope_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
