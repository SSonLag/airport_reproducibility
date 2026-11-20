#!/usr/bin/env python3
"""Verify actual elsarticle PDFs, citations, retained numerical tables and editorial exclusions."""
from pathlib import Path
import sys,re,json,hashlib
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'docs/paper_economic_latex_2026-11-02';OLD=ROOT/'docs/paper_economic_comparison_2026-11-02'
sys.path.insert(0,'/tmp/airport-pdf-review')
import pypdfium2 as pdf

def main():
 assert (D/'checklist.md').exists()
 assert '과거에 같은 비교표로' in (D/'checklist.md').read_text()
 before={lang:(OLD/'archive_before_latex'/f'manuscript_{lang}.md').read_text() for lang in ('ko','en')}
 unified=(D/'all_models_paper_summary.json').exists();resnet=(D/'resnet_path_scores.json').exists();expected_bib=(31 if (D/"related_research_revision.json").exists() else 29 if (D/"metric_literature_sources.json").exists() else 26) if unified else (16 if resnet else 15);expected_inputs=13 if unified else 14 if (D/"family_coverage_verification.json").exists() else 13 if (D/"complete_results_coverage.json").exists() else (12 if resnet else 11);expected_cases=19 if unified else (6 if resnet else 4)
 expected_tables=['POOLED'] if unified else ['POOLED','RETROSPECTIVE'] if (D/'front_family_coverage.json').exists() else ['HEAD_INFERENCE','OVERLAY_ALL','POOLED','RETROSPECTIVE']
 banned=['같은 비교표로 모형을 선정','기록을 의미하지','Validation 개선의 Test 전이','Validation–Test 전이','Validation-to-Test transfer','validation-to-Test transfer','transfer failure','C3','look-a잔차모형','잔차모형를','잔차모형는','잔차모형와','주장하지 않는다','해석하지 않는다','의미하지 않는다','We do not claim','does not establish that a contemporaneous','after inspecting the existing Test','not a fresh holdout','README','archive_before_','style_review','체크리스트','checklist']
 report={'status':'passed','template':'elsarticle preprint,12pt,authoryear; elsarticle-harv','contributions':2,'validation_test_transfer_contribution_removed':True,'review_notes_excluded_from_compiled_documents':True,'editorial_notes_document':'checklist.md','three_path_comparison':'three_path_verification.json','documents':{}}
 bib=(D/'cas-refs.bib').read_text();bibkeys=set(re.findall(r'@\w+\{([^,]+),',bib));assert len(bibkeys)==expected_bib
 assert json.loads((D/'three_path_verification.json').read_text())['forecast_cells_recomputed']==4*expected_cases
 if unified:
  import csv
  with (D/'reconciliation_all_models.csv').open() as stream:assert len(list(csv.DictReader(stream)))==18
 else:assert json.loads((D/'reconciliation_all16_verification.json').read_text())['npz_metric_cells_recomputed']==32
 for lang,main in [('ko','elsarticle-template-harv'),('en','manuscript_en')]:
  text=(D/f'manuscript_{lang}.md').read_text();assert re.findall(r'^## (\d+)\.',text,re.M)==[str(i) for i in range(1,8)]
  assert 'TABLE_VALIDATION_TRANSFER' not in text
  assert 'TABLE_THREE_PATHS_START' in text.split('### 5.2')[0]
  if unified:
   assert re.findall(r'^### 4\.(\d+)',text,re.M)==(['1','2','3','4'] if (D/'experimental_design_revision.json').exists() else ['1','2','3'])
   assert re.findall(r'^### 5\.(\d+)',text,re.M)==['1','2','3']
   assert not re.search(r'^### .*ResNet',text,re.M)
   method=text.split('### 4.2')[1].split('### 4.3')[0]
   for model in ['Seasonal-7','Seasonal-364','ETS','ARIMA','SARIMA','Ridge','Lasso','XGBoost','LightGBM','Linear','NLinear','DLinear','OLinear','LSTM','Autoformer','TimeMixer','ResNet-18','ResNet-50']:assert model in method
  assert 'TABLE_BEFORE_AFTER' not in text
  for name in expected_tables:
   pat=r'<!-- TABLE_'+name+r'_START -->.*?<!-- TABLE_'+name+r'_END -->'
   expected=re.search(pat,before[lang],re.S).group()
   if (D/'daily_scope_revision.json').exists():expected='\n'.join(line for line in expected.splitlines() if not(line.startswith('|') and 'monthly' in line.lower()))
   if (D/'plain_labels_revision.json').exists():
    lines=expected.splitlines();expected='\n'.join('| '+' | '.join(v.strip() for v in line.strip('|').split('|')[1:])+' |' if line.startswith('|') else line for line in lines)
   assert re.search(pat,text,re.S).group()==expected,name
  source=(D/f'{main}.tex').read_text();assert r'\documentclass[preprint,12pt,authoryear]{elsarticle}' in source;assert r'\bibliographystyle{elsarticle-harv}' in source
  inputs=re.findall(r'\\input\{([^}]+)\}',source);assert len(inputs)==expected_inputs
  assert not any('checklist' in path or 'removed' in path for path in inputs)
  expanded=source
  for path in inputs:expanded+='\n'+(D/(path+'.tex')).read_text()
  assert len(re.findall(r'\\section\{',expanded))==expected_inputs
  intro=(D/'sections'/lang/'01.tex').read_text();assert r'\begin{itemize}' in intro and intro.count(r'\item ')==2
  assert intro.index(r'\begin{itemize}')>intro.index('Airport' if lang=='en' else '공항')
  assert 'TABLE_ALL16_RECON_START' in text
  for table in ['PATH_ABSOLUTE','PATH_RELATIVE','ALL_ABSOLUTE','ALL_RELATIVE']:assert 'TABLE_'+table+'_START' in text
  for metric in ['AveRelMAE','AveRelRMSE','AveRelMAPE','MSESS']:assert metric in text
  assert 'Seasonal-7' in text
  if (D/'daily_scope_revision.json').exists():assert 'Seasonal-12' not in text
  else:assert 'Seasonal-12' in text
  used=set()
  for group in re.findall(r'\\cite[pt]\{([^}]+)\}',expanded):used.update(group.split(','))
  assert used==bibkeys,(used-bibkeys,bibkeys-used)
  labels=re.findall(r'\\label\{([^}]+)\}',expanded)
  for nested in re.findall(r'\\input\{([^}]+)\}',expanded):
   if nested.startswith('tables/'):labels+=re.findall(r'\\label\{([^}]+)\}',(D/(nested+'.tex')).read_text())
  assert len(labels)==len(set(labels))
  for ref in re.findall(r'\\ref\{([^}]+)\}',expanded):assert ref in labels,ref
  log=(D/f'{main}.log').read_text()
  for error in ['undefined references','undefined on input','Missing character','Font Warning','! LaTeX Error','! Missing $','Undefined control sequence']:assert error not in log,error
  assert len(re.findall(r'\\bibitem\[', (D/f'{main}.bbl').read_text()))==expected_bib
  doc=pdf.PdfDocument(D/f'{main}.pdf');texts=[]
  for n in range(len(doc)):
   page=doc[n];raw=page.get_textpage().get_text_range();texts.append(raw)
   if n==0 or 'Table 1' in raw or 'Table 3' in raw or 'Figure 1' in raw:page.render(scale=1.4).to_pil().save(D/f'preview_{lang}_{n+1}.png')
  extracted='\n'.join(texts);compact=re.sub(r'\s+','',extracted)
  for phrase in banned:
   assert phrase not in text and phrase not in expanded,phrase
   assert re.sub(r'\s+','',phrase) not in compact,phrase
  numbers=(['19.1534','18.4236','13.4552','14.6485','6.9785','5.1906','6.3513'] if (D/'results_revision.json').exists() else ['5.7864','6.9785','5.1906','6.3513','1.1921','1.1607','5.5222','4.7407','6.6705','6.0488','10.4193','41.9419'])
  for number in numbers:assert number in extracted,number
  assert '?'*2 not in extracted
  (D/f'{main}_extracted.txt').write_text(extracted)
  widths=[float(x) for x in re.findall(r'Overfull \\hbox \(([\d.]+)pt',log)];assert all(x<3 for x in widths)
  report['documents'][lang]={'main_tex':main+'.tex','pdf':main+'.pdf','pages':len(doc),'main_sections':7,'appendices':expected_inputs-7,'numerical_tables_preserved':len(expected_tables),'new_three_path_tables':1,'all_model_reconciliation_tables':1,'introduction_itemized':False,'contributions_itemized':True,'additional_metric_tables':4,'economic_reference_cases':expected_cases,'removed_validation_transfer_tables':1,'bib_entries_and_used_keys':expected_bib,'undefined_references':0,'missing_glyph_or_font_warnings':0,'layout_overfull_pt':widths,'layout_underfull_count':log.count('Underfull \\hbox'),'pdf_sha256':hashlib.sha256((D/f'{main}.pdf').read_bytes()).hexdigest(),'markdown_sha256':hashlib.sha256((D/f'manuscript_{lang}.md').read_bytes()).hexdigest()}
 (D/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
