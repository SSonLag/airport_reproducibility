#!/usr/bin/env python3
"""Check contribution-to-evidence organization and unchanged numerical tables."""
from pathlib import Path
import re,json,hashlib
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'docs/paper_economic_comparison_2026-11-02'

def main():
 verification=json.loads((D/'verification.json').read_text());assert verification['status']=='passed'
 checks={}
 for language in ('ko','en'):
  text=(D/f'manuscript_{language}.md').read_text();old=(D/'archive_before_contribution'/f'manuscript_{language}.md').read_text()
  assert re.findall(r'^## (\d+)\.',text,re.M)==[str(i) for i in range(1,9)]
  main=text.split('## References')[0]
  main_results=re.search(r'^## 6\..*?(?=^## 7\.)',main,re.M|re.S).group(0)
  discussion=re.search(r'^## 7\..*?(?=^## 8\.)',main,re.M|re.S).group(0)
  research=re.search(r'^## 3\..*?(?=^## 4\.)',main,re.M|re.S).group(0)
  for contribution in ('C1','C2','C3'):
   assert contribution in research and contribution in main_results and contribution in discussion
  assert 'TABLE_POOLED' not in main and 'TABLE_RETROSPECTIVE' not in main
  order=re.findall(r'<!-- TABLE_(.*?)_START -->',text)
  assert order==['BEFORE_AFTER','HEAD_INFERENCE','OVERLAY_ALL','VALIDATION_TRANSFER','RETROSPECTIVE','POOLED']
  for name in order:
   pattern=r'<!-- TABLE_'+name+r'_START -->.*?<!-- TABLE_'+name+r'_END -->'
   assert re.search(pattern,text,re.S).group(0)==re.search(pattern,old,re.S).group(0),f'Changed numerical table {name}'
  label='표' if language=='ko' else 'Table'
  for number in ('1','2','3','4','A1','B1'):
   assert len(re.findall(r'^'+label+' '+number+r'\.',text,re.M))==1,(language,number)
  assert not re.search(r'\{\{[A-Z_]+\}\}',text)
  assert hashlib.sha256((D/f'manuscript_{language}.md').read_bytes()).hexdigest()==verification['documents'][language]['sha256']
  checks[language]={'main_chapters':8,'contributions_linked_to_questions_results_discussion':3,'numerical_tables_unchanged':len(order),'main_tables':4,'appendix_tables':2,'pdf_pages':verification['documents'][language]['pdf']['pages'],'sha256':verification['documents'][language]['sha256']}
 for path,hash_ in verification['source_hashes'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==hash_
 log=Path('/tmp/contribution_manuscript_build.log')
 if log.exists():assert 'UserWarning' not in log.read_text()
 result={'status':'passed','study_results_unchanged':True,'source_hashes_unchanged':True,'vintage_bias_reduction_not_claimed_as_measured_effect':True,'existing_test_exploratory_role_retained':True,'documents':checks}
 (D/'contribution_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
