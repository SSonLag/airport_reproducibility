from pathlib import Path
from collections import Counter
import re,json,hashlib,csv
R=Path.cwd();P=R/'docs/paper_ATM_eng';O=R/'outputs/atm_feedback3_final_revision_20261116';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();errors=[];active=[];flat=[]
def walk(p,chain=()):
 if p in chain:raise ValueError('input cycle')
 active.append(p)
 for no,line in enumerate(p.read_text().splitlines(),1):
  line=re.sub(r'(?<!\\)%.*','',line)
  match=re.fullmatch(r'\s*\\(?:input|include)\{([^}]+)\}\s*',line)
  if match:
   name=match.group(1);q=P/(name if name.endswith('.tex') else name+'.tex');assert q.exists(),q;walk(q,chain+(p,))
  else:flat.append((p,no,line))
walk(P/'elsarticle-template-harv.tex');text='\n'.join(s for _,_,s in flat)
labels=re.findall(r'\\label\{([^}]+)\}',text);refs=re.findall(r'\\(?:ref|eqref|autoref)\{([^}]+)\}',text);assert len(labels)==len(set(labels));assert not set(refs)-set(labels)
keys=set(re.findall(r'@\w+\s*\{\s*([^,\s]+)',(P/'cas-refs.bib').read_text()));cites=set()
for cmd,entry in re.findall(r'\\(cite\w*)(?:\[[^\]]*\])*\{([^}]+)\}',text):assert cmd=='citep';cites.update(entry.split(','))
assert not cites-keys
for p in active:
 s=re.sub(r'(?<!\\)%[^\n]*','',p.read_text());stack=[]
 for typ,env in re.findall(r'\\(begin|end)\{([^}]+)\}',s):
  if typ=='begin':stack.append(env)
  else:assert stack and stack.pop()==env,(p,env)
 assert not stack,p
 assert sum(1 if c=='{' else -1 for c in re.findall(r'(?<!\\)[{}]',s))==0,p
 assert len(re.findall(r'(?<!\\)\$',s))%2==0,p
assert '\\begin{itemize}' in (P/'sections/01_introduction.tex').read_text()
# Capture actual TeX counters, including captionof if it reappears.
app=False;section='';subsection='';secnum=0;subnum=0;appnum=-1;counts=Counter();frame=None;floats=[];mentions={}
def arg(line,cmd):
 m=re.search(r'\\'+cmd+r'(?:\[[^\]]*\])?\{',line)
 if not m:return None
 start=m.end();depth=1
 for i in range(start,len(line)):
  if line[i]=='{' and (i==0 or line[i-1]!='\\'):depth+=1
  if line[i]=='}' and (i==0 or line[i-1]!='\\'):depth-=1
  if depth==0:return line[start:i]
 raise ValueError((cmd,line))
for seq,(p,no,line) in enumerate(flat):
 if line.strip()==r'\appendix':app=True;continue
 name=arg(line,'section')
 if name is not None:
  section=name;subsection='';subnum=0
  if app:appnum+=1;counts=Counter()
  else:secnum+=1
 name=arg(line,'subsection')
 if name is not None:subsection=name;subnum+=1
 if frame is None:
  for key in re.findall(r'\\ref\{([^}]+)\}',line):mentions.setdefault(key,seq)
 for kind in ['table','figure']:
  if '\\begin{'+kind+'}' in line:
   assert frame is None;frame=dict(kind=kind,section=section,subsection=subsection,section_number=(chr(65+appnum) if app else str(secnum))+('.'+str(subnum) if subnum else ''),source=str(p.relative_to(P)),source_line=no,appendix=app,start=seq,asset='',caption='',label='')
 if frame:
  image=re.search(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',line)
  if image:frame['asset']=image.group(1);assert (P/frame['asset']).is_file()
  cap=arg(line,'caption')
  if cap is not None:frame['caption']=cap;counts[frame['kind']]+=1;frame['number']=(chr(65+appnum)+'.' if app else '')+str(counts[frame['kind']])
  label=arg(line,'label')
  if label:frame['label']=label
  if '\\end{'+frame['kind']+'}' in line:floats.append(frame);frame=None
assert frame is None
assert Counter(x['kind'] for x in floats)=={'table':36,'figure':12}
# Artifact ranges introduce the intermediate table labels as well.
for start,end in re.findall(r'\\ref\{([^}]+)\}--\\ref\{([^}]+)\}',text):
 names=[f['label'] for f in floats]
 if start in names and end in names:
  for key in names[names.index(start):names.index(end)+1]:mentions.setdefault(key,mentions.get(start,10**9))
for f in floats:
 f['introduced_before_float']=mentions.get(f['label'],10**9)<f['start']
 if not f['introduced_before_float']:errors.append(['missing_prior_callout',f['label']])
assert not errors,errors
before=json.load(open(O/'before_manifest.json'));preserved=[]
for rel,h in before.items():
 if rel.startswith(('tables/','figures/')):
  if rel.startswith('tables/') and sha(P/rel)!=h:
   original=(O/'before'/rel).read_text();current=(P/rel).read_text()
   oldrows=re.findall(r'\\begin\{tabular\}.*?\\end\{tabular\}',original,re.S);newrows=re.findall(r'\\begin\{tabular\}.*?\\end\{tabular\}',current,re.S)
   if oldrows!=newrows:
    numbers=lambda blocks:re.findall(r'[-+]?(?:\d+\.\d+|\.\d+)', '\n'.join(blocks))
    a,b=numbers(oldrows),numbers(newrows);assert len(a)==len(b),(rel,len(a),len(b))
    for x,y in zip(a,b):
     precision=lambda z:len(z.split('.')[1]);tol=max(.5*10**(-precision(x)),.5*10**(-precision(y)))+1e-10
     assert abs(float(x)-float(y))<=tol,(rel,x,y,tol)
  else:assert sha(P/rel)==h,rel
  preserved.append(rel)
assert len([x for x in floats if not x['appendix'] and x['kind']=='table'])==3
assert len([x for x in floats if not x['appendix'] and x['kind']=='figure'])==7
assert 'Detailed numerical results are in Table~\\ref{tab:artifact-S07-sensitivity}. Detailed' not in text
assert not re.search(r'Appendix~\\ref\{app:(?:random-hierarchies|airport-diagnostics|calibration-sensitivity|explanatory-diagnostics)\}',text)
# Verify updated narrative endpoints against the plotted verified statistics.
rows=list(csv.DictReader(open(R/'outputs/atm_pipeline_artifacts/data/F01_level_changes.csv')))
a=next(x for x in rows if x['model']=='dlinear' and x['level']=='paired contrast A' and x['block']=='8');b=next(x for x in rows if x['model']=='linear' and x['level']=='paired contrast A' and x['block']=='8')
assert f"[{float(a['low_pp']):.3f},{float(a['high_pp']):.3f}]"=='[-0.694,-0.219]';assert f"{float(b['high_pp']):.4f}"=='-0.0064'
(O/'artifact_inventory.json').write_text(json.dumps(floats,indent=2))
main=[x for x in floats if not x['appendix']];appendix=[x for x in floats if x['appendix']]
md='# 현재 영문 원고의 표·그림 배치\n\n2026-11-16. 활성 main의 input을 재귀 추적해 실제 표·그림 번호를 집계했습니다. 컴파일 전 TeX 연결 순서 기준입니다.\n\nMain: `docs/paper_ATM_eng/elsarticle-template-harv.tex`\n\n총 **표 36개·그림 12개**: 본문 표3개·그림7개, 부록 표33개·그림5개입니다. 이전 목록에서 빠진 temporal_design.png의 captionof도 실제 번호에 포함되며, 이번에는 일반 figure로 정리했습니다.\n'
for title,group in [('본문',main),('부록',appendix)]:
 md+='\n## '+title+'\n\n| 번호 | 위치 | 내용 | 파일 |\n|---|---|---|---|\n'
 for x in group:
  path=P/(x['asset'] or x['source']);cap=x['caption'].replace('\\%','%').replace('|','\\|');md+=f"| {x['kind'].title()} {x['number']} | {x['section_number']} {x['subsection']} | {cap} | [{path.name}]({path}) |\n"
md+='\n## 배치 원칙\n\n- 본문은 기본예측→최소 보정→중간계층 효과→보정 설정→지리 구성→공항 분포 순서입니다.\n- 핵심 산출물마다 본문 소개→산출물→수치 해석→다음 질문 순서를 유지했습니다.\n- Figure 1은 지리 계층, Figure 2는 시간 설계, Results 그림은 Figure 3–7입니다. 기존 이미지 12개를 유지했습니다.\n- 부록 C의 checkpoint 표는 동시구간과 별도 서브섹션, D의 동일 원점 진단도 별도 서브섹션으로 구분했습니다. 표 번호는 유지했습니다.\n- 부록 H는 재현 설명만 포함합니다. 과거 G03·G16·F03·F07은 활성 그림에 포함하지 않았습니다.\n- 실제 페이지의 여백·float 위치는 컴파일 후 확인 항목입니다.\n'
(R/'docs/paper_ATM/active_artifact_inventory_20261116.md').write_text(md);(O/'placement_inventory.md').write_text(md)
changed=sorted(str(p.relative_to(P)) for p in P.rglob('*') if p.is_file() and before.get(str(p.relative_to(P)))!=sha(p))
(O/'changed_files.md').write_text('# Overleaf 변경 파일\n\n기준: `docs/paper_ATM_eng/`. Main document 경로는 동일합니다. 초록·핵심 주장·재학습 검증·재현 설명을 반영했습니다.\n\n'+''.join('- `'+x+'`\n' for x in changed))
report=dict(status='passed',active_tex=len(active),table_count=36,figure_count=12,main_tables=3,main_figures=7,appendix_tables=33,appendix_figures=5,labels=len(labels),refs=len(refs),references=len(cites),citep_only=True,contributions_itemize=True,all_floats_introduced_before_inclusion=True,existing_table_cells_rounding_consistent_and_images_preserved=len(preserved),table_notes_changed=['tables/a_seed_recovery_provenance.tex','tables/a_seed_recovery_contrasts.tex'],main_document_path_changed=False,main_document_content_changed=True,scientific_calculations_performed=False,new_images_generated=False,errors=errors,unverified=['Full compilation and resulting page placement were not checked, as requested.','Concurrent table-precision updates are preserved; changed numeric displays were checked for rounding consistency.'])
(O/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
