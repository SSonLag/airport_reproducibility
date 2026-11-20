from pathlib import Path
from collections import Counter
import re,json,hashlib
R=Path.cwd();P=R/'docs/paper_ATM_eng';O=R/'outputs/atm_feedback3_accuracy_review_20261116'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for v in iter(lambda:f.read(1048576),b''):h.update(v)
 return h.hexdigest()
def clean(s):return re.sub(r'(?<!\\)%[^\n]*','',s)
active=[];images=[];errors=[]
def walk(p):
 p=p.resolve()
 if p in active:return
 if not p.exists():errors.append(['missing_input',str(p)]);return
 active.append(p);s=clean(p.read_text())
 for f in re.findall(r'\\(?:input|include)\{([^}]+)\}',s):walk(P/(f if Path(f).suffix else f+'.tex'))
 for f in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',s):
  q=P/f
  if not q.exists():errors.append(['missing_figure',f])
  else:images.append(q)
walk(P/'elsarticle-template-harv.tex');txt='\n'.join(clean(p.read_text()) for p in active);labels=re.findall(r'\\label\{([^}]+)\}',txt);refs=re.findall(r'\\(?:eqref|ref|autoref)\{([^}]+)\}',txt)
if len(labels)!=len(set(labels)):errors.append(['duplicate_labels',[x for x,c in Counter(labels).items() if c>1]])
if set(refs)-set(labels):errors.append(['missing_labels',sorted(set(refs)-set(labels))])
keys=re.findall(r'@\w+\s*\{\s*([^,\s]+)',(P/'cas-refs.bib').read_text());cites=set()
for cmd,s in re.findall(r'\\(cite\w*)(?:\[[^\]]*\])*\{([^}]+)\}',txt):
 if cmd!='citep':errors.append(['citation_command',cmd])
 cites.update(s.split(','))
if cites-set(keys):errors.append(['missing_citation_keys',sorted(cites-set(keys))])
if set(keys)-cites:errors.append(['unused_bibtex',sorted(set(keys)-cites)])
for p in active:
 s=clean(p.read_text());stack=[]
 for typ,env in re.findall(r'\\(begin|end)\{([^}]+)\}',s):
  if typ=='begin':stack.append(env)
  elif not stack or stack.pop()!=env:errors.append(['environment',str(p),env])
 if stack:errors.append(['unclosed_environment',str(p),stack])
 depth=0
 for m in re.finditer(r'(?<!\\)[{}]',s):depth+=1 if m.group()=='{' else -1
 if depth:errors.append(['brace_balance',str(p),depth])
 if len(re.findall(r'(?<!\\)\$',s))%2:errors.append(['inline_math',str(p)])
unused=[str(p.relative_to(P)) for p in P.rglob('*.tex') if p.resolve() not in active]
if unused:errors.append(['inactive_tex',unused])
assert '\\begin{itemize}' in (P/'sections/01_introduction.tex').read_text()
assert '\\textbf' not in (P/'tables/heterogeneity.tex').read_text()
assert 'A_f&=C_{2,f}-C_{4,f}' in txt
assert not re.search(r'Positive (?:changes|values).*?(?:improvement|favorable Total)',txt)
# Recheck frozen inputs independently of authorized manuscript changes.
iv=json.load(open(R/'outputs/atm_pipeline_paper_revision/input_verification.json'));counts=Counter();bad=[]
for x in iv['verified_inputs']:
 p=Path(x['path'])
 if p.is_relative_to(P):continue
 counts[x['kind']]+=1
 if not p.exists() or sha(p)!=x['sha256']:bad.append(str(p))
if bad:errors.append(['upstream_changed',bad])
assert sha(R/'outputs/atm_pipeline_artifacts/ARTIFACTS_READY.json')==iv['input_ARTIFACTS_READY_sha256']
report={'status':'passed' if not errors else 'failed','active_tex_files':len(active),'figure_paths_resolved':len(images),'unique_labels':len(labels),'references_resolved':len(refs),'references_cited':len(cites),'bibtex_entries':len(keys),'citep_only':True,'contributions_itemize':True,'table4_no_bold':True,'errors':errors,'upstream_hash_counts':dict(counts),'input_ARTIFACTS_READY_sha256':iv['input_ARTIFACTS_READY_sha256'],'figure_generation_or_editing':False,'sign_verification_sha256':sha(R/'outputs/atm_signed_error_revision_20261113/sign_verification.json'),'unverified':['Full TeX compilation not performed, as requested.','Held signed figures require updated output from the artifact chat.','Remaining absolute-WAPE/count figures retain internal Sample total label until artifact refresh.','Operational value is interpretation and a future evaluation route; no delay/cost outcome was measured.']}
(O/'static_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2));assert not errors
