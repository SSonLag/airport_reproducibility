"""Record portable snapshot hashes; no Git changes, fitting or uploading."""
from pathlib import Path
import hashlib,json,datetime,fnmatch
R=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(65536),b''):h.update(b)
 return h.hexdigest()
ready=R/'PACKAGE_READY.json'
if ready.exists():ready.unlink()
files=[];symlinks=[];too_large=[];lfs=[];normal=0;unique={}
for p in sorted(R.rglob('*')):
 if any(x in ['.git','__pycache__','work','.venv'] for x in p.relative_to(R).parts):continue
 if p.is_symlink():symlinks.append(str(p.relative_to(R)))
 if not p.is_file() or p.name in ['MANIFEST.json','PACKAGE_VERIFICATION.json','PACKAGE_READY.json','PACKAGE_READY.tmp']:continue
 h=sha(p);n=p.stat().st_size;rel=str(p.relative_to(R));files.append(dict(path=rel,bytes=n,sha256=h))
 is_lfs=p.suffix in ['.npz','.npy','.pt','.joblib']
 if is_lfs:lfs.append(rel);unique[h]=n
 else:normal+=n
 if n>100*2**20 and not is_lfs:too_large.append(rel)
assert not symlinks,symlinks;assert not too_large,too_large
provenance=json.loads((R/'PROVENANCE.json').read_text());assert not provenance['missing_source_files'],provenance['missing_source_files']
assets=list(__import__('csv').DictReader((R/'PAPER_ASSETS.csv').open()));assert all((R/x['path']).is_file() for x in assets)
resultfiles=list(__import__('csv').DictReader((R/'RESULT_FILES.csv').open()));assert all((R/x['path']).is_file() for x in resultfiles)
# Check the current READY anchors and artifact content, using the copied paths.
W=Path(provenance['source_workspace']);P=R/'project'
def mapped(x):
 q=Path(x);return P/q.relative_to(W) if q.is_absolute() and q.is_relative_to(W) else P/q
artifact=P/'outputs/atm_pipeline_artifacts';a=json.loads((artifact/'ARTIFACTS_READY.json').read_text());assert a['status']=='ready'
for key in ['artifact_handoff','artifact_manifest']:
 obj=a[key];assert sha(mapped(obj['path']))==obj['sha256']
m=json.loads((artifact/'artifact_manifest.json').read_text());artifact_checks=0
for row in m['artifacts']:
 p=mapped(row['path']);assert p.is_file(),p;assert sha(p)==row['sha256'],p;artifact_checks+=1
manifest={'format':1,'files':files};(R/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
checks=dict(status='passed',file_count=len(files),total_bytes=sum(x['bytes'] for x in files),lfs_files=len(lfs),lfs_unique_content_bytes=sum(unique.values()),regular_git_bytes=normal,external_symlinks=symlinks,oversized_non_lfs_files=too_large,reproduction_index_entries=len(resultfiles),active_paper_assets=len(assets),current_artifact_revision=a.get('revision'),current_artifact_hashes_checked=artifact_checks,tests={'portable_smoke':'See PACKAGE_TESTS.md','saved_prediction_metrics':'See PACKAGE_TESTS.md'},upload_performed=False,git_initialized=False,scientific_artifacts_edited=False,final_publication_review_complete=False)
(R/'PACKAGE_VERIFICATION.json').write_text(json.dumps(checks,indent=2))
marker={'status':'ready_for_git_lfs_upload','manifest_sha256':sha(R/'MANIFEST.json'),'verification_sha256':sha(R/'PACKAGE_VERIFICATION.json'),'artifact_revision':a.get('revision'),'scope':'Reproducibility snapshot; final central-claim/publication review remains separate.'}
t=R/'PACKAGE_READY.tmp';t.write_text(json.dumps(marker,indent=2));t.replace(ready)
print(json.dumps(checks,indent=2))
