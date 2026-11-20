"""Author-side snapshot builder; copies files, never fits models or uploads."""
from pathlib import Path
import argparse,hashlib,json,shutil,sys,datetime,csv,re,os
p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args();W=a.workspace.resolve();OUT=Path(__file__).resolve().parents[1];PROJECT=OUT/'project';PROJECT.mkdir(exist_ok=True)
records={};missing=[];differences=[];archived=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(65536),b''):h.update(b)
 return h.hexdigest()
def copy(src,rel=None):
 src=Path(src)
 if not src.is_file():
  artifact=W/'outputs/atm_pipeline_artifacts'
  archive=W/'outputs/atm_pipeline_artifacts_before_feedback3_20261116'
  if src.is_relative_to(artifact) and (archive/src.relative_to(artifact)).is_file():
   replacement=archive/src.relative_to(artifact);archived.append({'original_path':str(src),'archive_path':str(replacement)});copy(replacement);return
  missing.append(str(src));return
 rel=Path(rel) if rel else Path('project')/src.relative_to(W);dst=OUT/rel
 if str(rel) in records:return
 dst.parent.mkdir(parents=True,exist_ok=True)
 h=sha(src)
 if not dst.exists() or sha(dst)!=h:shutil.copy2(src,dst)
 if sha(dst)!=h or sha(src)!=h:raise RuntimeError(f'Source changed during copy: {src}')
 records[str(rel)]={'path':str(rel),'source':str(src),'bytes':dst.stat().st_size,'sha256':h}
def tree(root,rel=None,suffixes=None):
 root=Path(root)
 if not root.exists():missing.append(str(root));return
 for base,dirs,files in os.walk(root,followlinks=True):
  dirs[:]=[d for d in dirs if d not in ['__pycache__','.git','.aws','.codex','.agents']]
  for n in sorted(files):
   src=Path(base)/n
   if n.endswith(('.pyc','.tmp')):continue
   if suffixes and src.suffix not in suffixes:continue
   copy(src,Path(rel)/src.relative_to(root) if rel else None)
# Source closure used by the prior verified scientific pipeline.
iv=json.loads((W/'outputs/atm_pipeline_paper_revision/input_verification.json').read_text())
for row in iv['verified_inputs']:
 src=Path(row['path'])
 if not src.is_relative_to(W):continue
 copy(src)
 if src.exists() and sha(src)!=row['sha256']:differences.append({'path':str(src.relative_to(W)),'prior_expected':row['sha256'],'current':sha(src)})
# Close references in the current artifact manifest as well as the prior input inventory.
current_manifest=json.loads((W/'outputs/atm_pipeline_artifacts/artifact_manifest.json').read_text())
for entry in current_manifest.get('artifacts',[]):
 for item in [entry.get('path'),entry.get('generation_code'),*entry.get('source_results',[])]:
  if isinstance(item,str):
   q=Path(item)
   if q.is_absolute() and q.is_relative_to(W) and q.is_file():copy(q)

# Include the complete input closure of the verified subsequent-period evaluation.
subseq=W/'outputs/atm_additional_period_analysis_20261116/verification.json'
if subseq.exists():
 vv=json.loads(subseq.read_text());assert vv['status']=='passed' and not vv['failures']
 for name,expected in vv['source_sha256'].items():
  source=Path(name);assert sha(source)==expected,source
  if source.is_relative_to(W):copy(source)

# Portable local code, selected manuscript snapshot, final outputs and exact audit records.
for root in ['src','scripts','tests']:tree(W/root,suffixes={'.py','.sh','.json'})
for root in ['docs/paper_ATM_eng','outputs/atm_pipeline_artifacts','outputs/atm_pipeline_artifacts_before_feedback3_20261116','outputs/atm_pipeline_handoff','outputs/atm_feedback3_accuracy_review_20261116','outputs/atm_top_down_selected_11_v1','outputs/seed_metric_recovery_20261110','outputs/atm_paper_artifact_placement_20261116','outputs/atm_feedback3_final_revision_20261116','outputs/atm_additional_period_analysis_20261116','outputs/atm_additional_period_2026AprSep_DO_v1','outputs/atm_table_precision_20261116','outputs/atm_level_name_revision_20261116','outputs/atm_temporal_rationale_20261116','outputs/atm_temporal_sections_link_20261116','outputs/atm_full_period_all11_2026Sep_v1','outputs/atm_temporal_followup_revision_20261118']:
 tree(W/root)
for name in ['input_verification.json','PAPER_READY.json','revision_summary.md','verification.json']:copy(W/'outputs/atm_pipeline_paper_revision'/name)
for root in ['docs/paper_ATM/feedback2_figures_20261112','docs/paper_ATM/feedback2_figures_10models_20261112']:
 tree(W/root)
# Materialize combined aliases as regular files so the package has no external links.
combined=W/'outputs/prospective_atm_selected_12_combined';protocol=json.loads((combined/'protocol.json').read_text());models=list(protocol['model_sources'])
for name in ['protocol.json','hierarchy.npz','completion.json']:copy(combined/name)
for m in models:
 root=Path(protocol['model_sources'][m]);sel=json.loads((combined/'selection'/m/'selection.json').read_text());c=sel['candidate_index']
 final_models=root/'models'/m/f'candidate_{c}'/'2021-12-31'
 if final_models.exists():tree(final_models)
 for prefix in [combined,root]:
  for path in [prefix/'protocol.json',prefix/'selection'/m/'selection.json',prefix/'test'/m/'forecasts.npz']:
   if path.exists():copy(path)
  for n in ['calibration.npz','test.npz','calibration_by_seed.npz','test_by_seed.npz']:
   path=prefix/'base'/m/f'candidate_{c}'/n
   if path.exists():copy(path)
# Training panel is exactly the data retained during the numerical review.
copy(W/'outputs/atm_feedback3_accuracy_review_20261116/saved_checks/raw_panel_used.npz','project/data/raw_panel_used.npz')
for n in ['ecb_rtd_gdp_history.csv','ecb_rtd_esi_history.csv']:copy(W/'dataset/economic_2026-11-02/raw'/n)
# Vendor small legacy model dependencies, including their evaluation imports.
legacy=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis')
tree(legacy/'src','project/vendor/legacy/src',suffixes={'.py','.json'})
tree(legacy/'scripts/evaluation','project/vendor/legacy/scripts/evaluation',suffixes={'.py','.json'})
# Preserve original scripts; provide separately labelled portable entry points.
source=W/'outputs/atm_feedback3_accuracy_review_20261116/rerun_models.py';original=source.read_text();patched=original.replace("ROOT=Path(__file__).resolve().parents[2]", "ROOT=Path(__file__).resolve().parents[1]/'project'")
patched=patched.replace("O=Path(__file__).parent;D=O/'rerun'", "O=Path(__file__).resolve().parents[1]/'work'/('refit_'+time.strftime('%Y%m%d_%H%M%S'));O.mkdir(parents=True,exist_ok=False);D=O/'rerun'")
patched=patched.replace("settings.update(output_dir=D/name,models=[name],candidate_grid=None,device='cpu',workers=2)","settings.update(output_dir=D/name,models=[name],candidate_grid=None,device='cpu',workers=2,data_panel=ROOT/'data/raw_panel_used.npz',legacy_root=ROOT/'vendor/legacy',economic_dir=ROOT/'dataset/economic_2026-11-02')")
(OUT/'tools/refit_portable.py').write_text(patched)
source2=W/'outputs/atm_feedback3_accuracy_review_20261116/verify_saved.py';patched2=source2.read_text().replace("R=Path(__file__).resolve().parents[2]", "R=Path(__file__).resolve().parents[1]/'project'")
patched2=patched2.replace("O=Path(__file__).parent;D=O/'saved_checks'", "O=Path(__file__).resolve().parents[1]/'work'/('statistics_'+__import__('time').strftime('%Y%m%d_%H%M%S'));O.mkdir(parents=True,exist_ok=False);D=O/'saved_checks'")
(OUT/'tools/statistics_portable.py').write_text(patched2)
(OUT/'PORTABILITY_CHANGES.json').write_text(json.dumps({'original_refit':str(source.relative_to(W)),'original_refit_sha256':sha(source),'portable_refit_sha256':sha(OUT/'tools/refit_portable.py'),'original_statistics':str(source2.relative_to(W)),'portable_statistics_sha256':sha(OUT/'tools/statistics_portable.py'),'changes':['Resolve project root relative to this repository.','Use bundled legacy code, raw panel, and required vintage files.','Write new runs into work/; preserved results are read-only inputs.'],'scientific_method_changed':False},indent=2))
# Normalize the reproduction index, retain original-path provenance separately.
index=W/'outputs/atm_feedback3_accuracy_review_20261116/saved_checks/reproduction_index.csv'
rows=list(csv.DictReader(index.open()))
for root in ['outputs/atm_additional_period_analysis_20261116','outputs/atm_additional_period_2026AprSep_DO_v1']:
 for f in (W/root).rglob('*'):
  if f.is_file() and '__pycache__' not in f.parts:rows.append({'model':'DLinear/OLinear','kind':'subsequent_period','path':str(f.relative_to(W))})
for row in rows:copy(W/row['path'])
with (OUT/'RESULT_FILES.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=['model','kind','path','included']);writer.writeheader()
 for row in rows:
  rel='project/'+row['path'];writer.writerow(dict(model=row['model'],kind=row['kind'],path=rel,included=(OUT/rel).is_file()))
active=[];visited=set();P=PROJECT/'docs/paper_ATM_eng'
def walk(q):
 if q in visited:return
 visited.add(q);s=re.sub(r'(?<!\\)%[^\n]*','',q.read_text())
 for name in re.findall(r'\\input\{([^}]+)\}',s):
  path=P/(name if name.endswith('.tex') else name+'.tex');walk(path)
 for kind,pattern in [('figure',r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}'),('table',r'\\input\{(tables/[^}]+)\}')]:
  for value in re.findall(pattern,s):
   path=P/(value+'.tex' if kind=='table' and not value.endswith('.tex') else value)
   active.append(dict(kind=kind,section=str(q.relative_to(P)),path=str(path.relative_to(OUT)),exists=path.is_file()))
walk(P/'elsarticle-template-harv.tex')
with (OUT/'PAPER_ASSETS.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=['kind','section','path','exists']);writer.writeheader();writer.writerows(active)
(OUT/'PROVENANCE.json').write_text(json.dumps({'created':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_workspace':str(W),'source_hash_deviations_since_prior_review':differences,'missing_source_files':missing,'historical_sources_archived':archived,'artifact_revision':json.loads((W/'outputs/atm_pipeline_artifacts/ARTIFACTS_READY.json').read_text()).get('revision'),'final_manuscript_and_figure_layout':'Includes feedback3_main_layout assets plus completed central-claim, same-seed refit and editorial revisions. PDF compilation and repository release remain manual.','canonical_accuracy_review':'project/outputs/atm_feedback3_accuracy_review_20261116/accuracy_report.md','all_payload_files_are_materialized_copies':True,'upload_performed':False},ensure_ascii=False,indent=2))
copy(W/'docs/paper_ATM/active_artifact_inventory_20261116.md')
(OUT/'ARTIFACT_PLACEMENT.md').write_text((W/'docs/paper_ATM/active_artifact_inventory_20261116.md').read_text().replace(str(W)+'/', 'project/'))
(OUT/'SOURCE_FILES.json').write_text(json.dumps(list(records.values()),indent=2))
print(json.dumps({'copied_files':len(records),'bytes':sum(x['bytes'] for x in records.values()),'prior_hash_deviations':len(differences),'missing':missing,'active_assets':len(active)},indent=2))
