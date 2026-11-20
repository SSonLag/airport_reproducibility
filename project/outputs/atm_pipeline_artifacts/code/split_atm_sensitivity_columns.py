#!/usr/bin/env python3
"""Separate origins and weighting in the sensitivity table without altering statistics."""
from pathlib import Path
import re,json,hashlib,shutil,csv,io,os
R=next(p for p in Path(__file__).resolve().parents if (p/'src/prospective_experiment.py').is_file());O=R/'outputs/atm_pipeline_artifacts';P=R/'docs/paper_ATM_eng/tables/a_sensitivity.tex'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ready=json.loads((O/'ARTIFACTS_READY.json').read_text());manifest=json.loads((O/'artifact_manifest.json').read_text());(O/'ARTIFACTS_READY.json').unlink()
t=P.read_text();before=[];lines=[]
for line in t.splitlines():
 if re.match(r'^(ETS|XGBoost|Linear) & ',line):
  cells=line.split(' & ');before.append(cells[-3:])
  if len(cells)==5:
   origin,weight=cells[1].split(' / ');cells=cells[:1]+[origin,weight]+cells[2:]
  assert len(cells)==6;line=' & '.join(cells)
 lines.append(line)
t='\n'.join(lines)+'\n';t=t.replace(r'\begin{tabular}{llrrr}',r'\begin{tabular}{lrlrrr}').replace('Model & Origins / weighting & Airport','Model & Origins & Weighting & Airport')
after=[line.split(' & ')[-3:] for line in t.splitlines() if re.match(r'^(ETS|XGBoost|Linear) & ',line)];assert before==after and len(after)==12
P.write_text(t);shutil.copyfile(P,O/'tables/a_sensitivity.tex')
# Preserve the unrounded values while exposing the same two design variables in the backing CSV.
p=O/'data/calibration_sensitivity_changes.csv';rows=list(csv.DictReader(p.open()));fields=list(rows[0])
for f in ['origins','weighting']:
 if f not in fields:fields.append(f)
for row in rows:
 row['origins']='48' if row['condition'].startswith('weekly') else '330';row['weighting']='h=1' if row['condition'].endswith('h1') else 'bands'
with p.open('w') as stream:
 w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(rows)
p=O/'data/table_cells_a_sensitivity.csv';cells=[]
for line in t.splitlines():
 if ' & ' in line and not line.startswith('\\'):
  cells.append(dict(table_part=1,row_index=len(cells),cells_json=json.dumps([re.sub(r'\\\\\s*$','',x).strip() for x in line.split(' & ')])))
with p.open('w') as stream:
 w=csv.DictWriter(stream,fieldnames=['table_part','row_index','cells_json']);w.writeheader();w.writerows(cells)
shutil.copyfile(__file__,O/'code/split_atm_sensitivity_columns.py')
p=O/'changed_files.json';changes=json.loads(p.read_text());p.write_text(json.dumps(sorted(set(changes+[str(P)])),ensure_ascii=False,indent=2)+'\n')
p=O/'validation.json';v=json.loads(p.read_text());v['sensitivity_columns']={'origins_and_weighting_separate':True,'rows':12,'displayed_statistics_unchanged':True};p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
# Refresh the complete inventory and then reseal atomically.
entries={x['path']:x for x in manifest['artifacts']}
for p in O.rglob('*'):
 if not p.is_file() or p.name in ['artifact_manifest.json','ARTIFACTS_READY.json']:continue
 key=str(p.resolve());entry=entries.get(key,dict(path=key,generation_code=str(O/'code/split_atm_sensitivity_columns.py'),source_results=[str(P)],units='Origins count; Weighting category; error changes pp',calculation_definition='Column split only; underlying statistics unchanged.'));entry.update(sha256=sha(p),bytes=p.stat().st_size);entries[key]=entry
manifest['artifacts']=[entries[k] for k in sorted(entries)];(O/'artifact_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
for x in manifest['artifacts']:assert sha(x['path'])==x['sha256']
ready['artifact_manifest']['sha256']=sha(O/'artifact_manifest.json');ready['checks']['sensitivity_origins_weighting_separate']=True
p=O/'.ARTIFACTS_READY.json.tmp';p.write_text(json.dumps(ready,ensure_ascii=False,indent=2)+'\n');os.replace(p,O/'ARTIFACTS_READY.json');print('12 rows: Origins / Weighting split; displayed statistics unchanged; manifest verified.')
