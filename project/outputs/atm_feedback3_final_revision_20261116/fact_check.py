from pathlib import Path
import csv,json,re,hashlib
R=Path.cwd();O=R/'outputs/atm_feedback3_final_revision_20261116';P=R/'docs/paper_ATM_eng';D=R/'outputs/atm_feedback3_accuracy_review_20261116/rerun';base=list(csv.DictReader((D/'base_comparison.csv').open()));effects=list(csv.DictReader((D/'effect_comparison.csv').open()))
assert max(abs(float(x['difference_pp'])) for x in base)<.000040
original={x['model']:x for x in effects if x['execution']=='original'};new={x['model']:x for x in effects if x['execution']=='rerun'}
assert all(float(original[m][k])*float(new[m][k])>0 for m in original for k in ['airport_change','total_change'])
assert all(abs(float(original['olinear'][k])-float(new['olinear'][k]))<.0002 for k in ['airport_change','total_change'])
rows=[]
for line in (P/'tables/a_final_fit_replication.tex').read_text().splitlines():
 if line.startswith(('Linear &','DLinear &','OLinear &')):rows.append(line.split(' & '))
assert len(rows)==6
for row in rows:
 m={'Linear':'linear','DLinear':'dlinear','OLinear':'olinear'}[row[0]];execution='original' if row[1]=='Original' else 'rerun';field='original_base_wape' if execution=='original' else 'rerun_base_wape';br={x['level']:x for x in base if x['model']==m};e=next(x for x in effects if x['model']==m and x['execution']==execution)
 expected=[float(br[k][field]) for k in ['airport','europe']]+[float(e[k]) for k in ['airport_change','total_change','A']]
 for cell,v in zip(row[2:],expected):assert abs(float(re.search(r'[-+]?\d+\.\d+',cell).group())-v)<.0000005001
cal=list(csv.DictReader((D/'linear_previous_reconstruction_same48.csv').open()));assert abs(float(cal[0]['total_change'])-float(cal[1]['total_change']))<3e-8
alltext='\n'.join(p.read_text() for p in P.rglob('*.tex'));assert not re.search(r'\\citet|pooled WAPE|[Ss]ample total|Positive error changes indicate improvement|not a replacement experiment|not established',alltext)
bib=(P/'cas-refs.bib').read_text();missing=[]
for entry in re.split(r'(?m)^@',bib)[1:]:
 key=re.match(r'\w+\s*\{([^,]+)',entry)
 if key and not re.search(r'\byear\s*=',entry):missing.append(key.group(1))
assert not missing,missing
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
report=dict(status='passed',new_table_numeric_cells_checked=30,base_wape_max_difference_pp=max(abs(float(x['difference_pp'])) for x in base),olinear_hierarchy_max_difference_pp=max(abs(float(original['olinear'][k])-float(new['olinear'][k])) for k in ['airport_change','total_change']),all_three_refits_preserve_primary_change_directions=True,linear_fixed48_total_contrast_difference_pp=float(cal[1]['total_change'])-float(cal[0]['total_change']),missing_bibtex_year_fields=missing,table_source_files=[{'path':str(f.relative_to(R)),'sha256':sha(f)} for f in [D/'base_comparison.csv',D/'effect_comparison.csv']],new_training_performed=False,new_statistical_estimation_performed=False)
(O/'fact_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
