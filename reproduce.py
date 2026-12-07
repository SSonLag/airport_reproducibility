#!/usr/bin/env python3
"""Portable local verification and reproduction entry point. No network calls."""
from pathlib import Path
import argparse,hashlib,json,sys,subprocess,csv
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT/'project'
p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['verify','metrics','statistics','refit','smoke','metrics-legacy']);a=p.parse_args()
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(65536),b''):h.update(b)
 return h.hexdigest()
if a.command=='verify':
 manifest=json.loads((ROOT/'MANIFEST.json').read_text());bad=[]
 for r in manifest['files']:
  f=ROOT/r['path']
  if not f.is_file() or f.is_symlink() or sha(f)!=r['sha256']:bad.append(r['path'])
 print(json.dumps({'status':'passed' if not bad else 'failed','files_checked':len(manifest['files']),'mismatches':bad},indent=2));sys.exit(bool(bad))
if a.command == 'metrics':
 sys.exit(subprocess.run([sys.executable,str(ROOT/'tools/current_metrics.py')],cwd=ROOT).returncode)
if a.command in ['refit','statistics']:
 subprocess.run([sys.executable,str(ROOT/'tools'/('refit_portable.py' if a.command=='refit' else 'statistics_portable.py'))],cwd=ROOT,check=True);sys.exit(0)
sys.path.insert(0,str(PROJECT))
import numpy as np,pandas as pd
if a.command=='smoke':
 from types import SimpleNamespace
 from src.prospective_experiment import Experiment
 protocol=json.loads((PROJECT/'outputs/prospective_2026-11-04/protocol.json').read_text());settings=protocol['settings'].copy()
 settings.update(output_dir=ROOT/'work/smoke',data_panel=PROJECT/'data/raw_panel_used.npz',legacy_root=PROJECT/'vendor/legacy',economic_dir=PROJECT/'dataset/economic_2026-11-02',models=['linear'],device='cpu',workers=2,candidate_grid=None)
 ex=Experiment(SimpleNamespace(**settings));model=ex.builder('linear',1,2021,{})
 print(json.dumps({'status':'passed','raw_panel_shape':list(ex.values.shape),'nodes':len(ex.nodes),'model_loaded':type(model).__name__,'training_performed':False,'original_machine_paths_required':False},indent=2));sys.exit(0)
# Recompute actual hierarchy points and random-distribution counts from packaged inputs.
with np.load(PROJECT/'outputs/prospective_atm_selected_12_combined/hierarchy.npz') as z:levels=z['levels'];bottom=z['bottom_indices'];total=np.flatnonzero(levels=='europe')
models=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer'];structures={'2':'2_airport_europe','3-state':'3_airport_state_europe','3-region':'3_airport_region_europe','4':'4_full'};rows=[]
for m in models:
 with np.load(PROJECT/'outputs/prospective_atm_selected_12_combined/test'/m/'forecasts.npz') as z:y=z['actual'];ids=z['ids']
 vals={}
 for k,folder in structures.items():
  with np.load(PROJECT/'outputs/atm_structure_events_selected_12_v2'/m/folder/'forecasts.npz') as z:
   assert np.array_equal(ids,z['ids']);ix=z['node_indices'];pred=z['MinT-S'];lab=levels[ix];v={}
   for level in ['airport','europe']:
    use=lab==level;v[level]=float(100*abs(pred[:,:,use]-y[:,:,ix][:,:,use]).sum()/y[:,:,ix][:,:,use].sum())
   vals[k]=v;rows.append(dict(model=m,structure=k,airport_wape=v['airport'],total_wape=v['europe']))
 f=vals['4'];b=vals['2'];da=f['airport']-b['airport'];dt=f['europe']-b['europe']
 for r in rows[-4:]:r.update(airport_change_4_minus_2=da,total_change_4_minus_2=dt,A=dt-da)
reference=pd.read_csv(PROJECT/'outputs/atm_feedback3_accuracy_review_20261116/saved_checks/actual_metrics.csv')
for r in rows:
 x=reference[(reference.model==r['model'])&(reference.structure==r['structure'])].iloc[0]
 assert abs(r['airport_wape']-x.airport_wape)<1e-10 and abs(r['total_wape']-x.total_wape)<1e-10
rand=pd.read_csv(PROJECT/'outputs/atm_pipeline_handoff/random_metrics_11models.csv');ref=pd.read_csv(PROJECT/'outputs/atm_pipeline_handoff/actual_vs_random_11models.csv')
for _,r in ref.iterrows():
 x=rand[(rand.model==r.model)&(rand.structure==r.structure)&(rand.level==r.level)].wape_pct.to_numpy();assert len(x)==30;assert abs(x.mean()-r.random_mean_wape_pct)<1e-10;assert int((x<r.actual_wape_pct-1e-8).sum())==r.random_better_count
# Recompute the subsequent-period points without refitting or generating figures.
subsequent_points=0
newroot=PROJECT/'outputs/atm_additional_period_2026AprSep_DO_v1'
if newroot.exists():
 refnew=pd.read_csv(PROJECT/'outputs/atm_additional_period_analysis_20261116/independent_metrics.csv')
 for m in ['dlinear','olinear']:
  for k in ['2','3-state','3-region','4']:
   with np.load(newroot/m/k/'forecasts.npz') as z:
    actual=z['actual'];pred=z['MinT-S'];ix=z['node_indices']
    assert actual.shape[:2]==(22,28)
    for level in ['airport','europe']:
     mask=levels[ix]==level;value=100*abs(pred[:,:,mask]-actual[:,:,mask]).sum()/actual[:,:,mask].sum()
     refvalue=refnew[(refnew.model==m)&(refnew.structure==k)&(refnew.method=='MinT-S')&(refnew.level==level)&(refnew.lead=='all')].wape_pct.iloc[0]
     assert abs(value-refvalue)<1e-10;subsequent_points+=1

work=ROOT/'work';work.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(work/'recomputed_metrics.csv',index=False)
print(json.dumps({'status':'passed','hierarchy_points_checked':len(rows)*2,'random_summaries_checked':len(ref),'subsequent_period_points_checked':subsequent_points,'output':'work/recomputed_metrics.csv','model_fitting':False,'figure_generation':False},indent=2))
