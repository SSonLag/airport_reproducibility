from pathlib import Path
import json,hashlib,csv,re
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2];O=Path(__file__).parent;D=O/'saved_checks';P=R/'docs/paper_ATM_eng'
# Exact pairing of original observations across all models.
reference=None;index=[]
for m in ['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer']:
 f=R/'outputs/prospective_atm_selected_12_combined/test'/m/'forecasts.npz'
 with np.load(f) as z:
  if reference is None:reference=(z['ids'].copy(),z['actual'].copy())
  else:assert np.array_equal(reference[0],z['ids']) and np.array_equal(reference[1],z['actual'])
 index.append(dict(model=m,kind='test_actual_base',path=str(f.relative_to(R))))
 cal=R/'outputs/prospective_atm_selected_12_combined/selection'/m/'selection.json';c=json.load(open(cal))['candidate_index'];index.append(dict(model=m,kind='calibration_forecasts',path=f'outputs/prospective_atm_selected_12_combined/base/{m}/candidate_{c}/calibration.npz'))
 for s in ['2_airport_europe','3_airport_state_europe','3_airport_region_europe','4_full']:
  folder=R/'outputs/atm_structure_events_selected_12_v2'/m/s
  for f in sorted(folder.glob('*')):
   if f.is_file():index.append(dict(model=m,kind='hierarchy_predictions_and_estimation',path=str(f.relative_to(R))))
for folder in ['outputs/atm_feedback2_random_5models_R30_20261111/random','outputs/atm_feedback2_random_remaining5_R30_20261112/random','outputs/atm_feedback2_random_sarima_R30_20261112/random','outputs/atm_feedback2_dense_20261111/sensitivity']:
 for f in sorted((R/folder).glob('*')):
  if f.is_file():index.append(dict(model='multiple',kind='random_or_sensitivity',path=str(f.relative_to(R))))
pd.DataFrame(index).to_csv(D/'reproduction_index.csv',index=False)
assert all((R/x['path']).exists() for x in index)
# Compare exact complete hierarchy error changes and report inferential stability.
b=pd.read_csv(D/'bootstrap_stability_signed.csv');a=pd.read_csv(D/'actual_metrics.csv');contrast=[]
for m,g in a.groupby('model',sort=False):
 x=g.set_index('structure');da=x.loc['4','airport_wape']-x.loc['2','airport_wape'];dt=x.loc['4','total_wape']-x.loc['2','total_wape'];aa=dt-da;assert abs(aa-(x.loc['2','C']-x.loc['4','C']))<1e-10
 bb=b[b.model==m];assert np.allclose(bb.A,aa,atol=1e-10)
 contrast.append(dict(model=m,airport_change=da,total_change=dt,A=aa,upper_negative_all_blocks_all_seeds=bool((bb.high<0).all())))
pd.DataFrame(contrast).to_csv(D/'claim_evidence.csv',index=False)
# Inventory input keys and internal formats for future CI reproduction.
keyrows=[]
for f in sorted((O/'rerun').glob('*/test_by_seed.npz')):
 with np.load(f) as z:keyrows.append(dict(path=str(f.relative_to(R)),keys={k:list(z[k].shape) for k in z.files}))
(D/'new_seed_bundle_inventory.json').write_text(json.dumps(keyrows,indent=2))
print('paired actuals/origins match all 11; reproduction index entries',len(index))
