from pathlib import Path
import numpy as np,json,csv
R=Path(__file__).resolve().parents[1]/'project';S=R/'outputs/atm_full_period_all11_2026Sep_v1';O=R.parent/'work/followup_11_models';O.mkdir(parents=True,exist_ok=True)
with np.load(S/'actuals.npz',allow_pickle=True) as a: ids=a['ids'];actual=a['actual'];levels=a['levels']
with np.load(S/'hierarchy.npz',allow_pickle=True) as h:dates=h['dates'];sfull=h['summing_matrix']
mask=(dates[ids]>=np.datetime64('2026-04-01'))&(dates[ids+27]<=np.datetime64('2026-09-30'));assert mask.sum()==22
assert str(dates[ids[mask][0]])[:10]=='2026-04-06' and str(dates[ids[mask][-1]+27])[:10]=='2026-09-27'
parent=json.loads((R/'outputs/prospective_atm_selected_12_combined/protocol.json').read_text());metrics=list(csv.DictReader((S/'level_metrics.csv').open()));checks=[]
models=[p.name for p in (S/'base').iterdir() if p.is_dir()];assert len(models)==11
folders={'2':'2_airport_europe','3-state':'3_airport_state_europe','3-region':'3_airport_region_europe','4':'4_full'}
for m in models:
 with np.load(S/'base'/m/'forecasts.npz',allow_pickle=True) as z:b=z['prediction'];assert np.array_equal(ids,z['ids'])
 orig=R/Path(parent['model_sources'][m]).relative_to('/home/stevenpark00/research/airport')/'test'/m/'forecasts.npz'
 with np.load(orig,allow_pickle=True) as z:
  positions=np.searchsorted(ids,z['ids']);assert len(positions)==166;assert np.array_equal(b[positions],z['base__Unreconciled'])
 for structure,folder in folders.items():
  with np.load(S/m/'weekly'/structure/'projection.npz') as z:P=z['P'];ix=z['node_indices']
  with np.load(R/'outputs/atm_structure_events_selected_12_v2'/m/folder/'projections.npz',allow_pickle=True) as z:assert np.array_equal(P,z['MinT-S'])
  with np.load(S/m/'weekly'/structure/'forecasts.npz') as z:q=z['MinT-S'][mask];assert np.array_equal(z['ids'],ids)
  replay=b[mask][:,:,ix]@P.T;assert np.allclose(q,replay,atol=1e-9,rtol=0)
  bottom=np.flatnonzero(levels[ix]=='airport');coherent=q[:,:,bottom]@sfull[ix].T;assert np.allclose(q,coherent,atol=1e-6,rtol=0)
  for level in ['airport','europe']:
   local=np.flatnonzero(levels[ix]==level);y=actual[mask][:,:,ix][:,:,local]
   for method,pred in [('MinT-S',q),('Unreconciled',b[mask][:,:,ix])]:
    wape=100*np.abs(pred[:,:,local]-y).sum()/np.abs(y).sum()
    row=[x for x in metrics if x['model']==m and x['calibration']=='weekly' and x['period']=='subsequent' and x['structure']==structure and x['level']==level and x['method']==method];assert len(row)==1
    assert abs(wape-float(row[0]['wape_pct']))<1e-10
    checks.append(dict(model=m,structure=structure,method=method,level=level,wape_pct=float(wape)))
with (O/'followup_metrics_recomputed.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
(O/'followup_saved_prediction_verification.json').write_text(json.dumps(dict(status='passed',models=len(models),origins=22,metric_checks=len(checks),original_166_base_preserved=True,frozen_primary_projections_match=True,projection_replay_and_coherence_passed=True,actuals_source='saved extended actuals panel; raw CSV not independently re-audited in this step',training=False,new_prediction_generation=False,new_bootstrap=False),indent=2))
print('11-model saved-prediction audit passed:',len(checks),'metrics; original Base and frozen matrices retained.')
