"""Compare Europe and Airport hierarchy gains using saved, fixed forecasts only."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/prospective_atm_selected_12_combined'
SRC=ROOT/'outputs/atm_structure_events_selected_12_v2'
OUT=ROOT/'outputs/atm_level_gain_contrast_20261111'
MODELS=[('ets_ana_weekly','ETS'),('sarima_auto_weekly','SARIMA'),('ridge','Ridge'),('lasso','Lasso'),('xgboost','XGBoost'),('lstm','LSTM'),('linear','Linear'),('nlinear','NLinear'),('dlinear','DLinear'),('olinear','OLinear'),('timemixer','TimeMixer')]
BLOCKS=[4,8,13];REPS=4000;SEED=20261106

def main():
 OUT.mkdir(exist_ok=True);sources={};rows=[];summary=[];origin_rows=[]
 def tracked(path):
  sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest();return path
 with np.load(tracked(BASE/'hierarchy.npz')) as z: levels=z['levels'].astype(str)
 existing=list(csv.DictReader(tracked(SRC/'bootstrap_intervals.csv').open()))
 levelmetrics=list(csv.DictReader(tracked(SRC/'level_metrics.csv').open()))
 for model,name in MODELS:
  with np.load(tracked(BASE/'test'/model/'forecasts.npz')) as z:y=np.array(z['actual'],dtype=np.float64);ids=z['ids'].copy()
  assert y.shape==(166,28,103) and np.isfinite(y).all() and np.min(y)>=0
  errors={}
  for structure in ['2_airport_europe','4_full']:
   with np.load(tracked(SRC/model/structure/'forecasts.npz')) as z:
    assert np.array_equal(ids,z['ids']);ix=z['node_indices'];pred=np.array(z['MinT-S'],dtype=np.float64)
   assert pred.shape==y[:,:,ix].shape
   for level in ['airport','europe']:
    local=np.flatnonzero(levels[ix]==level);a=y[:,:,ix[local]];p=pred[:,:,local]
    assert len(local)==(71 if level=='airport' else 1)
    errors[(structure,level)]=np.abs(a-p).sum(axis=(1,2))
    denom=np.abs(a).sum(axis=(1,2))
    if level=='airport':dena=denom
    else:dene=denom
    point=100*np.abs(a-p).sum()/denom.sum()
    old=[r for r in levelmetrics if r['model']==model and r['structure']==structure and r['method']=='MinT-S' and r['level']==level and r['lead']=='all'];assert len(old)==1
    assert abs(point-float(old[0]['wape_pct']))<1e-8
   assert np.array_equal(dena,dene),'Denominators must match at every origin'
  gain={l:errors[('2_airport_europe',l)]-errors[('4_full',l)] for l in ['airport','europe']}
  contrast=gain['europe']-gain['airport'];den=dena;n=len(den)
  points={l:float(100*gain[l].sum()/den.sum()) for l in gain};pointa=points['europe']-points['airport']
  assert abs(pointa-100*contrast.sum()/den.sum())<1e-12
  for j in range(n):origin_rows.append(dict(model=model,origin_id=int(ids[j]),denominator=float(den[j]),airport_error_gain=float(gain['airport'][j]),europe_error_gain=float(gain['europe'][j])))
  for block in BLOCKS:
   rng=np.random.default_rng(SEED);starts=rng.integers(n,size=(REPS,int(np.ceil(n/block))))
   ix=((starts[:,:,None]+np.arange(block))%n).reshape(REPS,-1)[:,:n]
   draws={l:100*gain[l][ix].sum(axis=1)/den[ix].sum(axis=1) for l in gain}
   a_draw=draws['europe']-draws['airport']
   assert np.allclose(a_draw,100*contrast[ix].sum(axis=1)/den[ix].sum(axis=1),atol=1e-12,rtol=1e-12)
   for l in gain:
    old=[r for r in existing if r['model']==model and r['level']==l and r['contrast']=='MinT-S_4_minus_2' and int(r['block_origins'])==block];assert len(old)==1;old=old[0]
    assert abs(points[l]+float(old['delta_wape_pp']))<1e-8
    lo,hi=np.quantile(draws[l],[.025,.975]);assert abs(lo+float(old['ci_high_pp']))<1e-8 and abs(hi+float(old['ci_low_pp']))<1e-8
   lo,hi=map(float,np.quantile(a_draw,[.025,.975]))
   rows.append(dict(model=model,name=name,airport_gain_pp=points['airport'],europe_gain_pp=points['europe'],europe_minus_airport_gain_pp=pointa,ci_low_pp=lo,ci_high_pp=hi,block_origins=block,replicates=REPS,seed=SEED))
  flags={l:all(-float(r['ci_high_pp'])>0 for r in existing if r['model']==model and r['level']==l and r['contrast']=='MinT-S_4_minus_2') for l in gain}
  summary.append(dict(model=model,name=name,**points,contrast=pointa,positive_interval_all_blocks=flags,contrast_positive_all_blocks=all(r['ci_low_pp']>0 for r in rows if r['model']==model)))
 for filename,records in [('level_gain_contrast.csv',rows),('origin_error_gains.csv',origin_rows)]:
  with (OUT/filename).open('w') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 report=dict(status='passed',replicates=REPS,blocks=BLOCKS,seed=SEED,existing_level_intervals_reproduced=True,denominators_equal_at_every_origin=True,training_performed=False,projections_reestimated=False,summary=summary,source_sha256=sources)
 (OUT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
