from pathlib import Path
from types import SimpleNamespace
import sys,json,csv,hashlib
sys.path.insert(0,'/home/stevenpark00/research/airport')
import numpy as np,pandas as pd
from src.prospective_experiment import Experiment
root=Path('/home/stevenpark00/research/airport');source=root/'outputs/prospective_2026-11-04';dest=root/'outputs/seed_metric_recovery_20261110';dest.mkdir(exist_ok=True)
protocol=json.loads((source/'protocol.json').read_text());settings=protocol['settings'].copy()
for k in ['legacy_root','economic_dir']:settings[k]=Path(settings[k])
settings.update(output_dir=source,candidate_grid=None,device='cpu',models=['dlinear','olinear'])
exp=Experiment(SimpleNamespace(**settings));seeds=list(settings['seeds']);rows=[];checks=[]
for name in ['dlinear','olinear']:
 selection=json.loads((source/'selection'/name/'selection.json').read_text());c=selection['candidate_index'];candidate=protocol['grid'][name][c]
 with np.load(source/'base'/name/f'candidate_{c}/test.npz') as z:ids=z['ids'];reference=z['prediction']
 y=np.stack([exp.values[i:i+28] for i in ids]);predictions=[]
 for seed in seeds:
  exp.a.seeds=[seed];pred=np.empty_like(reference)
  for level in ['europe','region','state','airport']:
   ni=np.flatnonzero(exp.levels==level);folder=source/'models'/name/f'candidate_{c}/2021-12-31'/level;fit=json.loads((folder/'fit.json').read_text())
   pred[:,:,ni]=exp.predict_level(name,candidate,exp.values[:,ni],ids,folder,fit)
  predictions.append(pred)
  for level in ['airport','state','region','europe']:
   ni=np.flatnonzero(exp.levels==level);actual=y[:,:,ni];error=pred[:,:,ni]-actual
   rows.append(dict(model=name,seed=seed,level=level,WAPE=100*np.abs(error).sum()/np.abs(actual).sum(),MAE=np.abs(error).mean(),RMSE=np.sqrt(np.square(error).mean()),MAPE=100*np.mean(np.abs(error)/np.abs(actual)) if np.all(actual!=0) else None))
  print('Recovered',name,seed,flush=True)
 ps=np.stack(predictions);diff=float(np.max(np.abs(ps.mean(0)-reference)));checks.append(dict(model=name,max_seed_mean_prediction_difference=diff,matched_saved_ensemble=bool(np.allclose(ps.mean(0),reference,rtol=1e-6,atol=1e-5))))

 for level in ['airport','europe']:
  ni=np.flatnonzero(exp.levels==level);den=np.abs(y[:,:,ni]).sum();a=100*np.abs(ps.mean(0)[:,:,ni]-y[:,:,ni]).sum()/den;b=100*np.abs(reference[:,:,ni]-y[:,:,ni]).sum()/den
  checks[-1][level+'_replay_wape']=float(a);checks[-1][level+'_saved_wape']=float(b);checks[-1][level+'_wape_difference_pp']=float(a-b)
 np.savez_compressed(dest/f'{name}_test_by_seed.npz',seeds=seeds,ids=ids,actual=y,predictions=ps)
with (dest/'seed_metrics.csv').open('w') as stream:
 w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[]
for name in ['dlinear','olinear']:
 for level in ['airport','state','region','europe']:
  rs=[r for r in rows if r['model']==name and r['level']==level];r=dict(model=name,level=level,seeds=len(rs))
  for metric in ['WAPE','MAE','RMSE','MAPE']:
   vs=[x[metric] for x in rs];r[metric+'_mean']=float(np.mean(vs)) if all(x is not None for x in vs) else None;r[metric+'_sd']=float(np.std(vs,ddof=1)) if all(x is not None for x in vs) else None
  summary.append(r)
with (dest/'seed_metric_summary.csv').open('w') as stream:
 w=csv.DictWriter(stream,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
(dest/'verification.json').write_text(json.dumps(dict(status='recovered_with_replay_diagnostics',training_performed=False,source_modified=False,seeds=seeds,checks=checks),indent=2)+'\n')
print(json.dumps(checks),flush=True)
print('FINISHED',dest,flush=True)
