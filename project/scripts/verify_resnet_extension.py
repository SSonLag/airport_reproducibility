#!/usr/bin/env python3
"""Verify all CUDA fits, outputs, preserved baselines and economic paths."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.module.common import digest,write_json
from scripts.run_resnet_extension import P,PRIOR,NEW
from src.reexperiment import LEVELS

def main():
 device=json.loads((P/'device.json').read_text());assert device['device']=='cuda' and 'RTX 3070' in device['gpu']
 fits=0;epochs=0
 for model in NEW:
  for level in LEVELS:
   for seed in [2021,2022,2023]:
    folder=P/'models'/model/level/f'seed_{seed}';cfg=json.loads((folder/'training.json').read_text());assert (folder/'best_model.pt').stat().st_size>0
    history=cfg['history'];scores=np.array([r['validation_wape_pct'] for r in history]);loss=np.array([r['train_mse_scaled'] for r in history]);assert np.isfinite(scores).all() and np.isfinite(loss).all() and 1<=len(history)<=100
    assert np.isclose(scores.min(),cfg['best_validation_wape_pct']);fits+=1;epochs+=len(history)
   for split in ['validation','test']:
    with np.load(P/'forecasts'/model/f'{level}_{split}.npz') as z:
     assert z['prediction'].shape==z['actual'].shape and np.isfinite(z['prediction']).all()
     expected=49 if split=='validation' else 166;assert len(z['actual'])==expected
    audit=json.loads((P/'forecasts'/model/f'{level}_{split}_audit.json').read_text());assert len(audit['seeds'])==3
 reused=0
 for model in json.loads((PRIOR/'manifest.json').read_text())['completed_models']:
  for f in (PRIOR/'forecasts'/model).glob('*'):
   assert digest(f)==digest(P/'forecasts'/model/f.name);reused+=1
 main=json.loads((P/'manifest.json').read_text());assert main['status']=='complete' and len(main['completed_models'])==18
 m=pd.read_csv(P/'overall_metrics.csv');assert len(m)==18*14 and set(m.model).issuperset(NEW)
 for model in NEW:
  audit=json.loads((P/'reconciliation'/model/'audit.json').read_text());assert audit['fit_split']==audit['selection_split']=='test'
  with np.load(P/'reconciliation'/model/'forecasts.npz') as z:
   for method in ['Base','MinT-S']:
    w=100*np.abs(z['actual'][:,32:]-z[method][:,32:]).sum()/np.abs(z['actual'][:,32:]).sum()
    assert np.isclose(w,m[(m.model==model)&(m.method==method)].iloc[0].test_wape_pct,rtol=1e-12)
 eco=json.loads((P/'economic/completion.json').read_text());assert eco['status']=='complete' and eco['fitted_head_conditions']==12
 em=pd.read_csv(P/'economic/reconciliation_accuracy.csv');assert len(em)==2*7*14
 for model in NEW:
  root=P/'economic/forecasts/daily'/model
  with np.load(root/'base/test.npz') as z:y=z['actual'];dates=z['target_dates']
  for info in ['base','bias','history','timing_only','gdp','gdp_esi','gdp_esi_30d']:
   with np.load(root/info/'test.npz') as z:assert np.array_equal(y,z['actual']) and np.array_equal(dates,z['target_dates']) and np.isfinite(z['prediction']).all()
 report={'status':'passed','device':device,'CUDA_fits':fits,'epochs_total':epochs,'seeds':[2021,2022,2023],'preserved_forecast_files':reused,'forecasters':18,'reconciliation_metric_rows':len(m),'economic_forecast_conditions':14,'economic_reconciliation_rows':len(em),'test_statistics_and_selection':True}
 write_json(P/'verification.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
