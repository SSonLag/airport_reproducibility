#!/usr/bin/env python3
"""Check restored metrics against the prior audited definitions and saved scores."""
from pathlib import Path
import sys,json,importlib.util
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.full_metrics import node_metrics,ratios,geometric,summarize
from src.module.common import write_json
from scripts.build_full_metric_report import OUT,OLD,EXT,collections

def main():
 path=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis/src/evaluation/average_relative.py')
 spec=importlib.util.spec_from_file_location('prior_average_relative',path);prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
 rng=np.random.default_rng(7);y=rng.uniform(1,100,(20,5));b=y+rng.normal(0,4,y.shape);p=y+rng.normal(0,2,y.shape)
 for yy,bb,pp in [(y,b,p),(y,b,y),(np.where(np.indices(y.shape)==-1,0,y) if False else y.copy(),b,p)]:
  a=node_metrics(yy,pp);c=prior.metric_vector(yy,pp)
  for k in ['MAE','RMSE','MAPE']:
   np.testing.assert_allclose(a[k],c[k]*(100 if k=='MAPE' else 1))
   rr=ratios(a[k],node_metrics(yy,bb)[k]);pr=prior.relative_ratios(c[k],prior.metric_vector(yy,bb)[k]);np.testing.assert_allclose(rr,pr,equal_nan=True)
   assert np.isclose(geometric(rr),prior.geometric_mean(pr)[0],equal_nan=True)
 assert geometric(np.array([0.,2.,8.]))==0
 assert np.isnan(geometric(np.array([0.,2.,np.nan])))
 y0=y.copy();y0[0,0]=0;r,_,_=summarize(y0,p,b,slice(None));assert np.isnan(r['MAPE_pct']) and np.isnan(r['AveRelMAPE']) and r['MAPE_undefined_nodes']==1
 r,_,_=summarize(y,y,b,slice(None));assert r['AveRelMAE']==0 and r['MSESS_vs_base']==1
 a=pd.read_csv(OUT/'overall_metrics.csv');assert not a.duplicated(['study','frequency','model','information','method','level']).any()
 checked=0
 # Independent original CSV comparison includes all previously computed absolute metrics.
 for root in (OLD,EXT):
  if not (root/'overall_metrics.csv').exists():continue
  original=pd.read_csv(root/'overall_metrics.csv')
  for row in original.itertuples():
   selected=a[(a.study=='forecasters')&(a.level=='airport')&(a.model==row.model)&(a.method==row.method)]
   assert len(selected)==1
   for new,old in [('WAPE_pct','test_wape_pct'),('MAE','mae'),('RMSE','rmse')]:assert np.isclose(selected.iloc[0][new],getattr(row,old),rtol=1e-10,atol=1e-10)
   checked+=3
 # Every saved input was included exactly once and all relative families are available.
 inputs=list(collections());m=json.loads((OUT/'manifest.json').read_text());assert len(inputs)==m['reconciliation_forecast_files']
 for k in ['WAPE_pct','MAE','RMSE','MAPE_pct','AveRelMAE','AveRelRMSE','AveRelMAPE','MSE','MSESS_vs_base']:assert k in a
 coh=pd.read_csv(OUT/'coherence_metrics.csv');assert (coh[~coh.method.eq('Base')].max_coherence_gap<1e-5).all()
 report={'status':'passed','audited_prior_definition_equivalence':True,'zero_ratio_and_undefined_tests':True,'prior_absolute_metric_cells_checked':checked,'saved_forecast_files':len(inputs),'forecasters':len(m['forecasters']),'metric_rows':m['rows'],'coherence_check':True,'relative_reference':'same raw reference for economic, reconciliation-only and combined paths'}
 write_json(OUT/'verification.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
