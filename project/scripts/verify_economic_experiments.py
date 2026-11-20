#!/usr/bin/env python3
"""Independently recompute saved metrics and audit all economic experiment artifacts."""
import os
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from src.module.common import wape,write_json
P=ROOT/'outputs/economic_information_2026-11-02'

def main():
 count=0;normal=[];refs={};checked_metrics=0;rec_rows=0;max_gap=0.;audits=0;carry={}
 for root in (P,P/'seasonal_residual'):
  for folder in sorted((root/'forecasts').glob('*/*/*')):
   frequency,family,information=folder.parts[-3:];meta=json.loads((folder/'complete.json').read_text());count+=1
   assert meta['validation_wape_pct']==min(x['validation_wape_pct'] for x in meta['grid'])
   assert meta['selected_parameters'] in [x['parameters'] for x in meta['grid'] if x['validation_wape_pct']==meta['validation_wape_pct']]
   if meta['normal_equation_score'] is not None:
    normal.append(meta['normal_equation_score']);assert normal[-1]<1e-8
   for split in ('validation','test'):
    with np.load(folder/f'{split}.npz') as z:
     y,p,d=z['actual'],z['prediction'],z['target_dates'];assert y.shape==p.shape;assert np.isfinite(p).all();assert p.min()>=0
     key=(frequency,split)
     if key not in refs:refs[key]=(y.copy(),d.copy())
     else:assert np.array_equal(y,refs[key][0]) and np.array_equal(d,refs[key][1])
     if split=='validation':assert abs(wape(y[:,:,32:],p[:,:,32:])-meta['validation_wape_pct'])<1e-8
   # 103 nodes = 1 Europe + 4 regions + 27 countries + 71 airports.
  d=pd.read_csv(root/'accuracy.csv',dtype={'horizon':str})
  for r in d.itertuples():
   with np.load(root/'forecasts'/r.frequency/r.family/r.information/'test.npz') as z:
    sl=slice(None) if r.horizon=='pooled' else slice(int(r.horizon)-1,int(r.horizon))
    y,p=z['actual'][:,sl,32:],z['prediction'][:,sl,32:]
    assert abs(wape(y,p)-r.wape_pct)<1e-8
    assert abs(np.abs(y-p).mean()-r.mae)<1e-8
    assert abs(np.sqrt(np.mean((y-p)**2))-r.rmse)<1e-8
    checked_metrics+=1
  gains=pd.read_csv(root/'economic_gains.csv',dtype={'horizon':str})
  m=gains.information.eq('gdp_esi')&gains.horizon.eq('pooled')
  assert np.allclose(gains.loc[m,'holm_p_primary_family'],multipletests(gains.loc[m,'bootstrap_p_two_sided'],method='holm')[1])
  for r in gains.itertuples():
   b=d[(d.frequency==r.frequency)&(d.family==r.family)&(d.information=='history')&(d.horizon==r.horizon)].iloc[0]
   a=d[(d.frequency==r.frequency)&(d.family==r.family)&(d.information==r.information)&(d.horizon==r.horizon)].iloc[0]
   assert abs(b.wape_pct-a.wape_pct-r.improvement_pp)<1e-8
   assert r.ci95_low<=r.ci95_high and 0<=r.bootstrap_p_two_sided<=1
  rec=pd.read_csv(root/'reconciliation_accuracy.csv')
  for folder in sorted((root/'reconciliation').glob('*/*/*')):
   frequency,family,information=folder.parts[-3:]
   with np.load(folder/'forecasts.npz') as z:
    for r in rec[(rec.frequency==frequency)&(rec.family==family)&(rec.information==information)].itertuples():
     assert abs(wape(z['actual'][:,32:],z[r.method][:,32:])-r.wape_pct)<1e-8
     assert np.isfinite(z[r.method]).all();assert r.fit_split=='test' and r.selection_split=='test'
     if r.method!='Base':assert r.max_coherence_gap<1e-5;max_gap=max(max_gap,r.max_coherence_gap)
     rec_rows+=1
  for f in (root/'information_audit').glob('*.json'):
   data=json.loads(f.read_text())
   for trace in data.get('traces',[]):
    for name,a in trace.items():
     if not isinstance(a,dict) or 'cutoff' not in a:continue
     assert pd.Timestamp(a['latest_used_event'])<=pd.Timestamp(a['cutoff'])
     freq='Q' if name=='gdp' else 'M'
     assert pd.Period(a['latest_period'],freq=freq).end_time.tz_localize('UTC')<=pd.Timestamp(a['cutoff'])
     audits+=1
   if f.name in ('daily_gdp_esi_test.json','monthly_gdp_esi_test.json'):
    carry[str(root.relative_to(P))+'/'+f.name]=sum(t['esi']['prior_snapshot_after_withdrawal'] for t in data['traces'])
 for split in ('validation','test'):
  with np.load(ROOT/f'outputs/reexperiment_2026-11-01_converged/forecasts/seasonal_naive_7/airport_{split}.npz') as z:
   assert np.array_equal(z['actual'],refs['daily',split][0][:,:,32:])
   assert np.array_equal(z['target_dates'].astype('datetime64[ns]'),refs['daily',split][1].astype('datetime64[ns]'))
 assert count==40 and checked_metrics==162 and rec_rows==560
 assert refs['daily','test'][0].shape==(166,28,103)
 assert refs['monthly','test'][0].shape==(34,6,103)
 seasonal=pd.read_csv(P/'seasonal_residual/seasonal_reference.csv')
 assert abs(seasonal.iloc[0].wape_pct-6.726723)<1e-6
 write_json(P/'verification.json',dict(status='passed',conditions=count,validation_and_test_forecast_files=count*2,
   independently_recomputed_accuracy_rows=checked_metrics,independently_recomputed_reconciliation_rows=rec_rows,
   selected_ridge_max_normal_equation_score=max(normal),reconciled_max_gap=max_gap,vintage_trace_checks=audits,
   esi_withdrawal_carry_origins=carry,shared_actuals_and_dates=True,original_daily_actuals_and_dates_unchanged=True,holm_recomputed=True,
   reconciliation_interpretation='Test-fitted and Test-selected descriptive only',
   exploratory_role='Seasonal residual runs added after inspecting initial Test results'))
 print((P/'verification.json').read_text())
if __name__=='__main__':main()
