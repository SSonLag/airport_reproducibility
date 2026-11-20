#!/usr/bin/env python3
"""Require complete economic-head/reconciliation coverage and preserved base forecasts."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.module import MODELS
from src.module.common import write_json
P=ROOT/'outputs/all_model_economics_2026-11-02';B=ROOT/'outputs/resnet_extension_cuda_2026-11-02'
completion=json.loads((P/'completion.json').read_text());assert completion['status']=='complete' and completion['daily_models']==18
maximum_raw_base_gap=0.0
infos=['base','bias','history','timing_only','gdp','gdp_esi','gdp_esi_30d'];count=0;headcount=0
for freq,model in [('daily',m) for m in MODELS]+[('monthly','seasonal_naive_12')]:
 root=P/'forecasts'/freq/model
 with np.load(root/'base/test.npz') as z:y=z['actual'];base=z['prediction'];dates=z['target_dates']
 if freq=='daily':
  for split in ['validation','test']:
   with np.load(root/'base'/f'{split}.npz') as z:
    for level,sl in [('europe',slice(0,1)),('region',slice(1,5)),('state',slice(5,32)),('airport',slice(32,103))]:
     with np.load(B/'forecasts'/model/f'{level}_{split}.npz') as ref:
      assert np.array_equal(ref['target_dates'],z['target_dates']) and np.array_equal(ref['actual'],z['actual'][:,:,sl])
      gap=float(np.max(np.abs(ref['prediction']-z['prediction'][:,:,sl])));maximum_raw_base_gap=max(maximum_raw_base_gap,gap)
      # The preserved seasonal overlay reconstructs history from Train-standardized values.
      # Its maximum 1.82e-12 round-trip difference predates this experiment.
      assert gap<1e-10 if model=='seasonal_naive_7' else gap==0
 for info in infos:
  with np.load(root/info/'test.npz') as z:assert np.array_equal(y,z['actual']) and np.array_equal(dates,z['target_dates']) and np.isfinite(z['prediction']).all()
  if info!='base':
   cfg=json.loads((root/info/'complete.json').read_text());assert cfg['selected_strength'] in [0,.25,.5,1] and np.isfinite(cfg['validation_wape_pct']);headcount+=1
  with np.load(P/'reconciliation'/freq/model/info/'forecasts.npz') as z:
   assert np.array_equal(y.reshape(-1,103),z['actual']) and len(z.files)==15
   for method in z.files:
    assert np.isfinite(z[method]).all()
  count+=1
for model in ['arima','sarima_auto_weekly']:
 files=list((P/'statistical_train_cache'/model).glob('*/*.json'));assert len(files)==103
 for f in files:
  cfg=json.loads(f.read_text());assert cfg.get('converged') or cfg.get('constant')
g=pd.read_csv(P/'economic_gains.csv');assert g.holm_p_daily_36.notna().sum()==36
rec=pd.read_csv(P/'reconciliation_accuracy.csv');assert len(rec)==133*14
old=pd.read_csv(B/'overall_metrics.csv');new=rec[(rec.frequency=='daily')&(rec.information=='base')]
for row in old[old.method.isin(['Base','MinT-S'])].itertuples():
 value=new[(new.family==row.model)&(new.method==row.method)].iloc[0].wape_pct;assert np.isclose(value,row.test_wape_pct,rtol=1e-10,atol=1e-10)
report={'status':'passed','daily_models':18,'monthly_references':1,'conditions':count,'economic_head_conditions':headcount,'reconciliation_rows':len(rec),'daily_holm_comparisons':36,'statistical_train_fits':206,'preserved_daily_base_predictions':True,'maximum_gap_vs_original_raw_forecasts':maximum_raw_base_gap,'frozen_training_period':'2016-2021'}
write_json(P/'verification.json',report);print(json.dumps(report,indent=2))
