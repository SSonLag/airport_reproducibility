#!/usr/bin/env python3
"""Independent table/plot-data cross-checks. Read-only for sources, writes own audit."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];O=ROOT/'outputs/atm_pipeline_artifacts';H=ROOT/'outputs/atm_pipeline_handoff'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(name):return pd.read_csv(O/'data'/f'{name}.csv')
def verify():
 checks={};inputs={}
 def source(p):inputs[str(p)]=sha(p);return pd.read_csv(p)
 t3=read('T03_expansion');metrics=source(ROOT/'outputs/atm_structure_events_selected_12_v2/level_metrics.csv')
 sn={'2':'2_airport_europe','3-state':'3_airport_state_europe','3-region':'3_airport_region_europe','4':'4_full'}
 for _,x in t3.iterrows():
  k=str(x.structure);r=metrics[(metrics.model==x.model)&(metrics.structure==sn[k])&(metrics.method=='MinT-S')&(metrics.level==x.level)&(metrics.lead=='all')];assert len(r)==1
  assert abs(float(r.wape_pct.iloc[0])-x.wape_pct)<1e-10
  base=t3[(t3.model==x.model)&(t3.level==x.level)&(t3.structure.astype(str)=='2')].wape_pct.iloc[0]
  assert abs((base-x.wape_pct)-x.gain_2_minus_k_pp)<1e-10
 checks['expansion_rows']=len(t3)
 paired=read('airport_paired_gains');stats=read('T04_heterogeneity');plot=read('F04_airport_distribution')
 for _,x in stats.iterrows():
  g=paired[(paired.model==x.model)&(paired.structure==x.structure)].gain_pp;assert len(g)==71
  assert (g>1e-8).sum()==x.improved
  assert np.allclose(g.quantile([.25,.5,.75]),[x.q1_pp,x.median_pp,x.q3_pp],atol=1e-10)
  assert abs(x.q3_pp-x.q1_pp-x.iqr_pp)<1e-10
 for _,x in paired.iterrows():
  z=plot[(plot.model==x.model)&(plot.structure==x.structure)&(plot.airport==x.airport)]
  assert len(z)==1 and abs(z.gain_pp.iloc[0]-x.gain_pp)<1e-10
 checks['airport_plot_pairs']=len(paired)
 random=source(H/'random_metrics_11models.csv');actual=source(H/'actual_vs_random_11models.csv');heat=read('F03_geographic_advantage')
 assert len(heat)==66 and set(heat.structure.astype(str))=={'3-state','3-region','4'}
 for _,x in heat.iterrows():
  v=random[(random.model==x.model)&(random.structure==x.structure)&(random.level==x.level)].wape_pct
  assert len(v)==30
  assert abs(v.mean()-x.actual_wape_pct-x.actual_advantage_vs_random_mean_pp)<1e-10
  assert (v<x.actual_wape_pct-1e-8).sum()==x.random_better_count
 for i in [1,2,3]:
  z=read(f'F02_random_distributions_{i}');m=z.model.unique();ref=random[random.model.isin(m)].sort_values(['model','condition','structure','level'])
  assert z[ref.columns].sort_values(['model','condition','structure','level']).reset_index(drop=True).equals(ref.reset_index(drop=True))
 for _,x in z.drop_duplicates(['model','structure','level']).iterrows():
   q=actual[(actual.model==x.model)&(actual.structure==x.structure)&(actual.level==x.level)].iloc[0]
   b=actual[(actual.model==x.model)&(actual.structure=='2')&(actual.level==x.level)].iloc[0]
   assert abs(x.actual_wape_pct-q.actual_wape_pct)<1e-10 and abs(x.fixed_two_level_wape_pct-b.actual_wape_pct)<1e-10
 checks['random_summary_rows']=66;checks['random_plot_rows']=2640
 sensitivity=source(ROOT/'outputs/atm_feedback2_dense_20261111/sensitivity/A_sensitivity.csv');s7=read('S07_sensitivity');f5=read('F05_calibration_sensitivity')
 assert len(s7)==len(f5)==12 and set(s7.model)=={'ets_ana_weekly','xgboost','linear'}
 for _,x in s7.iterrows():
  for df in [f5,sensitivity]:
   z=df[(df.model==x.model)&(df.condition==x.condition)&(df.lead==x.lead)].iloc[0]
   assert np.allclose([z.airport,z.europe,z.A_pp],[x.airport,x.europe,x.A_pp],atol=1e-10)
 checks['sensitivity_cells']=36
 intervals=source(ROOT/'outputs/atm_feedback2_20261111/inference/A_simultaneous_intervals.csv');s4=read('S04_A_simultaneous');f1=read('F01_level_gains');f1=f1.set_index('model');s4=s4.set_index(['model','block_origins'])
 assert len(s4)==33 and intervals.family_size.eq(11).all()
 for _,x in intervals.iterrows():
  z=s4.loc[(x.model,x.block_origins)]
  assert np.allclose([z.A_pp,z.simultaneous_low_pp,z.simultaneous_high_pp],[x.A_pp,x.simultaneous_low_pp,x.simultaneous_high_pp],atol=1e-10)
  if x.block_origins==8:
   y=f1.loc[x.model];assert np.allclose([y.A,y.simultaneous_low_pp,y.simultaneous_high_pp],[x.A_pp,x.simultaneous_low_pp,x.simultaneous_high_pp],atol=1e-10)
 checks['simultaneous_intervals']=33
 neg=source(ROOT/'outputs/atm_negative_impact_20261112/level_impact.csv');f7=read('F07_negative_diagnostics');s8=read('S08_negative_mints');assert len(f7)==len(s8)==44
 for _,x in f7.iterrows():
  r=neg[(neg.model==x.model)&(neg.structure==x.structure)&(neg.method==x.method)&(neg.level==x.level)].iloc[0]
  assert abs(x.negative_count/x.records*100-x.negative_pct)<1e-10
  assert abs(r.wape_original_pct-r.wape_nodewise_zero_pct-x.nodewise_zero_gain_pp)<1e-10
 checks['negative_cells']=44
 for p in (O/'data').glob('*.csv'):
  df=pd.read_csv(p);assert not np.isinf(df.select_dtypes('number').to_numpy()).any(),p
 checks['csv_no_infinity']=True
 result={'status':'passed','checks':checks,'source_sha256':inputs,'scope':'Independent cross-check of final table and plotting CSVs against original result tables; original experiment numerical audits are inherited, not repeated.'}
 (O/'reproducibility/artifact_cross_verification.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':print(json.dumps(verify()['checks']))
