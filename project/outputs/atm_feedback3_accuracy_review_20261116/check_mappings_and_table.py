from pathlib import Path
import json,re
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2];O=Path(__file__).parent;D=O/'saved_checks'
with np.load(R/'outputs/prospective_atm_selected_12_combined/hierarchy.npz') as z:s=z['summing_matrix'];bottom=z['bottom_indices'];levels=z['levels'];nodes=z['nodes']
roots=[R/'outputs'/n/'random' for n in ['atm_feedback2_random_5models_R30_20261111','atm_feedback2_random_remaining5_R30_20261112','atm_feedback2_random_sarima_R30_20261112']]
for i in range(30):
 maps=[json.load(open(p/f'mapping_{i:03}.json')) for p in roots];ref=maps[0]
 assert all(m==ref for m in maps);assert ref['seed']==20261111+i;assert np.array_equal(nodes,np.asarray(ref['nodes']))
 ss=np.asarray(ref['summing_matrix']);perm=np.asarray(ref['column_permutation']);expected=s[:,perm].copy();expected[bottom]=np.eye(71);assert np.array_equal(ss,expected);assert np.array_equal(ss.sum(1),s.sum(1))
 for row in ss[levels=='state']:
  assert sum(np.all(row<=region) for region in ss[levels=='region'])==1
names={'ETS':'ets_ana_weekly','SARIMA':'sarima_auto_weekly','Ridge':'ridge','Lasso':'lasso','XGBoost':'xgboost','LSTM':'lstm','Linear':'linear','NLinear':'nlinear','DLinear':'dlinear','OLinear':'olinear','TimeMixer':'timemixer'}
a=pd.read_csv(D/'actual_metrics.csv');checked=0
for line in (R/'docs/paper_ATM_eng/tables/expansion.tex').read_text().splitlines():
 cells=line.split(' & ')
 if cells[0] not in names:continue
 m=names[cells[0]];g=a[a.model==m].set_index('structure')
 for col,level in [(1,'airport_wape'),(6,'total_wape')]:
  for offset,k in enumerate(['2','3-state','3-region','4']):
   v=float(re.search(r'[-+]?\d+\.\d+',cells[col+offset]).group());assert abs(v-g.loc[k,level])<=.005000001;checked+=1
  d=g.loc['4',level]-g.loc['2',level];text=cells[col+4];v=float(re.search(r'[-+]?\d+\.\d+',text).group());assert abs(v-d)<=.000500001;checked+=1
  if abs(d)>=.01:assert ('225,242,227' if d<0 else '250,226,226') in text
  else:assert 'cellcolor' not in text
(D/'mapping_and_table_verification.json').write_text(json.dumps(dict(status='passed',mapping_archives=3,mappings_per_archive=30,nesting_and_cardinalities_verified=True,table3_numeric_cells_checked=checked,table3_color_threshold_verified=True),indent=2))
print('verified mappings and Table 3',checked)
