#!/usr/bin/env python3
"""Availability and bootstrap-block checks for every economic reference."""
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/airport-matplotlib")
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.economic_experiment import gain_interval
from src.module import MODELS
P=ROOT/'outputs/all_model_economics_2026-11-02';rows=[];selected=[]
for freq,model in [('daily',m) for m in MODELS]+[('monthly','seasonal_naive_12')]:
 root=P/'forecasts'/freq/model
 with np.load(root/'gdp_esi/test.npz') as z:y=z['actual'];prediction=z['prediction']
 path=P/'information_audit'/f'{freq}_14_test.json'
 if not path.exists():path=ROOT/'outputs/strong_economic_overlay_2026-11-02/information_audit'/f'{freq}_14_test.json'
 audit=json.loads(path.read_text());keep=np.array([not t['esi']['prior_snapshot_after_withdrawal'] for t in audit['traces']]);assert len(keep)==len(y)
 for control in ['base','history','timing_only']:
  with np.load(root/control/'test.npz') as z:base=z['prediction']
  tag={'frequency':freq,'family':model,'control':control}
  length=4 if freq=='daily' else 6
  rows.append({**tag,'analysis':'exclude_esi_withdrawal_carry',**gain_interval(y[keep,:,32:],base[keep,:,32:],prediction[keep,:,32:],length)})
  for block in ([4,8,13] if freq=='daily' else [6,9,12]):rows.append({**tag,'analysis':'block_sensitivity',**gain_interval(y[:,:,32:],base[:,:,32:],prediction[:,:,32:],block)})
 for info in ['bias','history','timing_only','gdp','gdp_esi','gdp_esi_30d']:
  cfg=json.loads((root/info/'complete.json').read_text());selected.append({'frequency':freq,'family':model,'information':info,**{k:cfg[k] for k in ['selected_alpha','selected_strength','validation_wape_pct']}})
pd.DataFrame(rows).to_csv(P/'sensitivities.csv',index=False);pd.DataFrame(selected).to_csv(P/'selected_heads.csv',index=False)
print('Availability/block sensitivities:',len(rows),'selected head conditions:',len(selected))
