#!/usr/bin/env python3
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from types import SimpleNamespace
import sys,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.reexperiment import make_context,load_data
from src.module.resnet18 import Forecaster
from src.module.common import infer_neural
E=ROOT/'outputs/resnet_extension_cuda_2026-11-02';P=ROOT/'outputs/resnet_reconciliation_diagnostic_2026-11-02'
ctx=make_context(SimpleNamespace(legacy_root=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'),output_dir=E,device='cuda',workers=2,seeds=[2021,2022,2023],epochs=100,patience=10,batch_size=32));rows=[]
for level in ['europe','region','state','airport']:
 data=load_data(ctx,level)
 with np.load(E/'forecasts/resnet18'/f'{level}_test.npz') as z:dates=z['target_dates'];saved=z['prediction'];actual=z['actual']
 selected=np.arange(len(saved));all_dates=data['test']['Y_dates'][:,0];ids=np.array([np.flatnonzero(all_dates==dates[i,0])[0] for i in selected]);assert np.array_equal(data['test']['Y_dates'][ids],dates[selected]);parts=[]
 for seed in ctx.seeds:
  model=Forecaster().build(len(data['channels'])).to('cuda');checkpoint=E/'models/resnet18'/level/f'seed_{seed}/best_model.pt'
  model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True));model.eval()
  pp=infer_neural(model,data['test'],ids,'cuda',32);parts.append(pp*data['scale']+data['mean']);del model
 pred=np.mean(parts,axis=0);gap=float(np.max(np.abs(pred-saved[selected])));relative=float(np.linalg.norm(pred-saved[selected])/np.linalg.norm(saved[selected]));print({'level':level,'gap':gap,'relative':relative,'saved_mean':float(saved[selected].mean()),'replayed_mean':float(pred.mean())},flush=True);assert relative<1e-5
 rows.append({'level':level,'origins_checked':selected.tolist(),'seeds':ctx.seeds,'absolute_gap_max':gap,'relative_l2_gap':relative,'node_order_scaling_dates_match':True});print(rows[-1],flush=True)
 del data;torch.cuda.empty_cache()
(P/'checkpoint_replay.json').write_text(json.dumps({'status':'passed','device':torch.cuda.get_device_name(0),'training_performed':False,'levels':rows},indent=2))
