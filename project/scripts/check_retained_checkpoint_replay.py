#!/usr/bin/env python3
"""Replay original Test forecasts from retained DLinear/OLinear weights, no fitting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from types import SimpleNamespace
import json,sys,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.module.common import configure,legacy
from src.prospective_experiment import Experiment

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=parser.parse_args()
 import torch
 torch.set_num_threads(1)
 source=ROOT/'outputs/prospective_2026-11-04';out=ROOT/'outputs/atm_weight_reconstruction_feasibility_20261116'
 protocol=json.loads((source/'protocol.json').read_text());legacy_root=Path(protocol['settings']['legacy_root'])
 configure(legacy_root);sup=legacy('supplement')
 h=sup.load_original_hierarchy(SimpleNamespace(raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES))
 values=np.asarray(h['all_values'],float);dates=pd.DatetimeIndex(h['dates'])
 with np.load(source/'hierarchy.npz') as z:levels=z['levels'].copy();nodes=z['nodes'].copy();s=z['summing_matrix'].copy()
 data_hash=hashlib.sha256(values.tobytes()+dates.values.tobytes()+s.tobytes()+nodes.tobytes()+levels.tobytes()).hexdigest()
 assert data_hash==protocol['data_sha256']
 worker=Experiment.__new__(Experiment);settings=protocol['settings'].copy();settings['legacy_root']=legacy_root
 worker.a=SimpleNamespace(**settings);worker.device=args.device;worker.factory=None;worker.dates=dates
 checks=[];tracked={}
 for name in ['dlinear','olinear']:
  print('Original Test replay:',name,flush=True)
  c=json.loads((source/'selection'/name/'selection.json').read_text())['candidate_index'];candidate=protocol['grid'][name][c]
  with np.load(source/'test'/name/'forecasts.npz') as z:ids=z['ids'].copy();expected=z['base__Unreconciled'].copy()
  for level in ['airport','state','region','europe']:
   ix=np.flatnonzero(levels==level);folder=source/'models'/name/f'candidate_{c}/2021-12-31'/level
   for p in folder.rglob('*'):
    if p.is_file():tracked[str(p)]=digest(p)
   fit=json.loads((folder/'fit.json').read_text())
   pred=worker.predict_level(name,candidate,values[:,ix],ids,folder,fit)
   ref=expected[:,:,ix];difference=pred-ref
   checks.append(dict(model=name,level=level,origins=len(ids),horizon=28,nodes=len(ix),
    max_abs_movement_difference=float(np.abs(difference).max()),mae_movement_difference=float(np.abs(difference).mean()),
    atol_movements=.01,rtol=1e-6,passed=bool(np.allclose(pred,ref,atol=.01,rtol=1e-6))))
   print(checks[-1],flush=True)
 assert all(digest(Path(p))==h for p,h in tracked.items())
 report=dict(device=args.device,status='passed' if all(c['passed'] for c in checks) else 'failed',checks=checks,
  scope='166 original Test origins at all four levels; seed ensemble replay only (original corrected per-seed reference absent)',
  training_performed=False,new_period_evaluated=False,weights_estimated=False,source_modified=False,
  raw_data_sha256=data_hash,checkpoint_inputs_sha256=tracked,
  current_inference_code_sha256={str(p):digest(p) for p in [ROOT/'src/prospective_experiment.py',ROOT/'scripts/check_retained_checkpoint_replay.py']})
 out.mkdir(exist_ok=True);(out/f'retained_checkpoint_replay_{args.device}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 if report['status']=='failed':raise SystemExit(1)
if __name__=='__main__':main()
