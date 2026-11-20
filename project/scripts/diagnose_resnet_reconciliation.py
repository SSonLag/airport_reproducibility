#!/usr/bin/env python3
"""Read-only replay and bias/projection diagnostics for the ResNet-18 anomaly."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from types import SimpleNamespace
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.reexperiment import make_context,assemble_panel
P=ROOT/'outputs/resnet_reconciliation_diagnostic_2026-11-02';P.mkdir(exist_ok=True)
E=ROOT/'outputs/resnet_extension_cuda_2026-11-02';U=ROOT/'outputs/all_model_economics_2026-11-02'
ctx=make_context(SimpleNamespace(legacy_root=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'),output_dir=E,device='cpu',workers=2,seeds=[2021,2022,2023],epochs=100,patience=10,batch_size=32))
S=np.asarray(ctx.hierarchy['summing_matrix']);A=np.hstack([np.eye(32),-S[:32]]);assert np.array_equal(S[32:],np.eye(71))
levels={'all':slice(None),**ctx.hierarchy['level_slices']}
summary=[];groups=[];nodes=[];levelrows=[];replay=[];stages=[]
def score(y,p):return float(100*np.abs(y-p).sum()/np.abs(y).sum())
def decomp(e):
 mu=e.mean(0);return float(np.mean(e**2)),float(np.mean(mu**2)),float(np.mean((e-mu)**2))
for model in ['resnet18','resnet50']:
 panel=assemble_panel(ctx,model);y=panel.actual.reshape(-1,28,103);base=panel.base_forecast.reshape(y.shape)
 with np.load(E/'reconciliation'/model/'forecasts.npz') as z:
  assert np.array_equal(z['actual'],panel.actual);assert np.array_equal(z['Base'],panel.base_forecast)
  rec=z['MinT-S'].reshape(y.shape);saved_methods={k:z[k].reshape(y.shape) for k in z.files if k!='actual'}
 with np.load(U/'forecasts/daily'/model/'base/test.npz') as z:assert np.array_equal(y,z['actual']);assert np.array_equal(base,z['prediction'])
 # Diagnostic counterfactuals use Test mean errors, never replace official forecasts.
 pred={k:np.empty_like(base) for k in ['constraint_replay','whitened_replay','uncentered_second_moment','mean_removed_then_reconcile']}
 for start,end in [(0,7),(7,14),(14,21),(21,28)]:
  e=(y-base)[:,start:end].reshape(-1,103);W,wa=ctx.sup.MATRIX.MINT.estimate_mint_shrink_covariance(e)
  K=np.linalg.solve(A@W@A.T,(W[32:]@A.T).T).T
  G=np.eye(103)-W@A.T@np.linalg.solve(A@W@A.T,A)
  assert np.max(np.abs(G@S-S))<1e-7
  L=np.linalg.cholesky(W);Q,_=np.linalg.qr(np.linalg.solve(L,S),mode='reduced');Gw=L@Q@Q.T@np.linalg.solve(L,np.eye(103))
  out=(base[:,start:end].reshape(-1,103)@G.T).reshape(len(y),end-start,103)
  out2=(base[:,start:end].reshape(-1,103)@Gw.T).reshape(out.shape)
  assert np.max(np.abs(out-rec[:,start:end]))<1e-6;assert np.max(np.abs(out2-out))<1e-6
  pred['constraint_replay'][:,start:end]=out;pred['whitened_replay'][:,start:end]=out2
  mu=e.mean(0);M=W+np.outer(mu,mu);GM=np.eye(103)-M@A.T@np.linalg.solve(A@M@A.T,A)
  pred['uncentered_second_moment'][:,start:end]=(base[:,start:end].reshape(-1,103)@GM.T).reshape(out.shape)
  pred['mean_removed_then_reconcile'][:,start:end]=((base[:,start:end].reshape(-1,103)+mu)@G.T).reshape(out.shape)
  er=(y[:,start:end]-out).reshape(-1,103);bm=mu[32:];rm=er[:,32:].mean(0)
  v=np.linalg.eigvalsh(W)
  groups.append({'model':model,'lead_group':f'{start+1}_{end}','shrinkage':wa.get('shrinkage_intensity'),'W_min_eigenvalue':float(v.min()),'W_condition':float(np.linalg.cond(W)),'constraint_condition':float(np.linalg.cond(A@W@A.T)),'G_max_abs':float(np.abs(G).max()),'G_bottom_row_l1_max':float(np.abs(G[32:]).sum(1).max()),'identity_gap':float(np.abs(G@S-S).max()),'replay_gap':float(np.abs(out-rec[:,start:end]).max()),'whitened_qr_gap':float(np.abs(out2-out).max()),'base_wape':score(y[:,start:end,32:],base[:,start:end,32:]),'recon_wape':score(y[:,start:end,32:],out[:,:,32:]),'base_bias_rms':float(np.sqrt(np.mean(bm**2))),'recon_bias_rms':float(np.sqrt(np.mean(rm**2))),'mean_error_mapping_gap':float(np.abs(er.mean(0)-G@mu).max()),'base_incoherence_mean_l2':float(np.linalg.norm(A@mu))})
  # By upper-level block, exactly decompose how projection changes mean bottom errors.
  for lv,sl in ctx.hierarchy['level_slices'].items():
   part=G[32:,sl]@mu[sl]
   for j,name in enumerate(ctx.hierarchy['level_nodes']['airport']):stages.append({'model':model,'lead_group':f'{start+1}_{end}','airport':name,'source_level':lv,'reconciled_mean_error_component':float(part[j]),'base_mean_error':float(bm[j]),'reconciled_mean_error':float(rm[j])})
 for method,p in {**saved_methods,**pred}.items():
  e=(y-p)[:,:,32:].reshape(-1,71);mse,bias,var=decomp(e)
  summary.append({'model':model,'method':method,'wape':score(y[:,:,32:],p[:,:,32:]),'mse':mse,'bias_squared':bias,'centered_variance':var,'bias_share':bias/mse,'negative_prediction_fraction':float((p[:,:,32:]<0).mean()),'min_prediction':float(p[:,:,32:].min()),'coherence_max':float(np.abs(p.reshape(-1,103)-p[:,:,32:].reshape(-1,71)@S.T).max())})
  if method in ['Base','MinT-S']:
   for level,sl in levels.items():levelrows.append({'model':model,'method':method,'level':level,'wape':score(y[:,:,sl],p[:,:,sl])})
 eb=(y-base)[:,:,32:].reshape(-1,71);er=(y-rec)[:,:,32:].reshape(-1,71);den=float(np.abs(y[:,:,32:]).sum())
 for j,name in enumerate(ctx.hierarchy['level_nodes']['airport']):
  nodes.append({'model':model,'airport':name,'base_mae':float(np.abs(eb[:,j]).mean()),'recon_mae':float(np.abs(er[:,j]).mean()),'base_mean_error':float(eb[:,j].mean()),'recon_mean_error':float(er[:,j].mean()),'wape_delta_contribution_pp':float(100*(np.abs(er[:,j]).sum()-np.abs(eb[:,j]).sum())/den)})
 # Relate upper-level scale/bias to aggregation of airport forecasts.
 for level,sl in ctx.hierarchy['level_slices'].items():
  bp=base[:,:,sl];yy=y[:,:,sl];bottomup=base[:,:,32:]@S[sl].T
  replay.append({'model':model,'level':level,'actual_mean':float(yy.mean()),'base_mean':float(bp.mean()),'sum_airport_prediction_mean':float(bottomup.mean()),'base_signed_pct':float(100*(bp-yy).sum()/yy.sum()),'incoherence_signed_pct':float(100*(bp-bottomup).sum()/yy.sum())})
for name,rows in [('summary',summary),('groups',groups),('airport_contributions',nodes),('levels',levelrows),('input_level_bias',replay),('mean_error_components',stages)]:pd.DataFrame(rows).to_csv(P/f'{name}.csv',index=False)
verify={'status':'passed','models':['resnet18','resnet50'],'actuals_node_order_dates_and_unified_source_match':True,'independent_constraint_and_whitened_qr_replay':True,'max_replay_gap':max(x['replay_gap'] for x in groups),'max_qr_gap':max(x['whitened_qr_gap'] for x in groups),'max_identity_gap':max(x['identity_gap'] for x in groups),'official_predictions_modified':False,'diagnostic_only_test_mean_interventions':['uncentered_second_moment','mean_removed_then_reconcile']}
(P/'verification.json').write_text(json.dumps(verify,indent=2));print(json.dumps(verify,indent=2))
print(pd.DataFrame(summary).query("method in ['Base','MinT-S','uncentered_second_moment','mean_removed_then_reconcile']").to_string(index=False))
