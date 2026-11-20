import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,re
R=Path(__file__).resolve().parents[1]/'project';sys.path.insert(0,str(R))
import numpy as np,pandas as pd
from scripts.run_atm_feedback2 import joint_intervals,MODELS,SAVED
O=Path(__file__).resolve().parents[1]/'work'/('statistics_'+__import__('time').strftime('%Y%m%d_%H%M%S'));O.mkdir(parents=True,exist_ok=False);D=O/'saved_checks';D.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
P=R/'docs/paper_ATM_eng';(O/'manuscript_before.json').write_text(json.dumps({str(p.relative_to(P)):sha(p) for p in P.rglob('*') if p.is_file()},indent=2))
source=R/'outputs/prospective_atm_selected_12_combined';analysis=R/'outputs/atm_structure_events_selected_12_v2'
with np.load(source/'hierarchy.npz') as z:levels=z['levels'];bottom=z['bottom_indices'];total=np.flatnonzero(levels=='europe');dates=z['dates']
gains=[];points=[];saved_sources={};casechecks=[]
for m in MODELS:
 path=source/'test'/m/'forecasts.npz';saved_sources[str(path.relative_to(R))]=sha(path)
 with np.load(path) as z:y=z['actual'];ids=z['ids']
 ps={}
 for k in SAVED:
  path=analysis/m/SAVED[k]/'forecasts.npz';saved_sources[str(path.relative_to(R))]=sha(path)
  with np.load(path) as z:
   assert np.array_equal(ids,z['ids']);p=np.zeros_like(y);p[:,:,z['node_indices']]=z['MinT-S']
  assert np.max(np.abs(p[:,:,bottom].sum(2)-p[:,:,total].squeeze(2)))<1e-5
  ps[k]=p;wa=100*np.abs(p[:,:,bottom]-y[:,:,bottom]).sum()/y[:,:,bottom].sum();wt=100*np.abs(p[:,:,total]-y[:,:,total]).sum()/y[:,:,total].sum();points.append(dict(model=m,structure=k,airport_wape=wa,total_wape=wt,C=wa-wt))
 ga=(np.abs(ps['2']-y)[:,:,bottom]-np.abs(ps['4']-y)[:,:,bottom]).sum((1,2));gt=(np.abs(ps['2']-y)[:,:,total]-np.abs(ps['4']-y)[:,:,total]).sum((1,2));gains.append(gt-ga)
 if m=='xgboost':
  picked=np.round(np.linspace(0,len(ids)-1,5)[1:-1]).astype(int)
  for i in picked:
   for k,p in ps.items():
    e=(p-y)[i,0,bottom];casechecks.append(dict(model=m,structure=k,origin_position=int(i),origin_id=int(ids[i]),target_date=str(dates[ids[i]])[:10],abs_airport=float(np.abs(e).sum()),abs_net=float(abs(e.sum()))))
 den=y[:,:,bottom].sum((1,2))
pd.DataFrame(points).to_csv(D/'actual_metrics.csv',index=False);pd.DataFrame(casechecks).to_csv(D/'case_balances.csv',index=False)
g=np.asarray(gains);np.savez_compressed(D/'bootstrap_inputs.npz',gains_original_positive_convention=g,denominator=den,models=MODELS,ids=ids)
old=pd.read_csv(R/'outputs/atm_feedback2_20261111/inference/A_simultaneous_intervals.csv');baseline=[]
for block in [4,8,13]:
 p,l,h=joint_intervals(g,den,block,4000,20261111)
 for i,m in enumerate(MODELS):
  a=old[(old.model==m)&(old.block_origins==block)].iloc[0];assert np.allclose([p[i],l[i],h[i]],[a.A_pp,a.simultaneous_low_pp,a.simultaneous_high_pp],rtol=0,atol=1e-12)
  baseline.append(dict(model=m,block=block,A=-p[i],low=-h[i],high=-l[i]))
pd.DataFrame(baseline).to_csv(D/'baseline_4000_signed.csv',index=False)
# Independent checks of all 30 mappings per model/structure/level.
handoff=R/'outputs/atm_pipeline_handoff';random=pd.read_csv(handoff/'random_metrics_11models.csv');summary=pd.read_csv(handoff/'actual_vs_random_11models.csv');randomchecks=[]
for _,row in summary.iterrows():
 a=random[(random.model==row.model)&(random.structure==row.structure)&(random.level==row.level)].wape_pct.to_numpy();assert len(a)==30
 point=float(row.actual_wape_pct);better=int(np.sum(a<point-1e-8));ties=int(np.sum(abs(a-point)<=1e-8));assert better==row.random_better_count;assert ties==row.tie_count;assert abs(a.mean()-row.random_mean_wape_pct)<1e-10
 pp=next(x for x in points if x['model']==row.model and x['structure']==row.structure);assert abs(pp['airport_wape' if row.level=='airport' else 'total_wape']-point)<1e-10
 ref=next(x for x in points if x['model']==row.model and x['structure']=='2')['airport_wape' if row.level=='airport' else 'total_wape']
 randomchecks.append(dict(model=row.model,structure=row.structure,level=row.level,actual=point,random_mean=a.mean(),actual_minus_random_mean=point-a.mean(),random_better=better,ties=ties,actual_minus_two=point-ref))
pd.DataFrame(randomchecks).to_csv(D/'random_comparison.csv',index=False)
# Active wording and unresolved internal image convention are kept visible.
hits=[]
for p in P.rglob('*.tex'):
 for i,line in enumerate(p.read_text().splitlines(),1):
  if re.search(r'Positive error changes indicate improvement|positive.*(?:improvement|gain)|Sample total|sample total',line):hits.append(dict(file=str(p.relative_to(P)),line=i,text=line))
(D/'wording_hits.json').write_text(json.dumps(hits,indent=2))
(D/'source_hashes.json').write_text(json.dumps(saved_sources,indent=2))
(D/'verification.json').write_text(json.dumps(dict(status='passed',models=len(MODELS),structures=4,baseline_intervals_reproduced=33,random_comparisons=len(randomchecks),random_repetitions=30,case_rule='np.round(np.linspace(0,165,5)[1:-1]).astype(int) => 41,82,124 (NumPy ties-to-even)',figures_generated=False,remaining=['visual figure labels/signs need separate audit','new-period availability/history inventory','manuscript numeric formatting and layout review']),indent=2))
print('SAVED CHECKS COMPLETE',flush=True)
# Fixed method; all 11 model contrasts jointly per block, repeat with predeclared RNG seeds.
rows=[];reps=100000;n=len(den)
for block in [4,8,13]:
 for seed in [20261111,20261112,20261113]:
  rng=np.random.default_rng(seed);draws=np.empty((11,reps));indices=np.empty((reps,n),dtype=np.uint16)
  for start in range(0,reps,2000):
   size=min(2000,reps-start);ix=((rng.integers(n,size=(size,int(np.ceil(n/block))))[:,:,None]+np.arange(block))%n).reshape(size,-1)[:,:n];indices[start:start+size]=ix
   draws[:,start:start+size]=100*g[:,ix].sum(2)/den[ix].sum(1)
  point=100*g.sum(1)/den.sum();critical=float(np.quantile(np.max(abs(draws-point[:,None]),axis=0),.95))
  for m,p in zip(MODELS,point):rows.append(dict(model=m,block=block,seed=seed,replicates=reps,A=-p,low=-p-critical,high=-p+critical,critical=critical))
  np.savez_compressed(D/f'bootstrap_block{block}_seed{seed}.npz',indices=indices,draws_original_positive_convention=draws,point_original_positive_convention=point,models=MODELS,critical=critical)
  pd.DataFrame(rows).to_csv(D/'bootstrap_stability_signed.csv',index=False);print('BOOTSTRAP COMPLETE',block,seed,flush=True)
(D/'BOOTSTRAP_COMPLETE.json').write_text(json.dumps(dict(status='complete',replicates=reps,RNG_seeds=[20261111,20261112,20261113],blocks=[4,8,13],method='unchanged centered non-studentized max absolute error, 95%, 11 contrasts per family',all_draws_and_indices_saved=True),indent=2))
