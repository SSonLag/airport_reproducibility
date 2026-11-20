#!/usr/bin/env python3
"""Audit paired inference, all-model coverage, decomposition and covariance replay."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/airport-matplotlib')
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace
from statsmodels.stats.multitest import multipletests
from src.reexperiment import make_context
from src.module import MODELS
from src.module.common import write_json
from scripts.statistical_validation_core import RefitMinTS,draw_counts,interval
from scripts.run_statistical_validation import load_case,CONTRASTS
P=ROOT/'outputs/statistical_validation_2026-11-02'


def main():
    f=pd.read_csv(P/'fixed_projection_inference.csv');r=pd.read_csv(P/'refitted_projection_inference.csv')
    assert len(f)==4064 and len(r)==342
    primary=lambda d:d[(d.frequency=='daily')&(d.level=='airport')&(d.lead_group=='pooled')&(d.block_length==4)]
    fp,rp=primary(f),primary(r);assert len(fp)==144 and len(rp)==108
    assert set(fp.model)==set(rp.model)==set(MODELS)
    for df in [f,r]:
        assert not df.duplicated(['frequency','model','level','lead_group','block_length','contrast']).any()
        assert np.isfinite(df[['delta_wape_pp','ci95_low','ci95_high','bootstrap_p_two_sided']].to_numpy()).all()
        assert (df.ci95_low<=df.ci95_high).all()
        assert df.bootstrap_p_two_sided.between(0,1).all()
        for label,g in df[df.p_holm.notna()].groupby('test_family'):
            expected=multipletests(g.bootstrap_p_two_sided,method='holm')[1];np.testing.assert_allclose(expected,g.p_holm,atol=1e-14)
    # Fixed-projection and refit point estimates must be identical, only uncertainty changes.
    q=fp.merge(rp,on=['model','contrast'],suffixes=('_fixed','_refit'))
    np.testing.assert_allclose(q.delta_wape_pp_fixed,q.delta_wape_pp_refit,atol=1e-10)
    pivot=fp.pivot(index='model',columns='contrast',values='delta_wape_pp')
    np.testing.assert_allclose(pivot.econ_after,pivot.econ_before+pivot.after_minus_before,atol=1e-10)
    np.testing.assert_allclose(pivot.econ_after,pivot.econ_shared_history_matrix+pivot.matrix_change_component,atol=1e-10)
    # Independent direct sums from saved predictions, not bootstrap summary code.
    for model in MODELS:
        y,_,p=load_case('daily',model);scores={k:100*np.abs(y[:,:,32:]-v[:,:,32:]).sum()/np.abs(y[:,:,32:]).sum() for k,v in p.items()}
        for c in list(CONTRASTS)[:6]:
            point=sum(v*scores[k] for k,v in CONTRASTS[c].items())
            assert np.isclose(point,float(rp[(rp.model==model)&(rp.contrast==c)].iloc[0].delta_wape_pp),atol=1e-10)
    # Every returned bootstrap interval is independently reproduced from saved replicate scores.
    for path in (P/'refit_samples').glob('*/*.npz'):
        freq=path.parent.name;name,block=path.stem.rsplit('_block',1)
        with np.load(path) as z:
            for contrast in z.files:
                row=r[(r.frequency==freq)&(r.model==name)&(r.block_length==int(block))&(r.contrast==contrast)].iloc[0]
                expected=interval(row.delta_wape_pp,z[contrast])
                for key in ['ci95_low','ci95_high','bootstrap_p_two_sided']:assert np.isclose(expected[key],row[key],atol=1e-12)
    z=interval(0,np.zeros(99));assert z['bootstrap_p_two_sided']==1 and z['ci95_low']==z['ci95_high']==0
    w=draw_counts(166,4,20,7);assert np.all(w.sum(1)==166)
    # Test weighted-moment covariance against the original estimator on literal duplicated rows.
    ctx=make_context(SimpleNamespace(legacy_root=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'),output_dir=P,device='cuda',workers=2,seeds=[2021,2022,2023],epochs=100,patience=10,batch_size=32))
    comparisons=0;max_relative=0.
    with torch.inference_mode():
        for model in MODELS:
            y,_,p=load_case('daily',model)
            for key in ['H','E']:
                for start in [0,7,14,21]:
                    e=(y-p[key])[:,start:start+7];engine=RefitMinTS(e,ctx.hierarchy['summing_matrix'])
                    counts=np.vstack([np.ones(166),draw_counts(166,8,1,19)])
                    _,intensity,cov=engine.fit(counts)
                    for i,w in enumerate(counts):
                        ids=np.repeat(np.arange(166),w.astype(int));reference,audit=ctx.sup.MATRIX.MINT.estimate_mint_shrink_covariance(e[ids].reshape(-1,103))
                        diff=float(np.max(np.abs(cov[i].cpu().numpy()-reference))/max(np.max(np.abs(reference)),1))
                        assert diff<1e-10,(model,key,start,diff)
                        assert abs(float(intensity[i])-audit['shrinkage_intensity'])<1e-10
                        max_relative=max(max_relative,diff);comparisons+=1
                    del engine
            torch.cuda.empty_cache()
    audits=[json.loads(p.read_text()) for p in (P/'refit_case_audits').glob('*.json')];assert len(audits)==57
    maxgap=max(a['full_sample_replay_max_abs_gap'] for a in audits);assert maxgap<1e-7
    report={'status':'passed','daily_models':18,'monthly_references':1,'fixed_rows':len(f),'refit_rows':len(r),'refit_cases':57,'direct_covariance_equivalence_checks':comparisons,'max_covariance_relative_gap':max_relative,'max_saved_projection_replay_gap':maxgap,'replicate_ci_and_p_values_reproduced':True,'all_holm_families_reproduced':True,'contrast_decomposition_identities':True,'same_point_estimates_fixed_and_refit':True,'zero_effect_boundary_test':True}
    write_json(P/'verification.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
