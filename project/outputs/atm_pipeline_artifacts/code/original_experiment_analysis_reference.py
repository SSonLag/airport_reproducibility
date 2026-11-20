#!/usr/bin/env python3
"""Feedback 2 follow-up: immutable source forecasts, isolated resumable stages."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prospective_experiment import Experiment, STATISTICAL, shrink_covariance, mint_projection
from src.module.common import configure, legacy

MODELS = ['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm',
          'linear','nlinear','dlinear','olinear','timemixer']
REPRESENTATIVES = ['ets_ana_weekly','xgboost','linear']
RANDOM_MODELS = ['ets_ana_weekly','xgboost','lstm','linear','nlinear']
REMAINING_RANDOM_MODELS = [m for m in MODELS if m not in RANDOM_MODELS]

def selected_random_models(request):
    if request == ['remaining']:
        return REMAINING_RANDOM_MODELS.copy()
    if request == ['all']:
        return MODELS.copy()
    if not request or len(request)!=len(set(request)) or set(request)-set(MODELS):
        raise ValueError('--random-models: use remaining, all, or unique model names from the 11 study models')
    return list(request)
STRUCTURES = {'2': ['europe','airport'], '3-state':['europe','state','airport'],
              '3-region':['europe','region','airport'],
              '4':['europe','region','state','airport']}
SAVED = dict(zip(STRUCTURES, ['2_airport_europe','3_airport_state_europe',
                             '3_airport_region_europe','4_full']))

def write_json(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20), b''): h.update(b)
    return h.hexdigest()

def cancellation(y,p,bottom,total):
    den=y[...,bottom].sum()
    airport=100*np.abs(p[...,bottom]-y[...,bottom]).sum()/den
    aggregate=100*np.abs(p[...,total]-y[...,total]).sum()/den
    return airport,aggregate,airport-aggregate

def joint_intervals(gains,den,block,reps,seed):
    """Common circular origin bootstrap; centered max absolute error bands (11 A)."""
    n=len(den); rng=np.random.default_rng(seed)
    ix=((rng.integers(n,size=(reps,int(np.ceil(n/block))))[:,:,None]+
         np.arange(block))%n).reshape(reps,-1)[:,:n]
    point=100*gains.sum(1)/den.sum()
    draws=100*gains[:,ix].sum(2)/den[ix].sum(1)
    critical=np.quantile(np.max(np.abs(draws-point[:,None]),axis=0),.95)
    return point,point-critical,point+critical

def duration(seconds):
    seconds=max(0,int(seconds))
    hours,remainder=divmod(seconds,3600); minutes,seconds=divmod(remainder,60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'

def random_summing(s,bottom,seed):
    """Permute bottom memberships globally, keeping all nested group cardinalities."""
    rng=np.random.default_rng(seed); perm=rng.permutation(len(bottom))
    out=s[:,perm].copy(); out[bottom]=np.eye(len(bottom))
    return out,perm

class Followup:
    def __init__(self,a):
        self.a=a; self.sources={}
        self.h=self.load(a.source/'hierarchy.npz')
        self.nodes=self.h['nodes'].astype(str); self.levels=self.h['levels'].astype(str)
        self.bottom=self.h['bottom_indices']; self.s=self.h['summing_matrix']
        self.dates=pd.DatetimeIndex(self.h['dates']); self.total=np.flatnonzero(self.levels=='europe')
        if len(self.bottom)!=71 or len(self.total)!=1: raise ValueError('Expected 71 airports / one total')
        if json.loads((a.source/'completion.json').read_text())['status']!='complete':
            raise ValueError('Source is not complete')
        self.values=None
    def load(self,p):
        self.sources[str(p.resolve())]=sha(p)
        with np.load(p,allow_pickle=False) as z: return {k:z[k].copy() for k in z.files}
    def raw(self):
        if self.values is None:
            if self.a.data_panel:
                z=self.load(self.a.data_panel); values=z['values'].astype(float)
                if not np.array_equal(z['summing_matrix'],self.s): raise ValueError('Panel hierarchy differs')
                if not np.array_equal(z['nodes'].astype(str),self.nodes): raise ValueError('Panel node order differs')
                if not np.array_equal(pd.DatetimeIndex(z['dates']),self.dates): raise ValueError('Panel dates differ')
            else:
                configure(self.a.legacy_root); sup=legacy('supplement')
                h=sup.load_original_hierarchy(SimpleNamespace(raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,
                    reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES))
                values=np.asarray(h['all_values'],float)
                if not np.array_equal(pd.DatetimeIndex(h['dates']),self.dates): raise ValueError('Raw dates differ')
            digest=hashlib.sha256(values.tobytes()+self.dates.values.tobytes()+self.s.tobytes()+
                self.h['nodes'].tobytes()+self.h['levels'].tobytes()).hexdigest()
            if digest!=json.loads((self.a.source/'protocol.json').read_text())['data_sha256']:
                raise ValueError('Raw panel hash differs from original protocol')
            self.values=values
        return self.values
    def base(self,m):
        z=self.load(self.a.source/'test'/m/'forecasts.npz')
        if not np.isfinite(z['base__Unreconciled']).all(): raise ValueError('Nonfinite base')
        return z
    def pred(self,m,k,z):
        p=self.load(self.a.analysis/m/SAVED[k]/'forecasts.npz')
        if not np.array_equal(p['ids'],z['ids']): raise ValueError('Origin mismatch')
        out=np.zeros_like(z['actual'],dtype=float); out[:,:,p['node_indices']]=p['MinT-S']
        b=out[:,:,self.bottom]; err=np.max(np.abs(out[:,:,self.total]-b.sum(2,keepdims=True)))
        if err>1e-5: raise ValueError('Incoherent saved forecasts')
        return out
    def calibration(self,m):
        selection_path=self.a.source/'selection'/m/'selection.json'
        self.sources[str(selection_path.resolve())]=sha(selection_path)
        selection=json.loads(selection_path.read_text())
        c=selection['candidate_index']; z=self.load(self.a.source/'base'/m/f'candidate_{c}'/'calibration.npz')
        ids=z['ids']; y=np.stack([self.raw()[i:i+28] for i in ids])
        if not ((self.dates[ids].year==2022).all() and (self.dates[ids+27].year==2022).all()):
            raise ValueError('Calibration targets outside 2022')
        return z['ids'],y,z['prediction'],c
    def postprocess(self,out):
        summary=[]; origins=[]; airports=[]; negative=[]; thresholds=[]; cases=[]; timepoints=[]; negative_nodes=[]
        ref=self.raw()[(self.dates>='2016-01-01')&(self.dates<='2021-12-31')][:,self.bottom].mean(0)
        # Equal-count historical volume terciles; ties broken by fixed airport order.
        rank=np.argsort(np.argsort(ref,kind='stable'),kind='stable')
        groups=np.minimum(rank*3//len(rank),2)
        for m in MODELS:
            print(f'postprocess: {m}',flush=True); z=self.base(m); y=z['actual']; predictions={}
            for k in STRUCTURES:
                p=self.pred(m,k,z); predictions[k]=p
                wa,wt,c=cancellation(y,p,self.bottom,self.total)
                summary.append(dict(model=m,structure=k,airport_wape=wa,total_wape=wt,C_pp=c))
                signed=p[:,:,self.bottom]-y[:,:,self.bottom]
                for i,oid in enumerate(z['ids']):
                    pos=np.maximum(signed[i],0).sum(); neg=-np.minimum(signed[i],0).sum()
                    for h in range(28):
                        e=signed[i,h]; timepoints.append(dict(model=m,structure=k,origin_id=int(oid),lead=h+1,
                            target_date=str(self.dates[oid+h].date()),positive_error=float(np.maximum(e,0).sum()),
                            negative_error=float(-np.minimum(e,0).sum()),absolute_error=float(np.abs(e).sum()),
                            aggregate_abs_error=float(abs(e.sum()))))
                    origins.append(dict(model=m,structure=k,origin_id=int(oid),
                        first_target=str(self.dates[oid].date()),positive_error=pos,negative_error=neg,
                        cancelled_absolute_error=2*np.minimum(np.maximum(signed[i],0).sum(1),
                            -np.minimum(signed[i],0).sum(1)).sum()))
                for j,node in enumerate(self.nodes[self.bottom]):
                    d=y[:,:,self.bottom[j]].sum(); e=signed[:,:,j]
                    airports.append(dict(model=m,structure=k,airport=node,volume_group=int(groups[j]),
                        historical_mean=ref[j],wape_pct=100*np.abs(e).sum()/d,bias_pct=100*e.sum()/d,
                        mean_adjustment=float((p-z['base__Unreconciled'])[:,:,self.bottom[j]].mean())))
                if k!='2':
                    e2=np.abs(predictions['2'][:,:,self.bottom]-y[:,:,self.bottom]).sum((0,1))
                    ek=np.abs(signed).sum((0,1)); delta=100*(e2-ek)/y[:,:,self.bottom].sum((0,1))
                    for tau in [1e-8,.01,.05,.1]:
                        thresholds.append(dict(model=m,structure=k,tau_pp=tau,
                            improved=int((delta>tau).sum()),worsened=int((delta< -tau).sum()),
                            near_equal=int((np.abs(delta)<=tau).sum()),
                            improved_pct=100*(delta>tau).mean(),worsened_pct=100*(delta< -tau).mean(),
                            near_equal_pct=100*(np.abs(delta)<=tau).mean()))
            r=[v for v in summary if v['model']==m]; a=(r[0]['total_wape']-r[-1]['total_wape'])-(r[0]['airport_wape']-r[-1]['airport_wape'])
            if abs(a-(r[-1]['C_pp']-r[0]['C_pp']))>1e-8: raise ValueError('A != C4-C2')
            # Representative cases: first-target origins nearest 25/50/75% chronological positions.
            for i in sorted(set(np.round(np.linspace(0,len(z['ids'])-1,5)[1:-1]).astype(int))):
                for k,p in predictions.items():
                    for j,node in enumerate(self.nodes[self.bottom]):
                        cases.append(dict(model=m,structure=k,origin_id=int(z['ids'][i]),airport=node,
                            lead=1,actual=y[i,0,self.bottom[j]],prediction=p[i,0,self.bottom[j]],
                            signed_error=p[i,0,self.bottom[j]]-y[i,0,self.bottom[j]]))
            # All saved methods and levels, including intermediate nodes.
            for k in STRUCTURES:
                saved=self.load(self.a.analysis/m/SAVED[k]/'forecasts.npz'); ix=saved['node_indices']
                for method in ['Unreconciled','Bottom-Up','OLS','WLS','MinT-S']:
                    p=saved[method]
                    for local,j in enumerate(ix):
                        v=p[:,:,local]; yy=y[:,:,j]; mask=v<0
                        if mask.any():
                            negative_nodes.append(dict(model=m,structure=k,method=method,node=self.nodes[j],
                                level=self.levels[j],count=int(mask.sum()),minimum=float(v.min()),
                                negative_mass=float(-v[mask].sum()),abs_error_on_negative=float(np.abs(v-yy)[mask].sum())))
                    for level in STRUCTURES[k]:
                        li=np.flatnonzero(self.levels[ix]==level); v=p[:,:,li]; yy=y[:,:,ix[li]]; mask=v<0
                        negative.append(dict(model=m,structure=k,method=method,level=level,
                            negative_pct=100*mask.mean(),negative_count=int(mask.sum()),
                            minimum=float(v.min()),negative_mass=float(-v[mask].sum()),
                            negative_abs_error=float(np.abs(v-yy)[mask].sum()),
                            total_abs_error=float(np.abs(v-yy).sum())))
        pd.DataFrame(timepoints).to_csv(out/'target_error_balance.csv',index=False)
        pd.DataFrame(negative_nodes).to_csv(out/'negative_nodes.csv',index=False)
        frames={'cancellation':summary,'origin_cancellation':origins,'airport_bias':airports,
                'airport_threshold_sensitivity':thresholds,'negative_diagnostics':negative,'case_dates':cases}
        for name,rows in frames.items(): pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
        df=pd.DataFrame(airports)
        df.groupby(['model','structure','volume_group']).agg(airports=('airport','size'),
            median_wape=('wape_pct','median'),median_bias=('bias_pct','median')).to_csv(out/'volume_groups.csv')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(9,5))
        for m in MODELS:
            rows=[r for r in summary if r['model']==m]; ax.plot(list(STRUCTURES),[r['C_pp'] for r in rows],marker='o',label=m)
        ax.set(xlabel='Hierarchy',ylabel='Cancellation gap C (pp)'); ax.legend(fontsize=6,ncol=2)
        fig.tight_layout(); fig.savefig(out/'cancellation.png',dpi=180); plt.close(fig)
    def cases(self,out):
        rows=[]; corrections=[]
        for m in ['xgboost','ets_ana_weekly','lstm']:
            ids,cy,cp,_=self.calibration(m); z=self.base(m)
            for level in ['state','region']:
                for j in np.flatnonzero(self.levels==level):
                    members=self.bottom[self.s[j].astype(bool)]
                    direct=cp[:,:,j]-cy[:,:,j]
                    summed=cp[:,:,members].sum(2)-cy[:,:,j]
                    total=(cp[:,:,self.total]-cy[:,:,self.total]).reshape(-1)
                    def corr(a,b):
                        return float(np.corrcoef(a.ravel(),b.ravel())[0,1]) if a.std()>0 and b.std()>0 else None
                    rows.append(dict(model=m,level=level,node=self.nodes[j],
                        direct_wape=100*np.abs(direct).sum()/cy[:,:,j].sum(),
                        bottom_sum_wape=100*np.abs(summed).sum()/cy[:,:,j].sum(),
                        corr_direct_bottom_sum=corr(direct,summed),corr_direct_total=corr(direct,total)))
            for k in STRUCTURES:
                p=self.pred(m,k,z); b=z['base__Unreconciled']; y=z['actual']
                for j in np.r_[self.total,self.bottom]:
                    corrections.append(dict(model=m,structure=k,node=self.nodes[j],level=self.levels[j],
                        mean_adjustment=float((p-b)[:,:,j].mean()),mean_abs_adjustment=float(np.abs(p-b)[:,:,j].mean()),
                        error_gain_pp=float(100*(np.abs(b-y)[:,:,j].sum()-np.abs(p-y)[:,:,j].sum())/y[:,:,j].sum())))
        pd.DataFrame(rows).to_csv(out/'calibration_error_relations.csv',index=False)
        pd.DataFrame(corrections).to_csv(out/'test_adjustments.csv',index=False)
    def inference(self,out):
        gains=[]; den=None; reference=None
        for m in MODELS:
            z=self.base(m); y=z['actual']; p2=self.pred(m,'2',z); p4=self.pred(m,'4',z)
            if reference is None: reference=z['ids']; den=y[:,:,self.bottom].sum((1,2))
            if not np.array_equal(reference,z['ids']): raise ValueError('Shared bootstrap requires common origins')
            ga=(np.abs(p2-y)[:,:,self.bottom]-np.abs(p4-y)[:,:,self.bottom]).sum((1,2))
            gt=(np.abs(p2-y)[:,:,self.total]-np.abs(p4-y)[:,:,self.total]).sum((1,2))
            gains.append(gt-ga)
        rows=[]
        for block in [8,4,13]:
            point,lo,hi=joint_intervals(np.array(gains),den,block,self.a.bootstrap_reps,self.a.seed)
            for m,p,l,h in zip(MODELS,point,lo,hi):
                rows.append(dict(model=m,A_pp=p,simultaneous_low_pp=l,simultaneous_high_pp=h,
                    block_origins=block,role='primary' if block==8 else 'sensitivity',family_size=11,
                    replicates=self.a.bootstrap_reps,seed=self.a.seed))
        pd.DataFrame(rows).to_csv(out/'A_simultaneous_intervals.csv',index=False)
        write_json(out/'method.json',dict(method='centered non-studentized max absolute bootstrap error',
            confidence=.95,family='11 model A values, separately per block length',
            inference='approximate circular block bootstrap, fixed fitted forecasts and projections',
            A='(total WAPE2-total WAPE4)-(airport WAPE2-airport WAPE4)',
            scope='not a joint guarantee over all three block lengths; no Holm p-values inferred from intervals'))
    def worker(self,m):
        protocol=json.loads((self.a.source/'protocol.json').read_text())
        root=Path(protocol['model_sources'][m]) if 'model_sources' in protocol else self.a.source
        original=json.loads((root/'protocol.json').read_text())
        settings=original['settings'].copy(); settings['legacy_root']=self.a.legacy_root
        w=Experiment.__new__(Experiment); w.a=SimpleNamespace(**settings); w.dates=self.dates
        w.device=self.a.device; w.factory=None
        _,_,_,c=self.calibration(m); candidate=original['grid'][m][c]
        return w,candidate,root,c
    def forecast(self,m,values,ids,folder,reuse=None,node_indices=None):
        """Retain numbers, immediately discard large fitted objects after validation."""
        path=folder/'predictions.npz'; folder.mkdir(parents=True,exist_ok=True)
        if path.exists():
            z=self.load(path)
            if not np.array_equal(z['ids'],ids) or z['prediction'].shape!=(len(ids),28,values.shape[1]):
                raise ValueError('Additional forecast cache mismatch')
            if not np.isfinite(z['prediction']).all(): raise ValueError('Nonfinite prediction cache')
            if m not in STATISTICAL:
                from src.seed_results import validate_bundle
                worker,_,_,_=self.worker(m)
                validate_bundle(folder/'by_seed.npz',expected_seeds=worker.a.seeds)
            if (folder/'weights').exists(): shutil.rmtree(folder/'weights')
            return z['prediction']
        w,candidate,_,_=self.worker(m)
        model_folder=reuse or folder/'weights'
        if reuse is None and not self.a.allow_refit:
            raise RuntimeError(f'{m}: checkpoint unavailable. Explicit --allow-refit needed for limited reconstruction')
        fit=w.fit_level(m,candidate,values,pd.Timestamp('2021-12-31'),model_folder)
        if m in STATISTICAL:
            pred=w.predict_level(m,candidate,values,ids,model_folder,fit)
        else:
            if node_indices is None: raise ValueError('Seed node metadata required')
            pred=w.predict_level(m,candidate,values,ids,model_folder,fit,
                seed_cache=folder/'by_seed.npz',seed_nodes=self.nodes[node_indices],seed_levels=self.levels[node_indices])
        if not np.isfinite(pred).all(): raise ValueError('Nonfinite additional prediction')
        with (folder/'predictions.tmp').open('wb') as f: np.savez_compressed(f,ids=ids,prediction=pred)
        (folder/'predictions.tmp').replace(path)
        if reuse is None: shutil.rmtree(model_folder)
        return pred
    def metrics(self,m,tag,cy,cp,z,base,s,out):
        rows=[]; audits=[]
        for k,include in STRUCTURES.items():
            stitched=np.empty_like(base[:,:,np.flatnonzero(np.isin(self.levels,include))])
            ix=np.flatnonzero(np.isin(self.levels,include)); sb=np.flatnonzero(self.levels[ix]=='airport')
            for label,lo,hi in ([('common-h1',0,1)] if 'h1' in tag else
                                [('1-7',0,7),('8-14',7,14),('15-21',14,21),('22-28',21,28)]):
                e=(cy-cp)[:,lo:hi,ix].reshape(-1,len(ix)); w,_,audit=shrink_covariance(e)
                p=mint_projection(s[ix],w); projerr=float(np.abs(p@s[ix]-s[ix]).max())
                if projerr>1e-6: raise ValueError('Projection does not preserve summing matrix')
                pred=base[:,:,ix]@p.T
                leads=slice(None) if 'h1' in tag else slice(lo,hi)
                stitched[:,leads]=pred[:,leads]
                for level in ['airport','europe']:
                    li=np.flatnonzero(self.levels[ix]==level); yy=z['actual'][:,leads,ix[li]]; pp=pred[:,leads,li]
                    rows.append(dict(model=m,condition=tag,structure=k,lead=label,level=level,
                        wape_pct=100*np.abs(yy-pp).sum()/yy.sum()))
                audits.append(dict(model=m,condition=tag,structure=k,lead=label,origins=len(cy),
                    error_rows=len(e),leads_per_origin=hi-lo,projection_error=projerr,
                    **{a:b for a,b in audit.items() if np.isscalar(b)}))
                np.savez_compressed(out/f'{m}_{tag}_{k}_{label}_matrix.npz',P=p,W=w,node_indices=ix)
            if 'h1' not in tag:
                for level in ['airport','europe']:
                    li=np.flatnonzero(self.levels[ix]==level); yy=z['actual'][:,:,ix[li]]
                    rows.append(dict(model=m,condition=tag,structure=k,lead='all',level=level,
                        wape_pct=100*np.abs(yy-stitched[:,:,li]).sum()/yy.sum()))
        return rows,audits
    def sensitivity(self,out):
        rows=[]; audits=[]
        for m in REPRESENTATIVES:
            print(f'sensitivity: {m}',flush=True); ids,cy,cp,c=self.calibration(m); z=self.base(m)
            for tag in ['weekly-h1','weekly-bands']:
                r,a=self.metrics(m,tag,cy,cp,z,z['base__Unreconciled'],self.s,out); rows+=r; audits+=a
                if tag=='weekly-h1':
                    for k,include in STRUCTURES.items():
                        mat=np.load(out/f'{m}_{tag}_{k}_common-h1_matrix.npz')
                        ix=mat['node_indices']; replay=z['base__Unreconciled'][:,:,ix]@mat['P'].T
                        saved=self.pred(m,k,z)[:,:,ix]
                        if not np.allclose(replay,saved,atol=1e-6,rtol=1e-10):
                            raise ValueError('Original MinT-S replay failed')
            if self.a.dense:
                # Same first/last target window as original weekly calibration.
                dense=np.arange(ids.min(),ids.max()+1); pred=np.empty((len(dense),28,len(self.nodes)))
                w,_,root,_=self.worker(m)
                for level in ['europe','region','state','airport']:
                    ix=np.flatnonzero(self.levels==level)
                    reuse=root/'models'/m/f'candidate_{c}'/'2021-12-31'/level
                    files=list(reuse.glob('*.joblib')) if m=='ets_ana_weekly' else list(reuse.glob('seed_*.joblib' if m=='xgboost' else 'seed_*.pt'))
                    needed=len(ix) if m=='ets_ana_weekly' else len(w.a.seeds)
                    reuse=reuse if len(files)==needed and (reuse/'fit.json').exists() else None
                    pred[:,:,ix]=self.forecast(m,self.raw()[:,ix],dense,self.a.output/'cache'/'dense'/m/level,reuse,node_indices=ix)
                dy=np.stack([self.raw()[i:i+28] for i in dense])
                for tag in ['daily-h1','daily-bands']:
                    r,a=self.metrics(m,tag,dy,pred,z,z['base__Unreconciled'],self.s,out); rows+=r; audits+=a
        pd.DataFrame(rows).to_csv(out/'sensitivity_metrics.csv',index=False)
        pd.DataFrame(audits).to_csv(out/'estimation_audit.csv',index=False)
        # Join band rows on their respective evaluation horizons; common-h1 uses all test leads.
        df=pd.DataFrame(rows); vals=[]
        for keys,g in df.groupby(['model','condition','lead','level']):
            lookup=g.set_index('structure')['wape_pct']; vals.append(dict(zip(['model','condition','lead','level'],keys),
                gain_2_minus_4_pp=float(lookup['2']-lookup['4'])))
        gd=pd.DataFrame(vals); gd.to_csv(out/'hierarchy_gains.csv',index=False)
        wide=gd.pivot(index=['model','condition','lead'],columns='level',values='gain_2_minus_4_pp')
        wide['A_pp']=wide['europe']-wide['airport']; wide.to_csv(out/'A_sensitivity.csv')
    def randomized(self,out):
        if not self.a.repetitions: raise ValueError('--repetitions must be fixed explicitly for random stage')
        rows=[]; audits=[]; started=time.monotonic()
        models=selected_random_models(getattr(self.a,'random_models',RANDOM_MODELS))
        print(f'[random] {self.a.repetitions} repetitions; models: {", ".join(models)}; device={self.a.device}',flush=True)
        for repeat in range(self.a.repetitions):
            repeat_started=time.monotonic()
            print(f'\n[repeat {repeat+1}/{self.a.repetitions}] START seed={self.a.seed+repeat}',flush=True)
            s,perm=random_summing(self.s,self.bottom,self.a.seed+repeat)
            write_json(out/f'mapping_{repeat:03}.json',dict(seed=self.a.seed+repeat,
                nodes=self.nodes.tolist(),summing_matrix=s.tolist(),column_permutation=perm.tolist()))
            values=self.raw()[:,self.bottom]@s.T
            past=values[(self.dates>='2016-01-01')&(self.dates<='2021-12-31')]
            group_rows=[]
            for j in np.flatnonzero(np.isin(self.levels,['state','region'])):
                group_rows.append(dict(node=self.nodes[j],level=self.levels[j],airports=int(s[j].sum()),
                    historical_mean=float(past[:,j].mean()),historical_std=float(past[:,j].std())))
            pd.DataFrame(group_rows).to_csv(out/f'group_properties_{repeat:03}.csv',index=False)
            for model_index,m in enumerate(models,1):
                model_started=time.monotonic()
                print(f'[repeat {repeat+1}/{self.a.repetitions}] model {model_index}/{len(models)}: {m} START',flush=True)
                ids,cy,cp,_=self.calibration(m); z=self.base(m)
                combined=np.r_[ids,z['ids']]; base=z['base__Unreconciled'].copy(); calib=cp.copy()
                for level in ['state','region']:
                    ix=np.flatnonzero(self.levels==level)
                    cache_root=getattr(self.a,'random_cache_from',None) or self.a.output
                    cache=cache_root/'cache'/'random'/f'{repeat:03}'/m/level
                    action='REUSE CACHE' if (cache/'predictions.npz').exists() else 'TRAIN / PREDICT'
                    print(f'[repeat {repeat+1}/{self.a.repetitions}] {m} / {level}: {action}',flush=True)
                    pred=self.forecast(m,values[:,ix],combined,cache,node_indices=ix)
                    print(f'[repeat {repeat+1}/{self.a.repetitions}] {m} / {level}: DONE',flush=True)
                    calib[:,:,ix]=pred[:len(ids)]; base[:,:,ix]=pred[len(ids):]
                dy=np.stack([values[i:i+28] for i in ids])
                # y intermediate changes; airport and total actuals remain fixed.
                rz={**z,'actual':np.stack([values[i:i+28] for i in z['ids']])}
                r,a=self.metrics(m,f'random{repeat:03}-h1',dy,calib,rz,base,s,out); rows+=r; audits+=a
                # Persist tables per completed model for inspection even if interrupted.
                pd.DataFrame(rows).to_csv(out/'random_metrics.csv',index=False)
                pd.DataFrame(audits).to_csv(out/'random_audit.csv',index=False)
                print(f'[repeat {repeat+1}/{self.a.repetitions}] {m} DONE in {duration(time.monotonic()-model_started)}',flush=True)
            elapsed=time.monotonic()-started
            remaining=elapsed/(repeat+1)*(self.a.repetitions-repeat-1)
            print(f'[repeat {repeat+1}/{self.a.repetitions}] DONE | repeat {duration(time.monotonic()-repeat_started)} | elapsed {duration(elapsed)} | ETA {duration(remaining)}',flush=True)
        actual=pd.read_csv(self.a.analysis/'level_metrics.csv')
        actual=actual[(actual.method=='MinT-S')&(actual.lead=='all')&actual.model.isin(models)&actual.level.isin(['airport','europe'])].copy()
        actual.to_csv(out/'actual_hierarchy_reference.csv',index=False)
        df=pd.DataFrame(rows); summary=[]
        for (m,k,l),g in df.groupby(['model','structure','level']):
            point=float(actual[(actual.model==m)&(actual.structure==SAVED[k])&(actual.level==l)].wape_pct.iloc[0])
            summary.append(dict(model=m,structure=k,level=l,actual_wape=point,random_mean=g.wape_pct.mean(),
                random_sd=float(g.wape_pct.std(ddof=1)) if len(g)>1 else 0.,
                fraction_random_wape_le_actual=float((g.wape_pct<=point).mean()),repetitions=len(g)))
        pd.DataFrame(summary).to_csv(out/'actual_vs_random.csv',index=False)
    def inventory(self,out):
        rows=[]
        for m in MODELS:
            z=self.base(m)
            protocol=json.loads((self.a.source/'protocol.json').read_text())
            origin=Path(protocol.get('model_sources',{}).get(m,str(self.a.source)))
            for category,pattern in [('checkpoints','models/'+m+'/**/*'),('predictions','base/'+m+'/**/*.npz')]:
                paths=[p for p in origin.glob(pattern) if p.is_file()]
                rows.append(dict(model=m,category=category,files=len(paths),bytes=sum(p.stat().st_size for p in paths)))
            rows.append(dict(model=m,category='test',files=1,bytes=(self.a.source/'test'/m/'forecasts.npz').stat().st_size))
        pd.DataFrame(rows).to_csv(out/'inventory.csv',index=False)
        write_json(out/'conditional_E8.json',dict(status='not_run',
            reason='Requires documented new-data availability and prior performance inspection history; no automatic new-period or operational experiment',
            current_data_last_date=str(self.dates[-1].date())))

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['inventory','postprocess','cases','inference','sensitivity','random','report'],required=True)
    p.add_argument('--source',type=Path,default=ROOT/'outputs/prospective_atm_selected_12_combined')
    p.add_argument('--analysis',type=Path,default=ROOT/'outputs/atm_structure_events_selected_12_v2')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/atm_feedback2_20261111')
    p.add_argument('--legacy-root',type=Path,default=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'))
    p.add_argument('--data-panel',type=Path); p.add_argument('--device',default='cpu')
    p.add_argument('--dense',action='store_true'); p.add_argument('--allow-refit',action='store_true')
    p.add_argument('--random-cache-from',type=Path,help='Resume using this original output directory shared numeric cache and partial weights; stage reports go to --output')
    p.add_argument('--random-models',nargs='+',default=RANDOM_MODELS.copy(),
                   help='Random stage only: remaining (6), all (11), or explicit model names; default is the original five')
    p.add_argument('--repetitions',type=int); p.add_argument('--seed',type=int,default=20261111)
    p.add_argument('--bootstrap-reps',type=int,default=4000); p.add_argument('--dry-run',action='store_true')
    return p

def main():
    a=parser().parse_args()
    a.random_models=selected_random_models(a.random_models)
    if a.bootstrap_reps<100 or (a.repetitions is not None and a.repetitions<1): raise ValueError('Invalid replicate count')
    if a.stage=='random' and a.repetitions is None: raise ValueError('Specify --repetitions before starting random experiments')
    if a.random_cache_from:
        if a.stage!='random': raise ValueError('--random-cache-from is only valid for random stage')
        previous=json.loads((a.random_cache_from/'random/protocol.json').read_text())
        settings=previous['settings']
        for key in ['source','analysis','legacy_root']:
            if Path(settings[key]).resolve()!=getattr(a,key).resolve(): raise ValueError(f'Shared cache {key} differs')
        for key in ['seed','repetitions','device']:
            if settings[key]!=getattr(a,key): raise ValueError(f'Shared cache {key} differs')
        allowed=previous.get('random_models',selected_random_models(settings.get('random_models',RANDOM_MODELS)))
        if set(a.random_models)-set(allowed): raise ValueError('Requested models are outside original cache protocol')
    config={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ['dry_run','stage']}
    if a.dry_run:
        print(json.dumps(dict(stage=a.stage,settings=config,experiment_executed=False),indent=2)); return
    a.output.mkdir(parents=True,exist_ok=True)
    import fcntl
    from contextlib import ExitStack
    with ExitStack() as locks:
        roots={a.output.resolve()}
        if a.random_cache_from: roots.add(a.random_cache_from.resolve())
        for root in sorted(roots):
            lock=locks.enter_context((root/'.run.lock').open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.stage=='report':
            lines=['# Feedback 2 execution status','', 'Only stages with completion.json are complete.','']
            for stage in ['inventory','postprocess','cases','inference','sensitivity','random']:
                dest=a.output/stage
                lines.append(f'## {stage}: '+('complete' if (dest/'completion.json').exists() else 'not complete'))
                lines.extend('- '+str(p.relative_to(a.output)) for p in sorted(dest.glob('*.csv')))
                lines.append('')
                for filename in ['cancellation.csv','A_simultaneous_intervals.csv','hierarchy_gains.csv','actual_vs_random.csv']:
                    path=dest/filename
                    if path.exists():
                        frame=pd.read_csv(path)
                        lines.extend([f'### {filename}', '', '```csv',frame.to_csv(index=False).strip(),'```',''])
            lines.extend(['E8 remains conditional; inventory/conditional_E8.json records availability status.',
                          'Random repetitions are descriptive Monte Carlo comparisons, not independent airport samples.'])
            (a.output/'README.md').write_text('\n'.join(lines)); print(a.output/'README.md'); return
        dest=a.output/a.stage; marker=dest/'completion.json'
        signature=dict(settings=config,script_sha256=sha(Path(__file__)))
        if a.stage=='random': signature['random_models']=a.random_models
        if marker.exists():
            previous=json.loads(marker.read_text())
            if previous['signature']!=signature: raise ValueError('Completed stage settings differ: use another --output')
            for path,digest in previous.get('artifact_sha256',{}).items():
                if not Path(path).exists() or sha(Path(path))!=digest: raise ValueError(f'Output missing or changed: {path}')
            for path,digest in previous['source_sha256'].items():
                if sha(Path(path))!=digest: raise ValueError(f'Changed source: {path}')
            print(f'Skip completed: {dest}'); return
        dest.mkdir(exist_ok=True)
        snapshot=dest/'protocol.json'
        if snapshot.exists() and json.loads(snapshot.read_text())!=signature:
            raise ValueError('Stage settings changed: use a new output directory')
        write_json(snapshot,signature)
        start=time.monotonic(); runner=Followup(a); getattr(runner,a.stage if a.stage!='random' else 'randomized')(dest)
        for path,digest in runner.sources.items():
            if sha(Path(path))!=digest: raise ValueError(f'Source changed during execution: {path}')
        write_json(marker,dict(status='complete',signature=signature,source_sha256=runner.sources,
            elapsed_seconds=time.monotonic()-start,source_modified=False,
            artifact_sha256={str(p.resolve()):sha(p) for p in dest.iterdir() if p.is_file() and p.name!='completion.json'},
            note='Exploratory follow-up on previously inspected test; no manuscript edits'))
        print(f'Completed: {dest}',flush=True)
if __name__=='__main__': main()
