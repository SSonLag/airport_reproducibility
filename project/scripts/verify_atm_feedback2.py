#!/usr/bin/env python3
"""Read-only independent numerical audit; never imports the experiment runner or fits models."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
MODELS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer']
RANDOM=['ets_ana_weekly','xgboost','lstm','linear','nlinear']
STRUCTURES={'2':['europe','airport'],'3-state':['europe','state','airport'],
            '3-region':['europe','region','airport'],'4':['europe','region','state','airport']}
SAVED=dict(zip(STRUCTURES,['2_airport_europe','3_airport_state_europe','3_airport_region_europe','4_full']))

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def covariance(e):
    """Independent moment-based diagonal-target shrinkage implementation."""
    n,k=e.shape; z=e-np.mean(e,axis=0); c=np.einsum('ni,nj->ij',z,z)/n
    variance=np.diag(c).copy(); floor=max(variance.max()*1e-10,1e-10)
    safe=np.maximum(variance,floor); u=z/np.sqrt(safe)
    second=u.T@u/n
    fourth=np.zeros((k,k))
    for row in u:
        cross=np.outer(row,row); fourth+=cross*cross/n
    numerator=(fourth-second*second)/(n-1); np.fill_diagonal(numerator,0)
    off=second.copy(); np.fill_diagonal(off,0)
    denominator=(off*off).sum()
    shrink=float(np.clip(numerator.sum()/denominator,0,1)) if denominator>0 else 1.
    np.fill_diagonal(c,safe)
    w=(1-shrink)*c+shrink*np.diag(safe)
    jitter=max(0.,float(floor-np.linalg.eigvalsh(w)[0])); w+=np.eye(k)*jitter
    return w,dict(shrinkage_intensity=shrink,variance_floor=floor,floored_nodes=int((variance<floor).sum()),
                  jitter=jitter,condition_number=float(np.linalg.cond(w)),samples=n)

def projection(s,w):
    # Whitened least squares via QR, rather than producer's normal-equation solve.
    chol=np.linalg.cholesky(w)
    a=np.linalg.solve(chol,s)
    q,r=np.linalg.qr(a,mode='reduced')
    return s@np.linalg.solve(r,q.T@np.linalg.solve(chol,np.eye(len(w))))

class Audit:
    def __init__(self,a):
        self.a=a; self.inputs={}; self.checks=[]; self.maxima={}; self.warnings=[]; self.findings=[]
        hz=self.npz(a.source/'hierarchy.npz')
        self.s=hz['summing_matrix']; self.bottom=hz['bottom_indices']; self.nodes=hz['nodes']
        self.levels=hz['levels']; self.dates=pd.DatetimeIndex(hz['dates']); self.total=np.flatnonzero(self.levels=='europe')
        from src.module.common import configure,legacy
        configure(a.legacy_root); sup=legacy('supplement')
        h=sup.load_original_hierarchy(SimpleNamespace(raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,
            reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES))
        self.values=np.asarray(h['all_values'],float)
        self.equal('raw_dates',pd.DatetimeIndex(h['dates']).values,self.dates.values)
        original=self.readjson(a.source/'protocol.json')
        raw_hash=hashlib.sha256(self.values.tobytes()+self.dates.values.tobytes()+self.s.tobytes()+
            self.nodes.tobytes()+self.levels.tobytes()).hexdigest()
        self.check('raw_protocol_hash',raw_hash==original['data_sha256'])
        self.close('raw_coherence',self.values,self.values[:,self.bottom]@self.s.T,atol=.05)
        self.data={}; self.gains=[]; self.den=None; self.ids=None
    def track(self,p):
        p=Path(p).resolve()
        if str(p) not in self.inputs: self.inputs[str(p)]=digest(p)
        return p
    def npz(self,p):
        with np.load(self.track(p),allow_pickle=False) as z: return {k:z[k].copy() for k in z.files}
    def csv(self,p): return pd.read_csv(self.track(p))
    def readjson(self,p): return json.loads(self.track(p).read_text())
    def check(self,name,condition,detail=''):
        self.checks.append(dict(check=name,passed=bool(condition),detail=detail))
    def equal(self,name,a,b): self.check(name,np.array_equal(a,b))
    def close(self,name,a,b,atol=1e-8,rtol=1e-9):
        a,b=np.asarray(a),np.asarray(b)
        if a.shape!=b.shape: self.check(name,False,f'shape {a.shape} != {b.shape}'); return
        diff=float(np.max(np.abs(a-b))) if a.size else 0.
        self.maxima[name.split(':')[0]]=max(diff,self.maxima.get(name.split(':')[0],0.))
        self.check(name,np.allclose(a,b,atol=atol,rtol=rtol,equal_nan=True),f'max_abs={diff:.12g}')
    def row(self,df,**keys):
        mask=np.ones(len(df),bool)
        for k,v in keys.items(): mask &= df[k].to_numpy()==v
        rows=df[mask]
        if len(rows)!=1: raise ValueError(f'Expected one row: {keys}; found {len(rows)}')
        return rows.iloc[0]
    def source_model(self,m):
        if m in self.data: return self.data[m]
        z=self.npz(self.a.source/'test'/m/'forecasts.npz')
        selection=self.readjson(self.a.source/'selection'/m/'selection.json')
        c=self.npz(self.a.source/'base'/m/f"candidate_{selection['candidate_index']}"/'calibration.npz')
        cy=np.stack([self.values[i:i+28] for i in c['ids']])
        self.close('test_actual:'+m,z['actual'],np.stack([self.values[i:i+28] for i in z['ids']]),atol=.05,rtol=1e-6)
        self.check('calibration_period:'+m,bool((self.dates[c['ids']].year==2022).all() and (self.dates[c['ids']+27].year==2022).all()))
        self.check('time_order:'+m,self.dates[c['ids']+27].max()<self.dates[z['ids']].min())
        self.check('base_finite:'+m,np.isfinite(z['base__Unreconciled']).all())
        if self.ids is None: self.ids=z['ids']; self.den=z['actual'][:,:,self.bottom].sum((1,2))
        self.equal('common_test_origins:'+m,z['ids'],self.ids)
        self.close('common_denominator:'+m,z['actual'][:,:,self.bottom].sum((1,2)),self.den)
        self.data[m]=(z,c,cy); return z,c,cy
    def manifests(self):
        runs=[(self.a.post,['inventory','postprocess','cases','inference']),
              (self.a.dense,['sensitivity']),(self.a.random,['random'])]
        if getattr(self.a,'random_only',False): runs=[(self.a.random,['random'])]
        for root,stages in runs:
            for stage in stages:
                j=self.readjson(root/stage/'completion.json')
                self.check('completed:'+stage,j['status']=='complete')
                for category in ['source_sha256','artifact_sha256']:
                    for path,expected in j.get(category,{}).items():
                        p=Path(path)
                        self.check('recorded_'+category+':'+stage+':'+path,p.is_file() and digest(p)==expected)
                old=j['signature'].get('script_sha256')
                if old!=digest(ROOT/'scripts/run_atm_feedback2.py'):
                    self.warnings.append(f'{stage}: executed script hash differs from current runner; preserved historical snapshot, not evidence of changed numeric inputs.')
    def postprocess(self):
        out=self.a.post/'postprocess'
        table={name:self.csv(out/(name+'.csv')) for name in ['cancellation','origin_cancellation','target_error_balance',
            'airport_bias','airport_threshold_sensitivity','negative_diagnostics','negative_nodes','case_dates','volume_groups']}
        ref=self.values[(self.dates>='2016-01-01')&(self.dates<='2021-12-31')][:,self.bottom].mean(0)
        ordered=sorted(range(71),key=lambda j:(ref[j],j)); groups=np.empty(71,int)
        for rank,j in enumerate(ordered): groups[j]=min(rank*3//71,2)
        caseframes=[]; correctionframes=[]; gain_by_model=[]
        for m in MODELS:
            print('verify stored analyses:',m,flush=True)
            z,c,cy=self.source_model(m); y=z['actual']; preds={}; stat={}
            for k in STRUCTURES:
                saved=self.npz(self.a.analysis/m/SAVED[k]/'forecasts.npz'); ix=saved['node_indices']
                self.equal('structure_nodes:'+m+':'+k,ix,np.flatnonzero(np.isin(self.levels,STRUCTURES[k])))
                self.equal('structure_origins:'+m+':'+k,saved['ids'],z['ids'])
                bi=np.flatnonzero(self.levels[ix]=='airport'); ti=np.flatnonzero(self.levels[ix]=='europe')
                p=saved['MinT-S']; preds[k]=p; pa=p[:,:,bi]; ya=y[:,:,self.bottom]
                self.close('saved_base:'+m+':'+k,saved['Unreconciled'],z['base__Unreconciled'][:,:,ix])
                self.close('coherence:'+m+':'+k,p,pa@self.s[ix].T,atol=1e-5)
                e=pa-ya; absairport=np.abs(e).sum((1,2)); abstotal=np.abs(p[:,:,ti]-y[:,:,self.total]).sum((1,2))
                airport=100*absairport.sum()/ya.sum(); total=100*abstotal.sum()/ya.sum(); stat[k]=(airport,total)
                row=self.row(table['cancellation'],model=m,structure=k)
                self.close('cancellation:'+m+':'+k,[row.airport_wape,row.total_wape,row.C_pp],[airport,total,airport-total])
                points=table['target_error_balance']; points=points[(points.model==m)&(points.structure==k)].sort_values(['origin_id','lead'])
                self.equal('target_count:'+m+':'+k,np.array([len(points)]),np.array([len(z['ids'])*28]))
                self.equal('target_origin_ids:'+m+':'+k,points.origin_id.to_numpy(),np.repeat(z['ids'],28))
                self.equal('target_leads:'+m+':'+k,points.lead.to_numpy(),np.tile(np.arange(1,29),len(z['ids'])))
                for col,val in [('positive_error',np.maximum(e,0).sum(2)),('negative_error',np.maximum(-e,0).sum(2)),
                                ('absolute_error',np.abs(e).sum(2)),('aggregate_abs_error',np.abs(e.sum(2)))]:
                    self.close('target_'+col+':'+m+':'+k,points[col].to_numpy(),val.ravel(),atol=1e-7)
                origin=table['origin_cancellation']; origin=origin[(origin.model==m)&(origin.structure==k)].sort_values('origin_id')
                self.close('origin_cancelled:'+m+':'+k,origin.cancelled_absolute_error.to_numpy(),
                    (np.abs(e).sum(2)-np.abs(e.sum(2))).sum(1),atol=1e-7)
                airportrows=table['airport_bias']; airportrows=airportrows[(airportrows.model==m)&(airportrows.structure==k)].set_index('airport').loc[self.nodes[self.bottom]]
                self.close('airport_wape:'+m+':'+k,airportrows.wape_pct.to_numpy(),100*np.abs(e).sum((0,1))/ya.sum((0,1)))
                self.close('airport_bias:'+m+':'+k,airportrows.bias_pct.to_numpy(),100*e.sum((0,1))/ya.sum((0,1)))
                self.close('airport_adjustment:'+m+':'+k,airportrows.mean_adjustment.to_numpy(),(pa-z['base__Unreconciled'][:,:,self.bottom]).mean((0,1)))
                self.equal('volume_membership:'+m+':'+k,airportrows.volume_group.to_numpy(),groups)
                self.close('volume_history:'+m+':'+k,airportrows.historical_mean.to_numpy(),ref)
                for g in range(3):
                    row=self.row(table['volume_groups'],model=m,structure=k,volume_group=g); subset=airportrows[airportrows.volume_group==g]
                    self.close('volume_summary:'+m+':'+k+':'+str(g),[row.airports,row.median_wape,row.median_bias],
                        [len(subset),subset.wape_pct.median(),subset.bias_pct.median()])
                if k!='2':
                    b2=np.flatnonzero(self.levels[np.flatnonzero(np.isin(self.levels,STRUCTURES['2']))]=='airport')
                    delta=100*(np.abs(preds['2'][:,:,b2]-ya).sum((0,1))-np.abs(e).sum((0,1)))/ya.sum((0,1))
                    for tau in [1e-8,.01,.05,.1]:
                        subset=table['airport_threshold_sensitivity']; row=subset[(subset.model==m)&(subset.structure==k)&np.isclose(subset.tau_pp,tau,atol=0,rtol=1e-12)].iloc[0]
                        counts=[(delta>tau).sum(),(delta< -tau).sum(),(np.abs(delta)<=tau).sum()]
                        self.close('threshold:'+m+':'+k+':'+str(tau),
                            [row.improved,row.worsened,row.near_equal,row.improved_pct,row.worsened_pct,row.near_equal_pct],counts+list(np.array(counts)*100/71))
                for method in ['Unreconciled','Bottom-Up','OLS','WLS','MinT-S']:
                    q=saved[method]
                    if method!='Unreconciled': self.close('method_coherence:'+m+':'+k+':'+method,q,q[:,:,bi]@self.s[ix].T,atol=1e-5)
                    for level in STRUCTURES[k]:
                        li=np.flatnonzero(self.levels[ix]==level); v=q[:,:,li]; yy=y[:,:,ix[li]]; mask=v<0
                        row=self.row(table['negative_diagnostics'],model=m,structure=k,method=method,level=level)
                        self.close('negative:'+m+':'+k+':'+method+':'+level,
                            [row.negative_pct,row.negative_count,row.minimum,row.negative_mass,row.negative_abs_error,row.total_abs_error],
                            [100*mask.mean(),mask.sum(),v.min(),-v[mask].sum(),np.abs(v-yy)[mask].sum(),np.abs(v-yy).sum()],atol=1e-7)
                    negtable=table['negative_nodes']; negtable=negtable[(negtable.model==m)&(negtable.structure==k)&(negtable.method==method)]
                    self.check('negative_node_set:'+m+':'+k+':'+method,
                        set(negtable.node)==set(self.nodes[ix][(q<0).any((0,1))]))
                    for local in np.flatnonzero((q<0).any((0,1))):
                        v=q[:,:,local]; mask=v<0; yy=y[:,:,ix[local]]
                        row=self.row(negtable,node=self.nodes[ix[local]])
                        self.close('negative_node_values:'+m+':'+k+':'+method+':'+str(local),
                            [row['count'],row.minimum,row.negative_mass,row.abs_error_on_negative],
                            [mask.sum(),v.min(),-v[mask].sum(),np.abs(v-yy)[mask].sum()],atol=1e-7)

                if m in ['xgboost','ets_ana_weekly','lstm']:
                    for local in np.r_[ti,bi]:
                        j=ix[local]; correctionframes.append(dict(model=m,structure=k,node=self.nodes[j],level=self.levels[j],
                            mean_adjustment=(p[:,:,local]-z['base__Unreconciled'][:,:,j]).mean(),
                            mean_abs_adjustment=np.abs(p[:,:,local]-z['base__Unreconciled'][:,:,j]).mean(),
                            error_gain_pp=100*(np.abs(z['base__Unreconciled'][:,:,j]-y[:,:,j]).sum()-np.abs(p[:,:,local]-y[:,:,j]).sum())/y[:,:,j].sum()))
                selected=np.rint(np.array([.25,.5,.75])*(len(z['ids'])-1)).astype(int)
                cases=table['case_dates']; cases=cases[(cases.model==m)&(cases.structure==k)]
                self.equal('case_origins:'+m+':'+k,np.sort(cases.origin_id.unique()),z['ids'][selected])
                self.close('case_predictions:'+m+':'+k,cases.prediction.to_numpy(),pa[selected,0].ravel())
            a=(stat['2'][1]-stat['4'][1])-(stat['2'][0]-stat['4'][0])
            self.close('A_identity:'+m,a,(stat['4'][0]-stat['4'][1])-(stat['2'][0]-stat['2'][1]))
            p2=preds['2']; ix2=np.flatnonzero(np.isin(self.levels,STRUCTURES['2'])); b2=np.flatnonzero(self.levels[ix2]=='airport'); t2=np.flatnonzero(self.levels[ix2]=='europe')
            ix4=np.arange(len(self.nodes)); p4=preds['4']
            gain_by_model.append((np.abs(p2[:,:,t2]-y[:,:,self.total]).sum((1,2))-np.abs(p4[:,:,self.total]-y[:,:,self.total]).sum((1,2)))-
                (np.abs(p2[:,:,b2]-y[:,:,self.bottom]).sum((1,2))-np.abs(p4[:,:,self.bottom]-y[:,:,self.bottom]).sum((1,2))))
            if m in ['xgboost','ets_ana_weekly','lstm']:
                for j in np.flatnonzero(np.isin(self.levels,['state','region'])):
                    members=self.bottom[self.s[j].astype(bool)]; direct=c['prediction'][:,:,j]-cy[:,:,j]
                    summed=c['prediction'][:,:,members].sum(2)-cy[:,:,j]; total=c['prediction'][:,:,self.total]-cy[:,:,self.total]
                    caseframes.append(dict(model=m,level=self.levels[j],node=self.nodes[j],
                        direct_wape=100*np.abs(direct).sum()/cy[:,:,j].sum(),bottom_sum_wape=100*np.abs(summed).sum()/cy[:,:,j].sum(),
                        corr_direct_bottom_sum=np.corrcoef(direct.ravel(),summed.ravel())[0,1],
                        corr_direct_total=np.corrcoef(direct.ravel(),total.ravel())[0,1]))
        self.gains=np.asarray(gain_by_model)
        self.compare_frame('case_relations',self.csv(self.a.post/'cases/calibration_error_relations.csv'),pd.DataFrame(caseframes),['model','level','node'])
        self.compare_frame('case_adjustments',self.csv(self.a.post/'cases/test_adjustments.csv'),pd.DataFrame(correctionframes),['model','structure','node','level'])
    def compare_frame(self,name,actual,expected,keys):
        a=actual.set_index(keys).sort_index(); e=expected.set_index(keys).sort_index()
        self.check(name+'_row_keys',a.index.equals(e.index))
        if a.index.equals(e.index):
            for col in e.columns:
                if pd.api.types.is_numeric_dtype(e[col]): self.close(name+':'+col,a[col].to_numpy(),e[col].to_numpy(),atol=1e-7)
    def inference(self):
        saved=self.csv(self.a.post/'inference/A_simultaneous_intervals.csv')
        config=self.readjson(self.a.post/'inference/completion.json')['signature']['settings']
        n=len(self.den); reps=config['bootstrap_reps']
        for block in [8,4,13]:
            rng=np.random.default_rng(config['seed']); draws=[]
            # Draw one replicate at a time and use bincount weights, not advanced indexing.
            for _ in range(reps):
                starts=rng.integers(0,n,size=int(np.ceil(n/block)))
                sample=np.concatenate([(start+np.arange(block))%n for start in starts])[:n]
                weights=np.bincount(sample,minlength=n)
                draws.append(100*(self.gains@weights)/(self.den@weights))
            point=100*self.gains.sum(1)/self.den.sum()
            critical=np.quantile(np.max(np.abs(np.array(draws)-point),axis=1),.95)
            subset=saved[saved.block_origins==block].set_index('model').loc[MODELS]
            self.close('joint_A:'+str(block),subset.A_pp.to_numpy(),point)
            self.close('joint_CI_low:'+str(block),subset.simultaneous_low_pp.to_numpy(),point-critical)
            self.close('joint_CI_high:'+str(block),subset.simultaneous_high_pp.to_numpy(),point+critical)
    def seed_cache(self,folder,ids,values,ix):
        z=self.npz(folder/'predictions.npz'); self.equal('cache_origins:'+str(folder),z['ids'],ids)
        self.check('cache_finite:'+str(folder),np.isfinite(z['prediction']).all())
        seedpath=folder/'by_seed.npz'
        if seedpath.exists():
            seed=self.npz(seedpath); self.equal('seed_origins:'+str(folder),seed['ids'],ids)
            self.equal('seed_names:'+str(folder),seed['nodes'],self.nodes[ix])
            self.equal('seed_ids:'+str(folder),seed['seeds'],np.array([2021,2022,2023]))
            self.close('seed_ensemble:'+str(folder),seed['prediction_by_seed'].mean(0),z['prediction'])
            self.close('seed_actuals:'+str(folder),seed['actual'],np.stack([values[i:i+28,ix] for i in ids]))
            metrics=self.csv(folder/'by_seed.metrics.csv'); summaries=self.csv(folder/'by_seed.summary.csv')
            for level in np.unique(self.levels[ix]):
                li=np.flatnonzero(self.levels[ix]==level)
                for label,lo,hi in [('all',0,28),('1-7',0,7),('8-14',7,14),('15-21',14,21),('22-28',21,28)]:
                    y=seed['actual'][:,lo:hi,li]; values_w=[]
                    for i,seed_id in enumerate(seed['seeds']):
                        pred=seed['prediction_by_seed'][i][:,lo:hi,li]
                        err=np.abs(y-pred); val=100*err.sum()/np.abs(y).sum(); values_w.append(val)
                        row=self.row(metrics,level=level,lead=label,seed=str(seed_id))
                        self.close('seed_metrics:'+str(folder)+':'+label+':'+str(seed_id),[row.wape_pct,row.mae],[val,err.mean()])
                    summary=self.row(summaries,level=level,lead=label)
                    self.close('seed_summary:'+str(folder)+':'+label,[summary.seed_wape_mean_pct,summary.seed_wape_std_pp],[np.mean(values_w),np.std(values_w,ddof=1)])
        else: self.check('seed_cache_required:'+str(folder),folder.parent.name in {'ets_ana_weekly','sarima_auto_weekly','arima'})
        return z['prediction']
    def verify_matrices(self,m,tag,s,cy,cp,z,base,out):
        result=[]; auditrows=[]
        for k,levels in STRUCTURES.items():
            ix=np.flatnonzero(np.isin(self.levels,levels)); ss=s[ix]; stitched=np.empty_like(base[:,:,ix])
            bands=[('common-h1',0,1)] if tag.endswith('h1') else [('1-7',0,7),('8-14',7,14),('15-21',14,21),('22-28',21,28)]
            for label,lo,hi in bands:
                saved=self.npz(out/f'{m}_{tag}_{k}_{label}_matrix.npz'); self.equal('matrix_nodes:'+m+':'+tag+':'+k,ix,saved['node_indices'])
                errors=np.concatenate([(cy-cp)[i,lo:hi][:,ix] for i in range(len(cy))],axis=0)
                w,diag=covariance(errors); p=projection(ss,w)
                context=m+':'+tag+':'+k+':'+label
                self.close('covariance:'+context,w,saved['W'],atol=1e-6,rtol=1e-9)
                self.close('projection:'+context,p,saved['P'],atol=1e-7,rtol=1e-8)
                self.close('projection_identity:'+context,p@ss,ss,atol=1e-6)
                pred=base[:,:,ix]@p.T; bi=np.flatnonzero(self.levels[ix]=='airport')
                self.close('replayed_coherence:'+context,pred,pred[:,:,bi]@ss.T,atol=1e-5)
                sl=slice(None) if tag.endswith('h1') else slice(lo,hi); stitched[:,sl]=pred[:,sl]
                for level in ['airport','europe']:
                    li=np.flatnonzero(self.levels[ix]==level); y=z['actual'][:,sl,ix[li]]
                    result.append(dict(model=m,condition=tag,structure=k,lead=label,level=level,wape_pct=100*np.abs(pred[:,sl,li]-y).sum()/y.sum()))
                auditrows.append(dict(model=m,condition=tag,structure=k,lead=label,origins=len(cy),error_rows=len(errors),leads_per_origin=hi-lo,**diag))
            if not tag.endswith('h1'):
                for level in ['airport','europe']:
                    li=np.flatnonzero(self.levels[ix]==level); y=z['actual'][:,:,ix[li]]
                    result.append(dict(model=m,condition=tag,structure=k,lead='all',level=level,wape_pct=100*np.abs(stitched[:,:,li]-y).sum()/y.sum()))
        return result,auditrows
    def sensitivity(self):
        rows=[]; audits=[]; out=self.a.dense/'sensitivity'
        for m in ['ets_ana_weekly','xgboost','linear']:
            print('verify sensitivity:',m,flush=True); z,c,cy=self.source_model(m)
            dense=np.arange(c['ids'].min(),c['ids'].max()+1); pred=np.empty((len(dense),28,103))
            self.check('daily_calendar:'+m,(self.dates[dense].year==2022).all() and (self.dates[dense+27].year==2022).all())
            for level in ['europe','region','state','airport']:
                ix=np.flatnonzero(self.levels==level)
                pred[:,:,ix]=self.seed_cache(self.a.dense/'cache/dense'/m/level,dense,self.values,ix)
            overlap=pred[c['ids']-dense[0]]-c['prediction']
            self.maxima['daily_weekly_forecast_overlap:'+m]=float(np.max(np.abs(overlap)))
            for tag,actual,forecast in [('weekly-h1',cy,c['prediction']),('weekly-bands',cy,c['prediction']),
                                        ('daily-h1',np.stack([self.values[i:i+28] for i in dense]),pred),
                                        ('daily-bands',np.stack([self.values[i:i+28] for i in dense]),pred)]:
                r,a=self.verify_matrices(m,tag,self.s,actual,forecast,z,z['base__Unreconciled'],out); rows+=r; audits+=a
        self.compare_frame('sensitivity_metrics',self.csv(out/'sensitivity_metrics.csv'),pd.DataFrame(rows),['model','condition','structure','lead','level'])
        expected=pd.DataFrame(audits); saved=self.csv(out/'estimation_audit.csv')
        self.compare_frame('sensitivity_audit',saved,expected,['model','condition','structure','lead'])
        frame=pd.DataFrame(rows); gain=[]
        for keys,g in frame.groupby(['model','condition','lead','level']):
            v=g.set_index('structure').wape_pct; gain.append(dict(zip(['model','condition','lead','level'],keys),gain_2_minus_4_pp=v['2']-v['4']))
        self.compare_frame('sensitivity_gains',self.csv(out/'hierarchy_gains.csv'),pd.DataFrame(gain),['model','condition','lead','level'])
        wide=pd.DataFrame(gain).pivot(index=['model','condition','lead'],columns='level',values='gain_2_minus_4_pp'); wide['A_pp']=wide.europe-wide.airport
        self.compare_frame('sensitivity_A',self.csv(out/'A_sensitivity.csv'),wide.reset_index(),['model','condition','lead'])
    def randomized(self):
        out=self.a.random/'random'; metrics=[]; audits=[]
        config=self.readjson(out/'completion.json')['signature']['settings']
        cache_root=Path(config.get('random_cache_from') or self.a.random)
        self.check('requested_random_models',set(RANDOM)==set(self.readjson(out/'completion.json')['signature']['random_models']))
        for repeat in range(30):
            print(f'verify random {repeat+1}/30',flush=True)
            mapping=self.readjson(out/f'mapping_{repeat:03}.json'); s=np.asarray(mapping['summing_matrix']); perm=np.asarray(mapping['column_permutation'])
            self.equal('mapping_seed:'+str(repeat),np.array(mapping['seed']),np.array(20261111+repeat))
            self.equal('mapping_permutation:'+str(repeat),perm,np.random.default_rng(20261111+repeat).permutation(71))
            self.equal('mapping_nodes:'+str(repeat),np.asarray(mapping['nodes']),self.nodes)
            self.equal('group_sizes:'+str(repeat),s.sum(1),self.s.sum(1))
            self.equal('bottom_identity:'+str(repeat),s[self.bottom],np.eye(71))
            mid=np.flatnonzero(np.isin(self.levels,['state','region']))
            self.equal('mapped_intermediates:'+str(repeat),s[mid],self.s[mid][:,perm])
            for region in np.flatnonzero(self.levels=='region'):
                states=[j for j in np.flatnonzero(self.levels=='state') if np.all(self.s[j]<=self.s[region])]
                self.equal('state_region_nested:'+str(repeat)+':'+str(region),s[states].sum(0),s[region])
            values=self.values[:,self.bottom]@s.T
            self.close('random_bottom_actuals:'+str(repeat),values[:,self.bottom],self.values[:,self.bottom])
            self.close('random_total_actuals:'+str(repeat),values[:,self.total],self.values[:,self.total])
            past=values[(self.dates>='2016-01-01')&(self.dates<='2021-12-31')]
            group=self.csv(out/f'group_properties_{repeat:03}.csv').set_index('node').loc[self.nodes[mid]]
            self.close('random_group_properties:'+str(repeat),group[['airports','historical_mean','historical_std']].to_numpy(),
                np.column_stack([s[mid].sum(1),past[:,mid].mean(0),past[:,mid].std(0)]))
            for m in RANDOM:
                z,c,cy=self.source_model(m); cp=c['prediction'].copy(); base=z['base__Unreconciled'].copy(); ids=np.r_[c['ids'],z['ids']]
                for level in ['state','region']:
                    ix=np.flatnonzero(self.levels==level)
                    pred=self.seed_cache(cache_root/'cache/random'/f'{repeat:03}'/m/level,ids,values,ix)
                    cp[:,:,ix]=pred[:len(c['ids'])]; base[:,:,ix]=pred[len(c['ids']):]
                self.equal('random_airport_base:'+m+':'+str(repeat),base[:,:,self.bottom],z['base__Unreconciled'][:,:,self.bottom])
                self.equal('random_total_base:'+m+':'+str(repeat),base[:,:,self.total],z['base__Unreconciled'][:,:,self.total])
                rz={**z,'actual':np.stack([values[i:i+28] for i in z['ids']])}; dy=np.stack([values[i:i+28] for i in c['ids']])
                r,a=self.verify_matrices(m,f'random{repeat:03}-h1',s,dy,cp,rz,base,out); metrics+=r; audits+=a
        expected=pd.DataFrame(metrics)
        self.compare_frame('random_metrics',self.csv(out/'random_metrics.csv'),expected,['model','condition','structure','lead','level'])
        self.compare_frame('random_audit',self.csv(out/'random_audit.csv'),pd.DataFrame(audits),['model','condition','structure','lead'])
        actual=self.csv(self.a.analysis/'level_metrics.csv'); actual=actual[(actual.method=='MinT-S')&(actual.lead=='all')&actual.model.isin(RANDOM)&actual.level.isin(['airport','europe'])]
        self.compare_frame('actual_reference',self.csv(out/'actual_hierarchy_reference.csv'),actual,['model','structure','method','level','lead'])
        summary=[]
        for (m,k,l),g in expected.groupby(['model','structure','level']):
            point=float(self.row(actual,model=m,structure=SAVED[k],level=l).wape_pct)
            summary.append(dict(model=m,structure=k,level=l,actual_wape=point,random_mean=g.wape_pct.mean(),random_sd=g.wape_pct.std(ddof=1),
                fraction_random_wape_le_actual=(g.wape_pct<=point).mean(),repetitions=len(g)))
        saved_summary=self.csv(out/'actual_vs_random.csv'); reconstructed=pd.DataFrame(summary)
        fraction='fraction_random_wape_le_actual'
        self.compare_frame('actual_vs_random',saved_summary.drop(columns=[fraction]),reconstructed.drop(columns=[fraction]),['model','structure','level'])
        # Two-level forecasts are identical: ordering at machine precision is not a substantive rank.
        self.compare_frame('actual_vs_random_rank_expanded',saved_summary[saved_summary.structure!='2'],
            reconstructed[reconstructed.structure!='2'],['model','structure','level'])
        self.findings.append(dict(category='two_level_rank_numerical_ties',
            detail='2-level random hierarchy is unchanged. Its <= actual fraction may flip between 0 and 1 with floating-point arithmetic; do not interpret this column for 2-level rows.',
            saved_two_level_ranks=saved_summary[saved_summary.structure=='2'][['model','level',fraction]].to_dict('records')))

        # Two-level predictions must be identical across permutations; no random intermediate inputs enter them.
        d=expected[expected.structure=='2']
        for (m,l),g in d.groupby(['model','level']): self.close('random_2level_invariance:'+m+':'+l,g.wape_pct.to_numpy(),np.repeat(g.wape_pct.iloc[0],30))
    def finish(self,started,error=None):
        for path,expected in list(self.inputs.items()): self.check('unchanged_during_audit:'+path,digest(path)==expected)
        for m in ['ets_ana_weekly','xgboost','linear']:
            difference=self.maxima.get('daily_weekly_forecast_overlap:'+m,0.)
            if difference>1e-8:
                self.findings.append(dict(category='reconstructed_calibration_difference',model=m,
                    max_abs_movements=difference,
                    detail='Additional daily calibration has a small forecast difference at shared weekly origins; origin-density comparison also includes this reconstruction difference. No new training was performed during verification.'))
        failures=[r for r in self.checks if not r['passed']]
        report=dict(status=('passed_with_findings' if self.findings else 'passed') if not failures and error is None else 'failed',checks=len(self.checks),failures=failures,
            execution_error=error,elapsed_seconds=time.monotonic()-started,max_abs_differences=self.maxima,
            warnings=self.warnings,findings=self.findings,source_sha256=self.inputs,training_performed=False,source_outputs_modified=False,
            scope='Numerical and saved-provenance replay; no reconstruction of deleted model weights or statistical coverage guarantee')
        self.a.output.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(self.checks).to_csv(self.a.output/'checks.csv',index=False)
        (self.a.output/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        lines=['# 피드백2 실험 독립 검산','',f"상태: {report['status']}. 검사 {len(self.checks)}건, 불일치 {len(failures)}건.",'',
            '추가 학습·실험 산출물 수정·원고 수정은 수행하지 않았다.',
            '실험 실행 코드를 호출하지 않고 공분산은 모멘트식, 보정행렬은 whitening–QR로 독립 계산했다.',
            '전체 검사 목록과 수치 대조는 checks.csv를 참조한다. random-only 실행은 지정 모형의 무작위 실험만 검산하며 다른 실험을 다시 검산하지 않는다.',
            '', '## 주의 및 범위','',
            '저장된 예측과 보정 계산을 검증했으며, 삭제된 학습 가중치의 재학습 재현이나 추론 절차의 실제 coverage를 증명하지는 않는다.']
        lines+=['- '+v for v in self.warnings]
        lines+=['','## 일별·주별 calibration의 공통 원점 예측 차이','']
        for key,value in self.maxima.items():
            if key.startswith('daily_weekly_forecast_overlap:'): lines.append(f'- {key.split(":",1)[1]}: 최대 절대차 {value:.12g} movements')
        lines+=['','## 확인 사항','']
        for finding in self.findings:
            if finding['category']=='two_level_rank_numerical_ties':
                lines.append('- 2계층은 배치가 바뀌어도 동일한 예측이다. `fraction_random_wape_le_actual`의 0/1은 기계 정밀도 동률 비교에 좌우될 수 있어 2계층 행에서는 해석하지 않는다. 3-State·3-Region·4계층의 해당 비율은 독립 검산과 일치했다.')
            else:
                lines.append(f"- {finding['model']}: 추가 일별 calibration을 재구성한 예측과 기존 주별 예측의 공통 원점 최대차는 {finding['max_abs_movements']:.12g} movements. 원점 수만의 효과라고 엄밀히 단정할 때에는 이 차이를 함께 명시한다.")
        if failures: lines+=['','## 불일치','']+['- '+str(r) for r in failures]
        if error: lines+=['','실행 오류: '+error]
        (self.a.output/'verification.md').write_text('\n'.join(lines)+'\n')
        print(json.dumps({k:report[k] for k in ['status','checks','elapsed_seconds','execution_error']},ensure_ascii=False))
        return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'outputs/prospective_atm_selected_12_combined')
    p.add_argument('--analysis',type=Path,default=ROOT/'outputs/atm_structure_events_selected_12_v2')
    p.add_argument('--post',type=Path,default=ROOT/'outputs/atm_feedback2_20261111')
    p.add_argument('--dense',type=Path,default=ROOT/'outputs/atm_feedback2_dense_20261111')
    p.add_argument('--random',type=Path,default=ROOT/'outputs/atm_feedback2_random_5models_R30_20261111')
    p.add_argument('--legacy-root',type=Path,default=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'))
    p.add_argument('--output',type=Path,default=ROOT/'outputs/atm_feedback2_verification_20261112')
    p.add_argument('--random-only',action='store_true')
    p.add_argument('--random-models',nargs='+',choices=MODELS,default=RANDOM.copy())
    a=p.parse_args()
    global_random=globals(); global_random['RANDOM']=a.random_models
    start=time.monotonic(); audit=Audit(a); error=None
    try:
        audit.manifests()
        if not a.random_only:
            audit.postprocess(); audit.inference(); audit.sensitivity()
        audit.randomized()
    except Exception as exc:
        import traceback
        traceback.print_exc(); error=repr(exc)
    report=audit.finish(start,error)
    if report['status']=='failed': raise SystemExit(1)
if __name__=='__main__': main()
