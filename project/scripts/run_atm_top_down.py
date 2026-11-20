#!/usr/bin/env python3
"""Fixed historical-proportion TD using saved Test forecasts; no model fitting."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from contextlib import ExitStack
from datetime import datetime,timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
MODELS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm',
        'linear','nlinear','dlinear','olinear','timemixer']
LEADS=[('all',0,28),('1-7',0,7),('8-14',7,14),('15-21',14,21),('22-28',21,28)]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def proportions(bottom,dates):
    dates=pd.DatetimeIndex(dates)
    mask=(dates>='2016-01-01')&(dates<='2021-12-31')
    expected=pd.date_range('2016-01-01','2021-12-31')
    if not np.array_equal(dates[mask].to_numpy(),expected.to_numpy()):
        raise ValueError('Complete 2016-2021 reference history is required')
    ref=np.asarray(bottom[mask],dtype=float)
    if not np.isfinite(ref).all() or (ref<0).any():
        raise ValueError('Invalid historical movements')
    totals=ref.sum(0)
    if totals.sum()<=0:raise ValueError('Reference total must be positive')
    return totals/totals.sum(),totals


def top_down(europe,shares):
    """Europe may have origin/lead axes, or seed/origin/lead axes."""
    europe=np.asarray(europe,dtype=float)
    shares=np.asarray(shares,dtype=float)
    if (shares.ndim!=1 or not np.isfinite(shares).all() or (shares<0).any()
            or not np.isclose(shares.sum(),1.,atol=1e-12,rtol=0)
            or not np.isfinite(europe).all()):
        raise ValueError('Invalid TD inputs')
    airport=europe[...,None]*shares
    if not np.allclose(airport.sum(-1),europe,atol=1e-8,rtol=1e-12):
        raise ValueError('TD coherence failed')
    return np.concatenate([europe[...,None],airport],axis=-1)


def metric(y,p):
    e=p-y;den=np.abs(y).sum()
    if den<=0:raise ValueError('WAPE requires positive observed total')
    return {'wape_pct':float(100*np.abs(e).sum()/den),'mae':float(np.abs(e).mean()),
        'rmse':float(np.sqrt(np.square(e).mean())),
        'under_pct':float(100*np.maximum(-e,0).sum()/den),
        'over_pct':float(100*np.maximum(e,0).sum()/den),
        'negative_rate':float((p<0).mean())}


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir',type=Path,default=ROOT/'outputs/prospective_atm_selected_12_combined')
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/atm_top_down_selected_11_v1')
    p.add_argument('--models',nargs='+',default=MODELS,help='all (11), or explicit names')
    p.add_argument('--legacy-root',type=Path,default=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'))
    p.add_argument('--data-panel',type=Path,help='Portable raw hierarchy NPZ with values/dates/nodes/levels/summing_matrix')
    p.add_argument('--dry-run',action='store_true',help='Print plan only; create no outputs')
    a=p.parse_args(argv)
    if a.models==['all']:a.models=list(MODELS)
    if not a.models or len(a.models)!=len(set(a.models)) or set(a.models)-set(MODELS):
        p.error('Use unique names from the 11 non-naive comparison models')
    a.source_dir=a.source_dir.resolve();a.output_dir=a.output_dir.resolve()
    if a.source_dir==a.output_dir or a.output_dir.is_relative_to(a.source_dir):
        p.error('Output must be separate from the source results')
    return a


def execute(a):
    src=a.source_dir;out=a.output_dir
    if out.exists():raise FileExistsError(f'Output exists; use a new --output-dir: {out}')
    protocol=json.loads((src/'protocol.json').read_text())
    completion=json.loads((src/'completion.json').read_text())
    if completion.get('status')!='complete':raise ValueError('Source forecast run is incomplete')
    source_roots={Path(protocol.get('model_sources',{}).get(m,str(src))) for m in a.models}
    with ExitStack() as locks:
        for r in sorted(source_roots):
            if (r/'.run.lock').exists():
                f=locks.enter_context((r/'.run.lock').open('r'))
                try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
                except BlockingIOError as e:raise RuntimeError(f'Source experiment active: {r}') from e
        if a.data_panel:
            with np.load(a.data_panel) as panel:
                values=panel['values'].astype(float);dates=pd.DatetimeIndex(panel['dates'])
                raw_s=panel['summing_matrix']
        else:
            from src.module.common import configure,legacy
            configure(a.legacy_root)
            sup=legacy('supplement')
            h=sup.load_original_hierarchy(SimpleNamespace(raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,
                reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES))
            values=np.asarray(h['all_values'],float);dates=pd.DatetimeIndex(h['dates']);raw_s=h['summing_matrix']
        with np.load(src/'hierarchy.npz') as hz:
            nodes,levels,s,bottom=(hz[k] for k in ['nodes','levels','summing_matrix','bottom_indices'])
            if not np.array_equal(s,raw_s) or not np.array_equal(hz['dates'].astype('datetime64[D]'),dates.to_numpy().astype('datetime64[D]')):
                raise ValueError('Raw hierarchy/date alignment differs')
        panel_hash=hashlib.sha256(values.tobytes()+dates.values.tobytes()+s.tobytes()+nodes.tobytes()+levels.tobytes()).hexdigest()
        if panel_hash!=protocol['data_sha256']:raise ValueError('Raw panel hash differs from completed run')
        europe=np.flatnonzero(levels=='europe')
        if len(europe)!=1:raise ValueError('Exactly one Europe node required')
        ix=np.r_[europe,bottom]
        shares,totals=proportions(values[:,bottom],dates)
        tracked=[src/'protocol.json',src/'completion.json',src/'hierarchy.npz',Path(__file__)]
        if (src/'merge_manifest.json').exists():tracked.append(src/'merge_manifest.json')
        if a.data_panel:tracked.append(a.data_panel)
        for m in a.models:
            tracked.extend([src/'test'/m/'forecasts.npz',src/'selection'/m/'selection.json'])
        before={str(p):sha(p) for p in tracked}
        out.parent.mkdir(parents=True,exist_ok=True)
        temp=Path(tempfile.mkdtemp(prefix=out.name+'.tmp-',dir=out.parent))
        rows=[];airports=[];summary=[];seed_rows=[];seed_summary=[];seed_models=[]
        origin_reference=None;actual_reference=None
        try:
            pd.DataFrame({'airport':nodes[bottom],'historical_movements':totals,'proportion':shares}).to_csv(temp/'proportions.csv',index=False)
            np.savez_compressed(temp/'hierarchy.npz',nodes=nodes[ix],levels=levels[ix],
                summing_matrix=s[ix],bottom_indices=np.arange(1,len(ix)),dates=dates.to_numpy())
            for m in a.models:
                print(f'TD: {m}',flush=True)
                with np.load(src/'test'/m/'forecasts.npz') as z:
                    ids,y,base=z['ids'],z['actual'][:,:,ix],z['base__Unreconciled'][:,:,ix]
                if (dates[ids].min()<=pd.Timestamp('2021-12-31') or y.shape!=(len(ids),28,len(ix))
                        or not np.isfinite(base).all()):raise ValueError(f'Invalid Test arrays: {m}')
                raw=np.stack([values[i:i+28,ix] for i in ids])
                if not np.array_equal(y,raw):raise ValueError(f'Actuals differ from raw panel: {m}')
                if origin_reference is None:origin_reference,actual_reference=ids,y
                elif not np.array_equal(ids,origin_reference) or not np.array_equal(y,actual_reference):
                    raise ValueError('Models do not share identical Test origins and actuals')
                pred=top_down(base[:,:,0],shares)
                assert np.array_equal(pred[:,:,0],base[:,:,0])
                dest=temp/m;dest.mkdir()
                np.savez_compressed(dest/'forecasts.npz',ids=ids,actual=y,base=base,TD=pred)
                tags={'model':m,'information':'base','structure':'2_airport_europe','method':'TD'}
                for level,pick in [('europe',[0]),('airport',list(range(1,len(ix))))]:
                    for lead,lo,hi in LEADS:
                        yy,pp,bb=y[:,lo:hi,pick],pred[:,lo:hi,pick],base[:,lo:hi,pick]
                        result=metric(yy,pp);bm=metric(yy,bb)
                        rows.append({**tags,'level':level,'lead':lead,**result,
                            'base_wape_pct':bm['wape_pct'],'gain_wape_pp':bm['wape_pct']-result['wape_pct']})
                for j,node in enumerate(nodes[bottom],1):
                    result=metric(y[:,:,j],pred[:,:,j]);bm=metric(y[:,:,j],base[:,:,j])
                    airports.append({**tags,'airport':node,**result,'base_wape_pct':bm['wape_pct'],
                                     'gain_wape_pp':bm['wape_pct']-result['wape_pct']})
                summary.append({'model':m,'airport_base_wape_pct':metric(y[:,:,1:],base[:,:,1:])['wape_pct'],
                    'airport_td_wape_pct':metric(y[:,:,1:],pred[:,:,1:])['wape_pct'],
                    'europe_base_wape_pct':metric(y[:,:,:1],base[:,:,:1])['wape_pct'],
                    'europe_td_wape_pct':metric(y[:,:,:1],pred[:,:,:1])['wape_pct']})
                selected=json.loads((src/'selection'/m/'selection.json').read_text())['candidate_index']
                seed_path=src/'base'/m/f'candidate_{selected}'/'test_by_seed.npz'
                if seed_path.exists():
                    from src.seed_results import metric_tables
                    with np.load(seed_path) as z:
                        if not np.array_equal(z['ids'],ids) or not np.array_equal(z['nodes'],nodes):
                            raise ValueError('Seed array alignment differs')
                        seeds=z['seeds'];by_seed=z['prediction_by_seed'][:,:,:,europe[0]]
                    seed_pred=top_down(by_seed,shares)
                    assert np.allclose(seed_pred.mean(0),pred,atol=1e-7,rtol=1e-10)
                    np.savez_compressed(dest/'seed_forecasts.npz',ids=ids,seeds=seeds,prediction_by_seed=seed_pred)
                    frame,stats=metric_tables(y,seed_pred,seeds,levels[ix],'TD')
                    seed_rows.append(frame.assign(model=m));seed_summary.append(stats.assign(model=m));seed_models.append(m)
                    before[str(seed_path)]=sha(seed_path)
            pd.DataFrame(rows).to_csv(temp/'level_metrics.csv',index=False)
            pd.DataFrame(airports).to_csv(temp/'airport_metrics.csv',index=False)
            pd.DataFrame(summary).to_csv(temp/'summary.csv',index=False)
            if seed_rows:
                pd.concat(seed_rows,ignore_index=True).to_csv(temp/'seed_test_metrics.csv',index=False)
                pd.concat(seed_summary,ignore_index=True).to_csv(temp/'seed_test_summary.csv',index=False)
            # Independent metric replay using the exported arrays.
            for m in a.models:
                with np.load(temp/m/'forecasts.npz') as z:
                    assert np.allclose(z['TD'][:,:,1:].sum(-1),z['base'][:,:,0],atol=1e-8,rtol=1e-12)
                    expected=100*np.abs(z['actual'][:,:,1:]-z['TD'][:,:,1:]).sum()/z['actual'][:,:,1:].sum()
                row=next(x for x in summary if x['model']==m)
                assert abs(expected-row['airport_td_wape_pct'])<1e-9
                assert row['europe_base_wape_pct']==row['europe_td_wape_pct']
            assert all(sha(Path(p))==digest for p,digest in before.items())
            report={'status':'complete','method':'TD','proportion_estimator':'ratio of historical totals',
                'proportion_period':['2016-01-01','2021-12-31'],'proportions_fixed_on_test':True,
                'models':a.models,'seed_models':seed_models,'test_origins':len(origin_reference),
                'model_fits_performed':0,'source_dir':str(src),'raw_panel_sha256':panel_hash,
                'sources':[{'path':p,'sha256':h} for p,h in before.items()],
                'finished_utc':datetime.now(timezone.utc).isoformat()}
            (temp/'completion.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
            (temp/'verification.json').write_text(json.dumps({'status':'passed','models':len(a.models),
                'checks':['2016-2021-only proportions','shared Test origins and actuals',
                          'TD Europe equals Base Europe','airport TD sums equal Europe',
                          'exported airport WAPE replay','source hashes unchanged']},indent=2)+'\n')
            temp.rename(out)
        except Exception:
            shutil.rmtree(temp)
            raise
    print(f'Completed TD only: {out}',flush=True)


def main():
    a=parse_args()
    if a.dry_run:
        print(json.dumps({'operation':'saved-forecast TD, no fitting','models':a.models,
            'proportion_period':['2016-01-01','2021-12-31'],'source_dir':str(a.source_dir),
            'output_dir':str(a.output_dir),'outputs_created':False},ensure_ascii=False,indent=2))
        return
    execute(a)


if __name__=='__main__':main()
