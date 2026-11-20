"""Small numeric seed forecasts and metrics; never store fitted models."""
from pathlib import Path
import numpy as np
import pandas as pd


def metric_tables(actual, predictions, seeds, levels, method='Unreconciled'):
    rows=[]
    for label in dict.fromkeys(levels.tolist()):
        ni=np.flatnonzero(levels==label)
        for lead,lo,hi in [('all',0,28),('1-7',0,7),('8-14',7,14),('15-21',14,21),('22-28',21,28)]:
            y=actual[:,lo:hi,ni]
            den=np.abs(y).sum()
            for seed,p in [(str(s),p) for s,p in zip(seeds,predictions)]+[('ensemble',predictions.mean(0))]:
                err=p[:,lo:hi,ni]-y
                rows.append({'method':method,'seed':seed,'level':label,'lead':lead,
                    'wape_pct':float(100*np.abs(err).sum()/den) if den else np.nan,
                    'mae':float(np.abs(err).mean())})
    frame=pd.DataFrame(rows)
    summary=[]
    for (m,l,h),g in frame.groupby(['method','level','lead'],sort=False):
        individual=g[g.seed!='ensemble'].wape_pct
        summary.append({'method':m,'level':l,'lead':h,'seed_count':len(individual),
            'seed_wape_mean_pct':individual.mean(),
            'seed_wape_std_pp':individual.std(ddof=1) if len(individual)>1 else 0.,
            'ensemble_wape_pct':g[g.seed=='ensemble'].iloc[0].wape_pct})
    return frame,pd.DataFrame(summary)


def write_csv(path,frame):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    frame.to_csv(temp,index=False);temp.replace(path)


def save_bundle(path,ids,seeds,predictions,actual,nodes,levels):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    predictions=np.asarray(predictions)
    if predictions.shape!=(len(seeds),*actual.shape) or not np.isfinite(predictions).all():
        raise ValueError('Invalid seed prediction shapes or values')
    metrics,summary=metric_tables(actual,predictions,seeds,np.asarray(levels))
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f,ids=ids,seeds=seeds,prediction_by_seed=predictions,
                            prediction=predictions.mean(0),actual=actual,nodes=nodes,levels=levels)
    temp.replace(path)
    write_csv(path.with_suffix('.metrics.csv'),metrics)
    write_csv(path.with_suffix('.summary.csv'),summary)
    return predictions.mean(0)


def validate_bundle(path,expected_ids=None,expected_seeds=None):
    with np.load(path) as z:
        p,y=z['prediction_by_seed'],z['actual']
        if (p.shape!=(len(z['seeds']),*y.shape) or not np.isfinite(p).all()
                or not np.isfinite(y).all() or not np.allclose(p.mean(0),z['prediction'],atol=1e-10,rtol=1e-10)):
            raise ValueError(f'Invalid numeric seed cache: {path}')
        if expected_ids is not None and not np.array_equal(z['ids'],expected_ids):
            raise ValueError('Seed cache origins differ')
        if expected_seeds is not None and not np.array_equal(z['seeds'],expected_seeds):
            raise ValueError('Seed cache seed order differs')
    for suffix in ['.metrics.csv','.summary.csv']:
        if not Path(path).with_suffix(suffix).is_file():
            raise ValueError(f'Missing seed metric file: {path}')


def reconciliation_metrics(bundle,projections,destination):
    with np.load(bundle) as z:
        y,p,seeds,levels=(z[k] for k in ['actual','prediction_by_seed','seeds','levels'])
    frames=[];summaries=[]
    for method in ['Unreconciled','Bottom-Up','OLS','WLS','MinT-S']:
        q=p if method=='Unreconciled' else p@projections[f'base__{method}'].T
        frame,summary=metric_tables(y,q,seeds,levels,method)
        frames.append(frame);summaries.append(summary)
    write_csv(Path(destination)/'seed_test_metrics.csv',pd.concat(frames,ignore_index=True))
    write_csv(Path(destination)/'seed_test_summary.csv',pd.concat(summaries,ignore_index=True))
