"""Absolute and node-first average-relative errors on an unchanged observation set."""
import numpy as np

METRICS=('MAE','RMSE','MAPE')

def node_metrics(y,p):
    y,p=np.asarray(y,dtype=float),np.asarray(p,dtype=float)
    if y.ndim!=2 or y.shape!=p.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():raise ValueError('Invalid metric input')
    e=p-y;a=np.abs(e)
    pct=np.divide(a,np.abs(y),out=np.full_like(a,np.nan),where=y!=0)
    return {'MAE':a.mean(0),'RMSE':np.sqrt(np.square(e).mean(0)),'MAPE':pct.mean(0)*100}

def ratios(candidate,base):
    valid=np.isfinite(candidate)&(candidate>=0)&np.isfinite(base)&(base>0)
    return np.divide(candidate,base,out=np.full_like(candidate,np.nan),where=valid)

def geometric(values):
    if not np.isfinite(values).all() or (values<0).any():return float('nan')
    if (values==0).any():return 0.
    return float(np.exp(np.log(values).mean()))

def summarize(y,p,base,positions):
    """MAPE is undefined if any actual=0; no rows or nodes are dropped."""
    y,p,base=(np.asarray(a)[:,positions] for a in (y,p,base))
    pm,bm=node_metrics(y,p),node_metrics(y,base);e=p-y;be=base-y
    denominator=np.abs(y).sum();mse=float(np.square(e).mean());base_mse=float(np.square(be).mean())
    result={'WAPE_pct':float(100*np.abs(e).sum()/denominator) if denominator>0 else float('nan'),
            'MAE':float(np.abs(e).mean()),'RMSE':float(np.sqrt(mse)),'MAPE_pct':float(pm['MAPE'].mean()),
            'MSE':mse,'MSESS_vs_base':1-mse/base_mse if base_mse>0 else float('nan'),'nodes':y.shape[1],'observations_per_node':len(y),'actual_zero_count':int((y==0).sum())}
    for k in METRICS:
        r=ratios(pm[k],bm[k]);result['AveRel'+k]=geometric(r);result[k+'_undefined_nodes']=int((~np.isfinite(r)).sum())
    return result,pm,bm
