"""Train-fitted, Validation-selected economic residual heads for frozen forecasters."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class ResidualHead:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    alpha: float
    normal_equation_score: float

    def predict(self, x):
        z=(np.asarray(x,dtype=float)-self.mean)/self.scale
        return np.einsum('ond,ndh->ohn',z,self.coefficients)+self.intercept.T[None,:,:]


def fit_heads(x, target, penalties=(1.,100.,10000.)):
    """x: origins,nodes,features; target: origins,horizons,nodes."""
    x=np.asarray(x,dtype=float);y=np.asarray(target,dtype=float).transpose(0,2,1)
    mean=x.mean(0);scale=x.std(0);scale[scale<1e-10]=1.
    z=(x-mean)/scale;ym=y.mean(0);yc=y-ym
    gram=np.einsum('ond,one->nde',z,z)
    cross=np.einsum('ond,onh->ndh',z,yc)
    for alpha in penalties:
        coef=np.linalg.solve(gram+alpha*np.eye(z.shape[-1])[None,:,:],cross)
        score=float(np.max(np.abs(np.einsum('nde,neh->ndh',gram,coef)+alpha*coef-cross))/len(x))
        if not np.isfinite(coef).all() or score>1e-8:raise RuntimeError('Residual ridge normal equation failed')
        yield ResidualHead(mean,scale,coef,ym,alpha,score)


def history_features(split, frequency):
    history=split['history'];origins=pd.DatetimeIndex(split['origins'])
    if frequency=='daily':windows=(7,28,91);short,long=7,28
    else:windows=(3,6,12);short,long=3,6
    features=[history[:,-1,:]]
    for width in windows:features.extend([history[:,-width:,:].mean(1),history[:,-width:,:].std(1)])
    features.append(history[:,-short:,:].mean(1)-history[:,-long:,:].mean(1))
    seasonal=np.stack([np.sin(2*np.pi*origins.month/12),np.cos(2*np.pi*origins.month/12)],axis=-1)
    return np.concatenate([np.stack(features,axis=-1),np.broadcast_to(seasonal[:,None,:],(len(origins),history.shape[-1],2))],axis=-1)


def augment_features(history, info, gdp=None, esi=None):
    if info=='history':return history
    if info=='bias':return np.zeros((*history.shape[:2],1))
    if info=='timing_only':macro=np.column_stack([gdp[:,2],esi[:,2]])
    elif info=='gdp':macro=gdp
    elif info in ('gdp_esi','gdp_esi_30d'):macro=np.column_stack([gdp,esi])
    else:raise ValueError(info)
    return np.concatenate([history,np.broadcast_to(macro[:,None,:],(*history.shape[:2],macro.shape[-1]))],axis=-1)


def apply_head(base, head, features, node_scale, strength):
    if strength==0:return np.asarray(base).copy()
    return base+strength*head.predict(features)*np.asarray(node_scale)[None,None,:]
