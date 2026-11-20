"""Exact MinT-S covariance re-estimation and paired origin-block inference."""
import numpy as np


def draw_counts(origins,block,repetitions,seed):
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,origins-block+1,size=(repetitions,int(np.ceil(origins/block))))
    ids=(starts[:,:,None]+np.arange(block)).reshape(repetitions,-1)[:,:origins]
    counts=np.zeros((repetitions,origins),dtype=np.float64)
    np.add.at(counts,(np.arange(repetitions)[:,None],ids),1.)
    assert np.all(counts.sum(1)==origins)
    return counts


def interval(point,samples):
    samples=np.asarray(samples,dtype=float)
    if not np.isfinite(samples).all():raise ValueError('Nonfinite bootstrap')
    centered=samples-float(point)
    p=(1+np.sum(np.abs(centered)>=abs(point)-1e-12))/(len(samples)+1)
    return {'delta_wape_pp':float(point),'ci95_low':float(np.quantile(samples,.025)),'ci95_high':float(np.quantile(samples,.975)),'bootstrap_p_two_sided':float(min(p,1.)),'bootstrap_repetitions':len(samples)}


class RefitMinTS:
    """Moment bootstrap is algebraically identical to refitting on duplicated rows.

    Origin weights apply jointly to all leads and nodes. Fixed full-sample
    centering/scaling is only for numerical conditioning; each bootstrap sample
    is re-centered and its correlation-shrinkage intensity re-estimated.
    """
    def __init__(self,errors,summing_matrix,device='cuda'):
        import torch
        self.torch=torch;self.device=device
        if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA required')
        e=torch.as_tensor(np.asarray(errors),device=device,dtype=torch.float64)
        o,h,d=e.shape;self.origins=o;self.horizon=h;self.nodes=d;self.bottom=d-summing_matrix.shape[1]
        self.errors=e;self.mean=e.mean((0,1));self.scale=e.std((0,1),unbiased=False)
        if torch.any(self.scale<=0):raise ValueError('Nonpositive marginal error variance')
        z=(e-self.mean)/self.scale;z2=z.square()
        self.m1=z.sum(1);self.m2=torch.einsum('otd,ote->ode',z,z).reshape(o,-1)
        self.m21=torch.einsum('otd,ote->ode',z2,z).reshape(o,-1)
        self.m22=torch.einsum('otd,ote->ode',z2,z2).reshape(o,-1)
        upper=self.bottom
        A=np.hstack([np.eye(upper),-np.asarray(summing_matrix[:upper])])
        self.A=torch.as_tensor(A,device=device,dtype=torch.float64)
        self.incoherence=e@self.A.T;self.eb=e[:,:,upper:]

    def fit(self,counts):
        torch=self.torch
        w=torch.as_tensor(counts,device=self.device,dtype=torch.float64)
        b=len(w);n=w.sum(1)*self.horizon;d=self.nodes
        mu=(w@self.m1)/n[:,None];m2=(w@self.m2).reshape(b,d,d)
        c=m2/n[:,None,None]-mu[:,:,None]*mu[:,None,:];c=(c+c.transpose(1,2))/2
        v=c.diagonal(dim1=1,dim2=2)
        if torch.any(v<=0):raise ValueError('Bootstrap marginal variance zero')
        m21=(w@self.m21).reshape(b,d,d);m22=(w@self.m22).reshape(b,d,d)
        mu2=mu.square();m2diag=m2.diagonal(dim1=1,dim2=2)
        fourth=(m22-2*mu[:,None,:]*m21-2*mu[:,:,None]*m21.transpose(1,2)
                +m2diag[:,:,None]*mu2[:,None,:]+mu2[:,:,None]*m2diag[:,None,:]
                +4*mu[:,:,None]*mu[:,None,:]*m2-3*n[:,None,None]*mu2[:,:,None]*mu2[:,None,:])
        vv=v[:,:,None]*v[:,None,:];corr=c/torch.sqrt(vv)
        variance_corr=(fourth/vv-n[:,None,None]*corr.square())/(n*(n-1))[:,None,None]
        offdiag=1-torch.eye(d,device=self.device,dtype=torch.float64)
        denominator=(corr.square()*offdiag).sum((1,2))
        intensity=torch.where(denominator>0,(variance_corr*offdiag).sum((1,2))/denominator,torch.ones_like(denominator)).clamp(0,1)
        W=(1-intensity[:,None,None])*c+intensity[:,None,None]*torch.diag_embed(v)
        W=W*self.scale[None,:,None]*self.scale[None,None,:]
        WA=W@self.A.T;G=self.A[None]@WA
        K=torch.linalg.solve(G,WA[:,self.bottom:,:].transpose(1,2)).transpose(1,2)
        if not torch.isfinite(K).all():raise ValueError('Nonfinite reconciliation')
        return K,intensity,W

    def origin_abs_errors(self,K,other_errors=None):
        torch=self.torch
        if other_errors is None:eb,inc=self.eb,self.incoherence
        else:
            e=torch.as_tensor(other_errors,device=self.device,dtype=torch.float64)
            eb=e[:,:,self.bottom:];inc=e@self.A.T
        residual=eb[None]-torch.einsum('ohk,bnk->bohn',inc,K)
        return residual.abs().sum((2,3))

    def replay_errors(self,K):
        return (self.eb[None]-self.torch.einsum('ohk,bnk->bohn',self.incoherence,K)).detach().cpu().numpy()
