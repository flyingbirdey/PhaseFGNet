import time
import numpy as np
import torch
from .artifacts import write_json, write_npz

EPS = 1e-8


def phi(a, b):
    w = a.shape[-1]
    return (a*b).sum(-1).clamp_min(0) / ((a.square().sum(-1)+w)*(b.square().sum(-1)+w)).sqrt()


def phi_numpy(a, b):
    return np.maximum(0,(a*b).sum(-1))/np.sqrt((np.square(a).sum(-1)+a.shape[-1])*(np.square(b).sum(-1)+a.shape[-1]))


class Reference:
    def __init__(self, data, cfg, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.cfg, self.data = cfg, data
        raw = data.raw[:cfg.reference_end]
        clock = data.slots_np[:cfg.reference_end]
        start = time.perf_counter()
        self.background_np = np.stack([np.nanmedian(raw[clock==h],axis=0) for h in range(288)],axis=1)
        self.scale_np = np.sqrt(np.nanmean(np.diff(raw,axis=0).astype(np.float64)**2,axis=0)).clip(1e-5).astype(np.float32)
        self.sigma_np = np.nanstd(raw,axis=0).clip(1e-5)
        self.background = torch.as_tensor(self.background_np, device=data.device)
        self.scale = torch.as_tensor(self.scale_np, device=data.device)
        self.sigma = torch.as_tensor(self.sigma_np, device=data.device)
        p, counts = self.fit_periodic(raw, clock, data.edges_np)
        self.periodic_np, self.counts = p, counts
        self.periodic = torch.as_tensor(p, device=data.device)
        self.seconds = time.perf_counter()-start
        write_npz(directory/'reference.npz', background=self.background_np, scale=self.scale_np,
            sigma_ref=self.sigma_np, P=p, counts=counts, edges=data.edges_np,
            background_counts=np.stack([np.isfinite(raw[clock==h]).sum(0) for h in range(288)],axis=1))
        write_json(directory/'manifest.json',dict(reference_start=0,reference_end=cfg.reference_end,
            ref_mode='prefix20',data_hash=data.manifest['data_hash'],graph_hash=data.manifest['graph_hash'],
            window=cfg.window,max_lag=cfg.max_lag,precompute_seconds=self.seconds,
            axes=dict(background=['node','clock_slot'],P=['edge','clock_slot','lag'],counts=['edge','clock_slot']),
            valid_days='common finite source union of W+lag+1 raw points and target W+1 points',
            scale='raw first-difference RMS',sigma='raw population std ddof0',median='NumPy median averages two middle values'))

    def fit_periodic(self, raw, clock, edges):

        w, lag = self.cfg.window, self.cfg.max_lag
        n = len(raw)
        d = np.zeros_like(raw,dtype=np.float64)
        d[1:] = np.diff(raw,axis=0)/self.scale_np
        d[0] = np.nan
        result = np.zeros((len(edges),288,lag+1),dtype=np.float32)
        counts = np.zeros((len(edges),288),dtype=np.int64)
        def rollsum(a, size):
            c = np.concatenate([np.zeros((1,a.shape[1])),np.cumsum(a,axis=0,dtype=np.float64)],axis=0)
            out = np.zeros_like(a,dtype=np.float64)
            out[size-1:] = c[size:]-c[:-size]
            return out
        for first in range(0,len(edges),64):
            src,tgt=edges[first:first+64].T
            count=len(src)
            
            source_valid=rollsum(np.isfinite(raw[:,src]).astype(float),w+lag+1)==w+lag+1
            target_valid=rollsum(np.isfinite(raw[:,tgt]).astype(float),w+1)==w+1
            valid=source_valid & target_valid
            valid[:w+lag]=False
            ds=np.nan_to_num(d[:,src]); dt=np.nan_to_num(d[:,tgt])
            target_energy=rollsum(dt*dt,w)
            cnt=np.zeros((288,count),dtype=np.int64)
            np.add.at(cnt,clock,valid.astype(np.int64))
            counts[first:first+count]=cnt.T
            for delta in range(lag+1):
                shifted=np.zeros_like(ds)
                shifted[delta:]=ds[:n-delta] if delta else ds
                dots=rollsum(shifted*dt,w)
                energy=rollsum(shifted*shifted,w)
                score=np.maximum(dots,0)/np.sqrt((energy+w)*(target_energy+w))
                total=np.zeros((288,count),dtype=np.float64)
                np.add.at(total,clock,np.where(valid,score,0))
                result[first:first+count,:,delta]=(total/np.maximum(cnt,1)).T
        assert np.isfinite(result).all() and result.min()>=0 and result.max()<=1+1e-6
        return result,counts

    @torch.no_grad()
    def recent(self, x, origins, xn=None):

        cfg=self.cfg
        length=cfg.window+cfg.max_lag+1
        tail=x[:,-length:]
        rows=origins[:,None]+torch.arange(-length,0,device=x.device)
        slots=self.data.slots[rows]
        bg=self.background.T[slots]
        deviation=tail-bg
        changes=deviation.diff(dim=1)/self.scale
        raw_changes=tail.diff(dim=1)/self.scale
        src,tgt=self.data.edges.T
        all_r=[]; raw_r=[]
        for delta in range(cfg.max_lag+1):
            stop=changes.shape[1]-delta
            a=changes[:,stop-cfg.window:stop,src].transpose(1,2)
            b=changes[:,-cfg.window:,tgt].transpose(1,2)
            valid=torch.isfinite(a).all(-1)&torch.isfinite(b).all(-1)
            all_r.append(torch.where(valid,phi(torch.nan_to_num(a),torch.nan_to_num(b)),0))
            aa=raw_changes[:,stop-cfg.window:stop,src].transpose(1,2)
            bb=raw_changes[:,-cfg.window:,tgt].transpose(1,2)
            raw_r.append(phi(aa,bb))
        return torch.stack(all_r,-1),dict(raw_R=torch.stack(raw_r,-1),rows=rows,
            background=bg,deviation=deviation,changes=changes,raw_changes=raw_changes)

    def coefficients(self, origins, rgrain, horizon, variant, edge_slice=slice(None)):
        cfg=self.cfg
        k=torch.arange(1,horizon+1,device=origins.device)
        lag=torch.arange(cfg.max_lag+1,device=origins.device)
        
        h=(self.data.slots[origins][:,None]+k[None]-1)%288
        p=self.periodic[edge_slice][:,h].permute(1,0,2,3)
        mask=k[:,None]<=lag[None]
        r=rgrain[:,edge_slice,None,:]*mask[None,None]
        if variant in ('P','P0'):
            r=torch.zeros_like(r)
        elif variant=='R':
            p=torch.zeros_like(p)
        if variant=='PR':
            f=torch.where(mask[None,None],(p+r)*.5,p)
        else:
            f=torch.maximum(p,r)
        rho=f.max(-1).values
        if variant=='PR_equal_height':
            average=torch.where(mask[None,None],(p+r)*.5,p)
            f=average
        weight=f/(f.sum(-1,keepdim=True)+EPS)
        ap=p/(p+r+EPS); ar=r/(p+r+EPS)
        return dict(p=p,r=r,f=f,rho=rho,w=weight,ap=ap,ar=ar,mask=mask,h=h)
