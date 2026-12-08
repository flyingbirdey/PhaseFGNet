import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .grains import EPS


def js_similarity(a,b):
    a=a.clamp_min(1e-8); b=b.clamp_min(1e-8); m=(a+b)*.5
    js=.5*((a*(a.log()-m.log())).sum(-1)+(b*(b.log()-m.log())).sum(-1))
    return (1-js/math.log(2)).clamp(0,1)


class PhaseModel(nn.Module):
    def __init__(self,cfg,data,reference,variant='F'):
        super().__init__()
        self.cfg,self.data,self.reference,self.variant=cfg,data,reference,variant
        d=cfg.dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            self.embed=nn.Linear(cfg.history//288,d)
            self.embed_norm=nn.LayerNorm(d)
            self.tod=nn.Linear(2,d,bias=False)
            nn.init.zeros_(self.tod.weight)
            self.anchors=nn.Parameter(torch.randn(cfg.routers,d)/math.sqrt(d))
            self.sender=nn.MultiheadAttention(d,cfg.temporal_heads,dropout=0,batch_first=True)
            self.receiver=nn.MultiheadAttention(d,cfg.temporal_heads,dropout=0,batch_first=True)
            self.norm1,self.norm2=nn.LayerNorm(d),nn.LayerNorm(d)
            self.ffn=nn.Sequential(nn.Linear(d,cfg.ffn_hidden),nn.GELU(),nn.Linear(cfg.ffn_hidden,d))
            self.role_q,self.role_k=nn.Linear(d,d,bias=False),nn.Linear(d,d,bias=False)
            self.sq,self.sk,self.sv,self.so=[nn.Linear(d,d,bias=False) for _ in range(4)]
            self.head=nn.Linear(d,1)
            self.recent_head=nn.Sequential(nn.Linear(cfg.recent,d),nn.GELU(),nn.Linear(d,cfg.horizon))
            self.gate_logit=nn.Parameter(torch.zeros(()))
            self.wp=nn.Linear(d,d,bias=False)
            self.wr=nn.Linear(3,d,bias=False)
            nn.init.zeros_(self.wp.weight);nn.init.zeros_(self.wr.weight)
        self.wp.requires_grad_(variant in ('P0','P','PR','PRF','PR_equal_height'))
        self.wr.requires_grad_(variant in ('R','PR','PRF','PR_equal_height'))
        self.register_buffer('prototype_z',torch.zeros(288,data.nodes,d))
        self.register_buffer('prototype_a',torch.full((288,data.nodes,cfg.routers),1/cfg.routers))
        self.register_buffer('semantic_index',torch.zeros(288,data.nodes,min(cfg.semantic_topk,data.nodes-1),dtype=torch.long))
        self.prototype_trace=None

    def normalize(self,x):
        global_x=(x-self.data.mean)/self.data.std
        mean=global_x.mean(1,keepdim=True)
        scale=(global_x.var(1,keepdim=True,unbiased=False)+1e-5).sqrt()
        return (global_x-mean)/scale,dict(global_x=global_x,mean=mean,scale=scale)

    def encode(self,xn,origins,length=288,diagnostics=False):
        b,l,n=xn.shape; d=self.cfg.dim
        tokens=xn.transpose(1,2).reshape(b,n,l//288,288).transpose(-1,-2)
        linear=self.embed(tokens); ln=self.embed_norm(linear)
        labels=(self.data.slots[origins][:,None]+torch.arange(288,device=xn.device)[None])%288
        angle=labels.to(xn.dtype)*(2*math.pi/288)
        tod_input=torch.stack((angle.sin(),angle.cos()),-1)
        tod=self.tod(tod_input)
        e=ln+tod[:,None]
        flat=e.reshape(b*n,288,d)
        anchors=self.anchors[None].expand(b*n,-1,-1)
        u,send_weights=self.sender(anchors,flat,flat,need_weights=diagnostics,average_attn_weights=False)
        received,receive_weights=self.receiver(flat[:,:length],u,u,need_weights=diagnostics,average_attn_weights=False)
        t=self.norm1(flat[:,:length]+received)
        z=self.norm2(t+self.ffn(t)).reshape(b,n,length,d)
        a=(self.role_q(e[:,:,:length])@self.role_k(self.anchors).T/math.sqrt(d)).softmax(-1)
        diag={}
        if diagnostics:
            diag=dict(tokens=tokens,linear=linear,layernorm_embedding=ln,tod_input=tod_input,tod=tod,E=e,
                U=u.reshape(b,n,self.cfg.routers,d),received=received.reshape(b,n,length,d),
                T=t.reshape(b,n,length,d),Z=z,A=a,sender_attention=send_weights.reshape(b,n,self.cfg.temporal_heads,self.cfg.routers,288),
                receiver_attention=receive_weights.reshape(b,n,self.cfg.temporal_heads,length,self.cfg.routers),labels=labels)
        return z,a,diag

    def similarity(self,phases):
        z=F.normalize(self.prototype_z[phases],dim=-1)
        content=z@z.transpose(-1,-2)
        a=self.prototype_a[phases]
        role=js_similarity(a[..., :,None,:],a[...,None,:,:])
        return content,role,.5*(content+role)

    @torch.no_grad()
    def refresh_graph(self,origins,case_slot=None):
        old=self.training;self.eval()
        selected=origins[np.unique(np.linspace(0,len(origins)-1,min(self.cfg.prototype_windows,len(origins)),dtype=int))]
        zs=torch.zeros_like(self.prototype_z); asum=torch.zeros_like(self.prototype_a)
        traces=[]
        for origin in selected:
            x,t=self.data.input([origin]); xn,_=self.normalize(x)
            z,a,_=self.encode(xn,t)
            labels=(self.data.slots[t][0]+torch.arange(288,device=x.device))%288
            zs.index_add_(0,labels,z[0].transpose(0,1));asum.index_add_(0,labels,a[0].transpose(0,1))
            if case_slot is not None:
                p=int(torch.nonzero(labels==case_slot)[0,0])
                traces.append(dict(origin=int(origin),relative_phase=p,Z=z[0,:,p].cpu(),A=a[0,:,p].cpu()))
        self.prototype_z.copy_(zs/len(selected));self.prototype_a.copy_(asum/len(selected))
        for first in range(0,288,8):
            phases=torch.arange(first,min(first+8,288),device=zs.device)
            _,_,scores=self.similarity(phases)
            scores.diagonal(dim1=-2,dim2=-1).fill_(-torch.inf)
            self.semantic_index[phases]=scores.topk(self.semantic_index.shape[-1],dim=-1).indices
        self.prototype_trace=dict(case_slot=case_slot,selected=selected,traces=traces,count=len(selected))
        self.train(old)

    def semantic(self,z,origins,diagnostics=False):
        b,n,h,d=z.shape; heads=self.cfg.semantic_heads; dh=d//heads
        labels=(self.data.slots[origins][:,None]+torch.arange(h,device=z.device))%288
        neighbors=self.semantic_index[labels]
        zh=z.transpose(1,2)
        bi=torch.arange(b,device=z.device)[:,None,None,None]
        hi=torch.arange(h,device=z.device)[None,:,None,None]
        q=self.sq(zh).reshape(b,h,n,heads,dh)
        key=self.sk(zh)[bi,hi,neighbors].reshape(b,h,n,-1,heads,dh)
        value=self.sv(zh)[bi,hi,neighbors].reshape(b,h,n,-1,heads,dh)
        logits=(q.unsqueeze(3)*key).sum(-1)/math.sqrt(dh)
        alpha=logits.softmax(3)
        joined=(alpha[...,None]*value).sum(3).reshape(b,h,n,d)
        message=self.so(joined).transpose(1,2)
        return message,(dict(q=q,key=key,value=value,logits=logits,alpha=alpha,concat=joined,neighbors=neighbors) if diagnostics else {})

    def delay(self,z,x,xn,origins,variant=None,diagnostics=False):
        variant=self.variant if variant is None else variant
        b,n,_,d=z.shape;h=self.cfg.horizon
        if variant=='F':
            return z.new_zeros((b,n,h,d)),{}
        rgrain,recent=self.reference.recent(x,origins)
        
        up=z.new_zeros((b,n,h,d));ur=z.new_zeros((b,n,h,3))
        all_details=[]
        for first in range(0,len(self.data.edges),self.cfg.edge_chunk):
            stop=min(first+self.cfg.edge_chunk,len(self.data.edges));es=slice(first,stop)
            src,tgt=self.data.edges[es].T
            c=self.reference.coefficients(origins,rgrain,h,variant,es)
            cp=c['rho'][...,None]*c['w']*c['ap']/self.data.degree[tgt][None,:,None,None]
            cr=c['rho'][...,None]*c['w']*c['ar']/self.data.degree[tgt][None,:,None,None]
            ep=z.new_zeros((b,len(src),h,d));er=z.new_zeros((b,len(src),h,3))
            for lag in range(self.cfg.max_lag+1):
                phase=(torch.arange(h,device=z.device)-lag)%288
                if variant=='P0':phase=torch.arange(h,device=z.device)
                source=z[:,src][:,:,phase]
                ep=ep+cp[...,lag,None]*source
                upto=min(lag,h)
                if upto:
                    offsets=torch.arange(upto,device=z.device)-lag
                    
                    rows=origins[:,None]+offsets[None]
                    slots=self.data.slots[rows]
                    raw=x[:,offsets][:,:,src]
                    prev=x[:,offsets-1][:,:,src]
                    bg=self.reference.background.T[slots][:,:,src]
                    prev_bg=self.reference.background.T[(slots-1)%288][:,:,src]
                    deviation=raw-bg
                    change=((raw-prev)-(bg-prev_bg))/self.reference.scale[src]
                    q=torch.stack((xn[:,offsets][:,:,src],deviation/self.reference.sigma[src],change),-1).transpose(1,2)
                    er=er+F.pad(cr[:,:,:upto,lag,None]*q,(0,0,0,h-upto))
            up=up.index_add(1,tgt,ep);ur=ur.index_add(1,tgt,er)
            if diagnostics:
                all_details.append({k:v for k,v in c.items() if k not in ('mask','h')})
        message=self.wp(up)+self.wr(ur)
        info={}
        if diagnostics:
            info={key:torch.cat([v[key] for v in all_details],1) for key in all_details[0]}
            info.update(R=rgrain,recent=recent,UP=up,UR=ur)
        return message,info

    def forward(self,x,origins,diagnostics=False,delay_override=None):
        xn,norm=self.normalize(x)
        z,a,encoder=self.encode(xn,origins,diagnostics=diagnostics)
        target=z[:,:,:self.cfg.horizon]
        sem,semantic=self.semantic(target,origins,diagnostics)
        delay,delay_info=self.delay(z,x,xn,origins,delay_override,diagnostics)
        combined=target+sem+delay
        phase=self.head(combined).squeeze(-1)
        recent_input=xn[:,-self.cfg.recent:].transpose(1,2)
        recent_hidden=F.gelu(self.recent_head[0](recent_input))
        recent=self.recent_head[2](recent_hidden)
        gate=self.gate_logit.sigmoid()
        y_norm=((1-gate)*phase+gate*recent).transpose(1,2)
        global_y=y_norm*norm['scale']+norm['mean']
        raw_y=global_y*self.data.std+self.data.mean
        if not diagnostics:return raw_y
        return raw_y,dict(xn=xn,norm=norm,encoder=encoder,Z=z,A=a,M_sem=sem,semantic=semantic,
            M_delay=delay,delay=delay_info,Z_star=combined,Y_phase=phase,Y_recent=recent,
            recent_input=recent_input,recent_hidden=recent_hidden,g=gate,Y_norm=y_norm,Y_global=global_y)
