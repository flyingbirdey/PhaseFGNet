import copy
import numpy as np
import torch
from .artifacts import write_json
from .grains import phi,phi_numpy,EPS
from .model import PhaseModel
from .manager import loss


def explicit_delay(model,z,x,xn,origins,variant):

    h=model.cfg.horizon;ref=model.reference;data=model.data
    rg,_=ref.recent(x,origins)
    c=ref.coefficients(origins,rg,h,variant)
    b,n,_,d=z.shape
    result=torch.zeros((b,n,h,d),device=z.device,dtype=z.dtype)
    for edge,(i,j) in enumerate(data.edges.tolist()):
        single=z.new_zeros((b,h,d))
        for lag in range(model.cfg.max_lag+1):
            positions=(torch.arange(h,device=z.device)-lag)%288
            if variant=='P0':positions=torch.arange(h,device=z.device)
            vp=model.wp(z[:,i,positions])
            q=z.new_zeros((b,h,3))
            for k in range(1,min(lag,h)+1):
                offset=k-1-lag
                slot=data.slots[origins+offset]
                raw=x[:,offset,i];prev=x[:,offset-1,i]
                e=raw-ref.background[i,slot]
                change=(e-(prev-ref.background[i,(slot-1)%288]))/ref.scale[i]
                q[:,k-1]=torch.stack((xn[:,offset,i],e/ref.sigma[i],change),-1)
            vr=model.wr(q)
            p=c['p'][:,edge,:,lag];r=c['r'][:,edge,:,lag]
            v=(p[...,None]*vp+r[...,None]*vr)/(p+r+EPS)[...,None]
            single=single+c['w'][:,edge,:,lag,None]*v
        single=single*c['rho'][:,edge,:,None]/data.degree[j]
        
        result=result.index_add(1,torch.tensor([j],device=z.device),single[:,None])
    return result


def run_audit(cfg,data,reference,directory):
    directory.mkdir(parents=True,exist_ok=True)
    report=dict(status='running',checks={},synthetic_tests='implementation-only; not empirical delay evidence')
    def check(name,fn):
        value=fn()
        report['checks'][name]=value if isinstance(value,dict) else dict(passed=True)
        write_json(directory/'audit.json',report)
        print('audit:',name,'PASS',flush=True)
    def close(a,b,atol=2e-5,rtol=2e-4):
        torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
        return float((a-b).abs().max())
    try:
        def membership():
            one=torch.ones(24,device=data.device)
            assert abs(phi(one,one).item()-.5)<1e-6
            assert abs(phi(.1*one,.1*one).item()-1/101)<1e-6
            assert phi(one,-one).item()==0 and phi(one,one*0).item()==0
            generator=torch.Generator(device=data.device).manual_seed(777)
            a=torch.randn(500,24,generator=generator,device=data.device)
            b=torch.randn(500,24,generator=generator,device=data.device)
            values=phi(a,b);assert (values>=0).all() and (values<=1).all()
            synthetic={}
            for lag in (0,1,3,6,12):
                signal=torch.randn(200,generator=generator,device=data.device)
                target=signal[100-lag-23:101-lag]
                scores=torch.stack([phi(signal[100-d-23:101-d],target) for d in range(13)])
                found=int(scores.argmax());assert found==lag
                synthetic[str(lag)]=found
            return dict(passed=True,synthetic_recovered_lags=synthetic)
        check('phi_and_synthetic_lags',membership)
        def periodic():
            errors=[]
            raw=data.raw[:cfg.reference_end]
            d=np.diff(raw,axis=0)/reference.scale_np
            d=np.concatenate([np.full((1,data.nodes),np.nan),d],0)
            for e in (0,len(data.edges_np)//2,len(data.edges_np)-1):
                i,j=data.edges_np[e]
                for h in (0,1,95,287):
                    origins=np.flatnonzero(data.slots_np[:cfg.reference_end]==h)
                    origins=origins[origins>=cfg.window+cfg.max_lag]
                    vals=[]
                    for v in origins:
                        target=d[v-23:v+1,j]
                        vals.append([phi_numpy(d[v-lag-23:v-lag+1,i],target) for lag in range(13)])
                    expected=np.mean(vals,axis=0)
                    np.testing.assert_allclose(expected,reference.periodic_np[e,h],atol=2e-6,rtol=2e-5)
                    errors.append(float(np.max(np.abs(expected-reference.periodic_np[e,h]))))
            return dict(passed=True,max_difference=max(errors))
        check('reference_rolling_vs_literal_daily_windows',periodic)
        
        slim=copy.copy(data);slim.edges=data.edges[:3];slim.edges_np=data.edges_np[:3]
        slim.degree=torch.bincount(slim.edges[:,1],minlength=data.nodes).clamp_min(1)
        ref=copy.copy(reference);ref.data=slim;ref.periodic=reference.periodic[:3]
        from dataclasses import replace
        smallcfg=replace(cfg,horizon=13,edge_chunk=2)
        model=PhaseModel(smallcfg,slim,ref,'PRF').to(data.device).eval()
        x,t=data.input([data.case_origin]);xn,norm=model.normalize(x)
        with torch.no_grad():
            model.wp.weight.normal_(0,.05);model.wr.weight.normal_(0,.05)
        def indices():
            rg,_=ref.recent(x,t)
            coeff=ref.coefficients(t,rg,13,'PRF')
            mask=coeff['mask']
            assert mask[0,1] and not mask[0,0] and mask[11,12] and not mask[12].any()
            assert coeff['r'][:,:,12:].count_nonzero()==0
            for origin in (data.case_origin, int(data.origins['val'][0])):
                for k in (1,12,13):
                    for lag in (0,1,12):
                        p=(k-1-lag)%288
                        assert data.slots_np[origin-288+p]==data.slots_np[origin+k-1-lag]
            
            midnight=int(np.flatnonzero(data.slots_np[data.origins['val']]==0)[0])+int(data.origins['val'][0])
            assert data.slots_np[midnight-1]==287
            return dict(passed=True,midnight_origin=midnight)
        check('clock_midnight_relative_phase_and_availability',indices)
        def gradients():
            maxes={}
            for variant in ('P0','P','R','PR','PRF','PR_equal_height'):
                z=torch.randn(1,data.nodes,288,8,device=data.device,requires_grad=True)
                optimized,_=model.delay(z,x,xn,t,variant)
                explicit=explicit_delay(model,z,x,xn,t,variant)
                forward=close(optimized,explicit)
                probe=torch.randn_like(explicit)
                args=(z,model.wp.weight,model.wr.weight)
                ga=torch.autograd.grad((optimized*probe).sum(),args,retain_graph=True,allow_unused=True)
                gb=torch.autograd.grad((explicit*probe).sum(),args,allow_unused=True)
                errors=[]
                for param,a,b in zip(args,ga,gb):
                    a=torch.zeros_like(param) if a is None else a
                    b=torch.zeros_like(param) if b is None else b
                    errors.append(close(a,b))
                maxes[variant]=dict(forward_max=forward,gradient_max=max(errors))
            return dict(passed=True,variants=maxes)
        check('literal_vs_optimized_forward_and_Z_WP_WR_gradients',gradients)
        def zero_height():
            z=torch.randn(1,data.nodes,288,8,device=data.device)
            
            a,_=model.delay(z,x,xn,t,'P')
            old=ref.periodic.clone();ref.periodic.mul_(.1)
            b,_=model.delay(z,x,xn,t,'P')
            height=close(b,.1*a,atol=2e-6)
            ref.periodic.zero_();zeros,_=model.delay(z,x,xn,t,'P')
            assert zeros.count_nonzero()==0
            ref.periodic.copy_(old)
            isolated=torch.bincount(slim.edges[:,1],minlength=data.nodes)==0
            assert a[:,isolated].count_nonzero()==0
            return dict(passed=True,height_scaling_max=height)
        check('zero_grain_isolated_nodes_and_height',zero_height)
        full=PhaseModel(cfg,data,reference,'PRF').to(data.device).eval()
        baseline=PhaseModel(cfg,data,reference,'F').to(data.device).eval()
        full.refresh_graph(data.origins['train'][:8],case_slot=int(data.slots_np[data.case_origin+1]))
        baseline.load_state_dict(full.state_dict())
        def initial():
            with torch.no_grad():
                diff=close(full(x,t),baseline(x,t),atol=1e-6,rtol=1e-6)
                xn,_=full.normalize(x)
                whole,_,_=full.encode(xn,t)
                part,_,_=full.encode(xn,t,length=min(cfg.horizon,96))
                prefix=close(whole[:,:,:part.shape[2]],part,atol=1e-6,rtol=1e-5)
            return dict(passed=True,zero_projection_raw_difference=diff,full_Z_prefix_difference=prefix)
        check('shared_initialization_and_full_phase_prefix',initial)
        def causal():
            raw_copy=data.tensor.clone()
            with torch.no_grad():
                y=full(x,t)
                
                data.tensor[int(t[0]):]=torch.rand_like(data.tensor[int(t[0]):])*10000
                x2,t2=data.input([int(t[0])]);y2=full(x2,t2)
                diff=close(y,y2,atol=0,rtol=0)
                data.tensor.copy_(raw_copy)
            return dict(passed=True,raw_prediction_max_difference=diff,reference_frozen=True)
        check('future_raw_erasure_invariance',causal)
        def step():
            full.train();optimizer=torch.optim.Adam(full.parameters(),lr=.001,weight_decay=.0001)
            x,y,t=data.batch([data.case_origin],cfg.horizon)
            tracked={name:p for name,p in full.named_parameters() if name in ('embed.weight','anchors','wp.weight','wr.weight','role_q.weight','role_k.weight')}
            before={name:p.detach().clone() for name,p in tracked.items()}
            loss(full(x,t),y,data.std).backward()
            info={name:dict(grad_is_none=p.grad is None,grad_norm=None if p.grad is None else p.grad.norm().item()) for name,p in tracked.items()}
            optimizer.step()
            for name,p in tracked.items():info[name]['update_max']=(p.detach()-before[name]).abs().max().item()
            assert info['embed.weight']['update_max']>0 and info['anchors']['update_max']>0
            assert info['wp.weight']['update_max']>0
            for key in ('role_q.weight','role_k.weight'):assert info[key]['grad_is_none'] and info[key]['update_max']==0
            return dict(passed=True,parameters=info)
        check('joint_step_and_independent_role_gradient_audit',step)
        report['status']='passed'
    except Exception as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        write_json(directory/'audit.json',report)
        raise
    write_json(directory/'audit.json',report)
    return report
