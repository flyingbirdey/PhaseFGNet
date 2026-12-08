import copy
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from .artifacts import (ROOT, METRICS, directories, write_json, write_csv, write_npz,
    save_checkpoint, sha256, rng_state, restore_rng, calculate, metric_terms, write_detail,
    save_curves, summary_csv, cpu_peak)
from .model import PhaseModel
from .protocol import architecture_constants
from .predictions import ensure_shared, write_part


class TrainingPaused(RuntimeError):
    pass


def sync():
    if torch.cuda.is_available():torch.cuda.synchronize()


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def runtime():
    try:
        import psutil
        memory=dict(cpu_peak_bytes=int(psutil.Process().memory_info().peak_wset) if os.name=='nt' else int(psutil.Process().memory_info().rss))
    except (ImportError,AttributeError):
        value,scope=cpu_peak()
        memory=dict(cpu_peak_bytes=value,cpu_peak_scope=scope)
    if sys.platform.startswith('linux'):
        import resource
        memory=dict(cpu_peak_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,cpu_peak_scope='进程生命周期内最大RSS')
    cpu_name=platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER','unknown')
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu_name=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    from types import SimpleNamespace
    try:
        commit=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True)
    except FileNotFoundError:
        commit=SimpleNamespace(stdout='',returncode=1)
    import shlex
    command=subprocess.list2cmdline([sys.executable,*sys.argv]) if os.name=='nt' else shlex.join([sys.executable,*sys.argv])
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.GetCommandLineW.restype=ctypes.c_wchar_p
        command=ctypes.windll.kernel32.GetCommandLineW()
    return dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cpu=cpu_name,
        command=command,git_commit=commit.stdout.strip() if commit.returncode==0 else None,
        source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for folder in ('phase_i123_full','utils') for p in (ROOT/folder).glob('*.py')},
        precision='FP32; AMP/TF32 off; math SDPA',**memory)


def loss(pred,truth,std,target_min=None):
    valid=torch.isfinite(truth)
    if target_min is not None:valid=valid & (truth>=target_min)
    safe_truth=torch.where(valid,truth,pred.detach())
    return torch.where(valid,(pred-safe_truth).abs(),0).sum()/valid.sum().clamp_min(1)/std.mean()


@torch.inference_mode()
def evaluate(model,data,origins,*,directory=None,save_predictions=False,split='val',checkpoint_path=None):
    model.eval();h=model.cfg.horizon
    leads=np.zeros((h,5),dtype=np.float64);nodes=np.zeros((data.nodes,5),dtype=np.float64)
    dates={};clock=np.zeros((6,5),dtype=np.float64);loss_total=0.;count=0
    parts=[]
    storage=ensure_shared(directory,data) if save_predictions else {}
    for offset in range(0,len(origins),model.cfg.eval_batch_size):
        sample=origins[offset:offset+model.cfg.eval_batch_size]
        x,truth,t=data.batch(sample,h)
        output=model(x,t);pred=output.clamp_min(0)
        finite=torch.isfinite(truth)
        loss_total+=torch.where(finite,(output-truth).abs(),0).sum().item()/data.std.mean().item()
        count+=finite.sum().item()
        terms=metric_terms(pred,truth)
        lead_terms=torch.stack([term.sum((0,2)) for term in terms],-1).double().cpu().numpy()
        leads+=lead_terms
        nodes+=torch.stack([term.sum((0,1)) for term in terms],-1).double().cpu().numpy()
        if directory is not None:
            by_position=torch.stack([term.sum(2) for term in terms],-1).double().cpu().numpy()
            stamps=data.timestamps[sample[:,None]+np.arange(h)[None]]
            days=stamps.astype('datetime64[D]')
            slots=data.slots_np[sample[:,None]+np.arange(h)[None]]//48
            for day in np.unique(days):
                key=str(day);dates[key]=dates.get(key,np.zeros(5))+by_position[days==day].sum(0)
            for s in range(6):clock[s]+=by_position[slots==s].sum(0)
        if save_predictions:
            file=f'part_{len(parts):04d}.npz'
            write_part(directory/'predictions'/file,sample,pred.cpu().numpy())
            parts.append(file)
    result=dict(calculate(leads.sum(0)),loss=loss_total/count,windows=len(origins))
    if not all(result[m] is not None and math.isfinite(result[m]) for m in METRICS):
        raise FloatingPointError('Invalid evaluation metrics')
    if directory is not None:
        write_detail(directory/'metrics',split,leads,nodes)
        custom=[]
        for lo,hi in ((1,12),(13,48),(49,96),(97,192),(193,288)):
            if lo<=h:custom.append(dict(start=lo,end=min(hi,h),**calculate(leads[lo-1:min(hi,h)].sum(0))))
        write_csv(directory/'metrics'/f'{split}_mechanism_intervals.csv',custom)
        write_csv(directory/'metrics'/f'{split}_target_dates.csv',[dict(date=day,**calculate(v)) for day,v in sorted(dates.items())])
        write_csv(directory/'metrics'/f'{split}_clock_blocks.csv',[dict(slot_start=s*48,slot_end=(s+1)*48,**calculate(v)) for s,v in enumerate(clock)])
        if save_predictions:
            write_json(directory/'predictions/manifest.json',dict(split=split,parts=parts,axes=['sample','lead','node'],
                units=data.manifest['units'],residual='clipped prediction minus raw truth',mask='finite truth and truth>=1e-4',
                evaluation_scope='selected checkpoint frozen before this evaluation',checkpoint_hash=sha256(checkpoint_path or directory/'checkpoints/best.pt'),**storage))
    return result


class Experiment:
    def __init__(self,root,cfg,data,reference,variant,stage,smoke=False):
        self.cfg,self.data,self.reference,self.variant,self.stage=cfg,data,reference,variant,stage
        self.directory=root/'runs'/f'H{cfg.horizon:03d}'/f'seed{cfg.seed}'/stage/variant
        self.smoke=smoke
        directories(self.directory)
        write_json(self.directory/'config/architecture_constants.json',architecture_constants())
        self.origins=data.origins['train'][:8] if smoke else data.origins['train']
        self.selection=data.selection[:8] if smoke else data.selection
        self.validation=data.origins['val'][:8] if smoke else data.origins['val'][::cfg.final_validation_stride]

    def run(self,warm_start=None):
        cfg,data=self.cfg,self.data;folder=self.directory
        epochs=1 if self.smoke else cfg.max_epochs
        minimum=0 if self.smoke else cfg.min_epochs
        config=dict(model=cfg.dictionary(),data=data.manifest,variant=self.variant,stage=self.stage,
            epochs=epochs,minimum_epochs=minimum,early_stop_patience=12,
            scheduler=dict(kind='ReduceLROnPlateau',factor=.5,patience=1),
            warm_start=str(warm_start) if warm_start else None,warm_start_hash=sha256(warm_start) if warm_start else None,
            selection='validation masked MAE; earliest exact tie; epoch0 included',
            optimizer_state='fresh Adam, full PRF trained from random initialization; no baseline warm start',
            training_loss=('raw MAE/all finite targets including zero, no clip; divided by mean train node std' if cfg.train_target_min is None else
                f'raw MAE/finite truth>={cfg.train_target_min}; no clip; divided by mean train node std'),
            metrics='finite truth>=1e-4; prediction clipped to zero; MAE RMSE MAPE SMAPE; percentages',
            smoke=self.smoke)
        cfgfile=folder/'config/effective.json'
        if cfgfile.exists() and __import__('json').loads(cfgfile.read_text(encoding='utf-8'))!=config:
            raise RuntimeError('Configuration changed; use independent output directory')
        write_json(cfgfile,config)
        seed_all(cfg.seed)
        model=PhaseModel(cfg,data,self.reference,self.variant).to(data.device)
        completed=folder/'metrics/seed.json'
        finish_files=('training/final.json','training/curves.png','diagnostics/semantic_graph.npz','efficiency/runtime.json')
        if completed.exists() and all((folder/name).exists() for name in finish_files):
            saved=torch.load(folder/'checkpoints/best.pt',map_location=data.device,weights_only=False)
            model.load_state_dict(saved['model']);model.prototype_trace=saved['prototype_trace'];model.eval()
            metrics=__import__('json').loads(completed.read_text(encoding='utf-8'))
            if not (folder/'diagnostics/role_training_changes.json').exists():
                self.save_graph_diagnostics(model)
            efficiency_file=folder/'efficiency/runtime.json'
            if efficiency_file.exists():
                efficiency=__import__('json').loads(efficiency_file.read_text(encoding='utf-8'))
                if isinstance(efficiency.get('cpu_peak_bytes'),list):
                    efficiency['cpu_peak_bytes'],efficiency['cpu_peak_scope']=efficiency['cpu_peak_bytes']
                if efficiency.get('cpu_peak_bytes') is None:
                    efficiency['cpu_peak_reason']='Initial baseline worker did not expose peak_wset; that process has exited, so its peak cannot be reconstructed.'
                    write_json(efficiency_file,efficiency)
            print(f'H{cfg.horizon} {self.stage}/{self.variant}: restored completed run',flush=True)
            return model,dict(horizon=cfg.horizon,variant=self.variant,stage=self.stage,split='val',seed=cfg.seed,
                **{k:metrics[k] for k in METRICS},best_epoch=metrics['best_epoch'],checkpoint_hash=sha256(folder/'checkpoints/best.pt'))
        write_json(folder/'environment/runtime.json',runtime())
        if warm_start:
            init=torch.load(warm_start,map_location=data.device,weights_only=False)
            model.load_state_dict(init['model'],strict=True)
            model.prototype_trace=init['prototype_trace']
        optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=1)
        write_json(folder/'config/optimizer_scheduler_actual.json',dict(optimizer='Adam',optimizer_defaults=optimizer.defaults,
            scheduler='ReduceLROnPlateau',scheduler_options={key:getattr(scheduler,key) for key in
                ('mode','factor','patience','threshold','threshold_mode','cooldown','min_lrs','eps')}))
        start_epoch=1;history=[];best=float('inf');best_epoch=0;stale=0
        wall_start=time.perf_counter()
        def state(epoch):
            return dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                rng=rng_state(),epoch=epoch,best_mae=best,best_epoch=best_epoch,stale=stale,history=history,
                prototype_trace=model.prototype_trace,config=config,epoch0_metrics=epoch0)
        last=folder/'checkpoints/last.pt'
        if last.exists():
            
            saved=torch.load(last,map_location='cpu',weights_only=False)
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
            restore_rng(saved['rng']);history=saved['history'];best=saved['best_mae'];best_epoch=saved['best_epoch'];stale=saved['stale']
            start_epoch=saved['epoch']+1;model.prototype_trace=saved['prototype_trace'];epoch0=saved['epoch0_metrics']
        else:
            if not warm_start:model.refresh_graph(self.origins,case_slot=int(data.slots_np[data.case_origin+1]))
            epoch0=evaluate(model,data,self.selection)
            best=epoch0['MAE']
            write_json(folder/'metrics/epoch0.json',epoch0)
            save_checkpoint(folder/'checkpoints/best.pt',state(0));save_checkpoint(last,state(0))
        graph_seconds=[];grad_audit={}
        for epoch in range(start_epoch,epochs+1):
            pause_file=getattr(self,'pause_file',None)
            if pause_file is not None and pause_file.exists():
                raise TrainingPaused(f'Paused before epoch {epoch}; resume from checkpoints/last.pt')
            if epoch>minimum and stale>=12:break
            model.train();sync();start=time.perf_counter()
            if data.device.type=='cuda':torch.cuda.reset_peak_memory_stats()
            gs=time.perf_counter();model.refresh_graph(self.origins,case_slot=int(data.slots_np[data.case_origin+1]));sync()
            graph_seconds.append(time.perf_counter()-gs)
            losses=0.;samples=0
            order=np.random.default_rng(cfg.seed+1009*epoch).permutation(self.origins)
            lr=optimizer.param_groups[0]['lr']
            for offset in range(0,len(order),cfg.batch_size):
                x,y,t=data.batch(order[offset:offset+cfg.batch_size],cfg.horizon)
                optimizer.zero_grad(set_to_none=True)
                prediction=model(x,t);objective=loss(prediction,y,data.std,cfg.train_target_min)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip,error_if_nonfinite=True)
                if offset==0:
                    selected={name:p for name,p in model.named_parameters() if name in ('role_q.weight','role_k.weight','anchors','embed.weight','wp.weight','wr.weight')}
                    before={name:p.detach().clone() for name,p in selected.items()}
                    grad_audit={name:dict(requires_grad=p.requires_grad,grad_is_none=p.grad is None,
                        grad_norm=None if p.grad is None else p.grad.norm().item()) for name,p in selected.items()}
                optimizer.step()
                if offset==0:
                    for name,p in selected.items():grad_audit[name]['step_max_abs_change']=(p.detach()-before[name]).abs().max().item()
                    write_json(folder/'diagnostics/gradient_audit.json',dict(epoch=epoch,parameters=grad_audit,
                        role_note='Independent role projections have no prediction-gradient path through no_grad prototypes/TopK; no auxiliary loss added'))
                losses+=objective.item()*len(t);samples+=len(t)
            train_seconds=time.perf_counter()-start
            val_start=time.perf_counter();validation=evaluate(model,data,self.selection);sync()
            val_seconds=time.perf_counter()-val_start
            scheduler.step(validation['MAE'])
            if validation['MAE']<best:best,best_epoch,stale=validation['MAE'],epoch,0
            elif epoch>minimum:stale+=1
            history.append(dict(epoch=epoch,train_loss=losses/samples,val_loss=validation['loss'],
                val_MAE=validation['MAE'],val_RMSE=validation['RMSE'],val_MAPE=validation['MAPE'],val_SMAPE=validation['SMAPE'],
                learning_rate=lr,seconds=time.perf_counter()-start,graph_seconds=graph_seconds[-1],train_seconds=train_seconds,
                selection_seconds=val_seconds,best_epoch=best_epoch,early_stopping_counter=stale,
                gpu_peak_bytes=torch.cuda.max_memory_allocated() if data.device.type=='cuda' else None))
            save_checkpoint(last,state(epoch))
            if best_epoch==epoch:save_checkpoint(folder/'checkpoints/best.pt',state(epoch))
            write_csv(folder/'training/epochs.csv',history)
            print(f'H{cfg.horizon} {self.stage}/{self.variant} epoch {epoch}/{epochs} valMAE={validation["MAE"]:.6f} best={best_epoch} seconds={history[-1]["seconds"]:.2f}',flush=True)
        pause_file=getattr(self,'pause_file',None)
        if pause_file is not None and pause_file.exists():
            raise TrainingPaused('Paused after final training checkpoint, before full validation')
        saved=torch.load(folder/'checkpoints/best.pt',map_location=data.device,weights_only=False)
        model.load_state_dict(saved['model']);model.prototype_trace=saved['prototype_trace'];model.eval()
        evaluation_start=time.perf_counter()
        metrics=evaluate(model,data,self.validation,directory=folder,save_predictions=True)
        eval_seconds=time.perf_counter()-evaluation_start
        efficiency=self.benchmark(model)
        efficiency.update(total_run_seconds=time.perf_counter()-wall_start,training_seconds=sum(r['seconds'] for r in history),
            epoch_seconds_mean=float(np.mean([r['seconds'] for r in history])) if history else None,
            graph_seconds_total=sum(r['graph_seconds'] for r in history),full_validation_seconds=eval_seconds,
            reference_precompute_seconds=self.reference.seconds,
            peak_gpu_allocated_bytes=max((r['gpu_peak_bytes'] or 0 for r in history),default=0) if data.device.type=='cuda' else None,
            **{k:v for k,v in runtime().items() if k in ('cpu_peak_bytes','cpu','gpu')})
        write_json(folder/'efficiency/runtime.json',efficiency)
        write_json(folder/'metrics/seed.json',dict(metrics,split='val',seed=cfg.seed,best_epoch=best_epoch,
            checkpoint_hash=sha256(folder/'checkpoints/best.pt'),test='not evaluated; development screening'))
        write_json(folder/'training/final.json',dict(best_epoch=best_epoch,completed_epochs=len(history),reached_max_epochs=len(history)==epochs,
            epoch0_best=best_epoch==0,last_epoch=history[-1]['epoch'] if history else 0))
        write_json(folder/'predictions/test_status.json',dict(status='not_evaluated',reason='validation-only screening; no test-driven configuration'))
        if history:save_curves(folder/'training',history)
        self.save_graph_diagnostics(model)
        write_json(folder/'environment/completed.json',dict(status='complete',checkpoint_hash=sha256(folder/'checkpoints/best.pt')))
        return model,dict(horizon=cfg.horizon,variant=self.variant,stage=self.stage,split='val',seed=cfg.seed,
            **{k:metrics[k] for k in METRICS},best_epoch=best_epoch,checkpoint_hash=sha256(folder/'checkpoints/best.pt'))

    @torch.inference_mode()
    def benchmark(self,model):
        results=[]
        for batch in (1,16,32):
            try:
                x,t=self.data.input(self.data.origins['train'][:batch])
                for _ in range(2):model(x,t)
                sync();start=time.perf_counter()
                for _ in range(5):model(x,t)
                sync();seconds=(time.perf_counter()-start)/5
                results.append(dict(batch=batch,seconds=seconds,samples_per_second=batch/seconds,reason=None))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache();results.append(dict(batch=batch,seconds=None,samples_per_second=None,reason='CUDA out of memory'))
        cfg=self.cfg;d=cfg.dim;n=self.data.nodes;p=288;r=cfg.routers;h=cfg.horizon
        mac=n*(p*(cfg.history//288)*d+4*(p+r)*d*d+4*p*r*d+2*p*d*cfg.ffn_hidden+
               4*h*d*d+2*h*cfg.semantic_topk*d+h*d+cfg.recent*d+d*h)
        mac+=n*(p*d*d+p*r*d)+r*d*d+2*p*d
        if self.variant!='F':mac+=n*h*(d*d+3*d)+len(self.data.edges)*h*(cfg.max_lag+1)*(d+3)
        return dict(total_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            active_parameters=sum(p.numel() for p in model.parameters())-(88 if self.variant=='F' else 24 if self.variant in ('P','P0') else 64 if self.variant=='R' else 0),
            active_delay_parameters=0 if self.variant=='F' else (64 if self.variant in ('P','P0') else 24 if self.variant=='R' else 88),
            baseline_reserved_disabled_delay_parameters=88 if self.variant=='F' else 0,
            matrix_flops_per_sample=2*mac,matrix_formula_version=2,flops_scope='analytic matrix multiply-add estimate, 2 FLOPs/MAC; includes live role/TOD projections; excludes graph/ref/recent evidence, softmax/LN/elementwise ops; I3 includes accumulation estimate',
            device=str(self.data.device),used_gpu=self.data.device.type=='cuda',inference=results,
            protocol='FP32 on device; 2 warmups + 5 CUDA-synchronized end-to-end model calls; no disk IO; includes raw-signal R and live Z aggregation')

    @torch.inference_mode()
    def save_graph_diagnostics(self,model):
        folder=self.directory/'diagnostics'
        a=model.prototype_a
        entropy=-(a*a.clamp_min(1e-8).log()).sum(-1)/math.log(self.cfg.routers)
        uniform=torch.full_like(a,1/self.cfg.routers)
        from .model import js_similarity
        data=[]
        for phase in range(288):
            c,r,s=model.similarity(phase)
            for values in (c,r,s):values.fill_diagonal_(-torch.inf)
            content=c.topk(self.cfg.semantic_topk,-1).indices
            role=r.topk(self.cfg.semantic_topk,-1).indices
            full=model.semantic_index[phase]
            overlap_c=(full[...,None]==content[:,None,:]).any(-1).float().mean().item()
            overlap_r=(full[...,None]==role[:,None,:]).any(-1).float().mean().item()
            off=~torch.eye(self.data.nodes,dtype=torch.bool,device=a.device)
            data.append(dict(phase=phase,content_full_topk_overlap=overlap_c,role_full_topk_overlap=overlap_r,
                role_entropy=entropy[phase].mean().item(),role_vs_uniform_JS=(1-js_similarity(a[phase],uniform[phase])).mean().item()*math.log(2),
                role_std=a[phase].std(unbiased=False).item(),content_mean=c[off].mean().item(),content_std=c[off].std().item(),
                role_score_mean=r[off].mean().item(),role_score_std=r[off].std().item()))
        write_csv(folder/'role_and_rank.csv',data)
        sample=np.arange(0,288,36)
        write_npz(folder/'semantic_graph.npz',prototype_Z=model.prototype_z.cpu().numpy(),prototype_A=a.cpu().numpy(),
            topk=model.semantic_index.cpu().numpy(),sampled_phases=sample,
            sampled_scores=np.stack([model.similarity(int(s))[2].cpu().numpy() for s in sample]))
        write_json(folder/'status.json',dict(cross_seed_stability='not estimable: one seed',
            graph='epoch-start training-only prototypes restored from selected checkpoint; not rebuilt after evaluation',
            propagation='disabled' if self.variant=='F' else 'V3 live differentiable feature aggregation'))
        initial=PhaseModel(self.cfg,self.data,self.reference,self.variant).to(self.data.device).eval()
        if self.stage=='joint':
            warm=self.directory.parents[1]/'baseline/F/checkpoints/best.pt'
            initial.load_state_dict(torch.load(warm,map_location=self.data.device,weights_only=False)['model'])
        x,t=self.data.input([self.data.case_origin])
        xn,_=model.normalize(x)
        _,a_final,_=model.encode(xn,t)
        _,a_initial,_=initial.encode(xn,t)
        params=dict(model.named_parameters());before=dict(initial.named_parameters())
        write_json(folder/'role_training_changes.json',dict(signature_max_change=float((a_final-a_initial).abs().max()),
            parameters={name:dict(max_change=float((params[name]-before[name]).abs().max()),
                l2_change=float((params[name]-before[name]).norm())) for name in ('role_q.weight','role_k.weight','anchors','embed.weight')},
            interpretation='signature can change through shared E/Router; independent role projections have no prediction gradient'))
