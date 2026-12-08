import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import json
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import torch
from .artifacts import ROOT,directories,write_json,write_csv,write_npz,summary_csv,sha256
from .config import Config
from .data import TrafficData
from .grains import Reference
from .manager import Experiment,evaluate,runtime
from .audit import run_audit
from .predictions import PredictionReader
from .durable_log import install


@torch.inference_mode()
def diagnostics(model,data,run):
    x,t=data.input([data.case_origin]);_,trace=model(x,t,diagnostics=True)
    nodes=np.unique(data.edges_np[data.case_edge]);edges=np.arange(min(8,len(data.edges_np)))
    steps=np.unique([0,min(11,model.cfg.horizon-1),model.cfg.horizon-1])
    enc=trace['encoder'];delay=trace['delay'];arr=lambda v:v.detach().cpu().numpy()
    selected=delay['w'][0,edges][:,steps];lag=torch.arange(model.cfg.max_lag+1,device=x.device)
    center=(selected*lag).sum(-1);spread=(selected*(lag-center[...,None]).square()).sum(-1).sqrt()
    write_npz(run/'diagnostics/full_model_case.npz',origin=np.array(data.case_origin),nodes=nodes,edges=edges,steps=steps,
        Z=arr(trace['Z'][:,nodes]),A=arr(trace['A'][:,nodes]),sender_attention=arr(enc['sender_attention'][:,nodes]),
        receiver_attention=arr(enc['receiver_attention'][:,nodes]),
        cross_phase_attention=arr(enc['receiver_attention'][:,nodes]@enc['sender_attention'][:,nodes]),
        P=arr(delay['p'][0,edges][:,steps]),R=arr(delay['r'][0,edges][:,steps]),
        weights=arr(selected),height=arr(delay['rho'][0,edges][:,steps]),
        historical_contribution=arr(delay['ap'][0,edges][:,steps]),current_contribution=arr(delay['ar'][0,edges][:,steps]),
        center=arr(center),spread=arr(spread),semantic_message=arr(trace['M_sem'][:,nodes]),delay_message=arr(trace['M_delay'][:,nodes]))
    write_json(run/'diagnostics/full_model_case.json',dict(checkpoint_sha256=sha256(run/'checkpoints/best.pt'),
        origin=data.case_origin,selection='first valid07:50 cutoff; deterministic nodes/edges/steps; no error-based selection',
        cross_seed_stability='not estimable: one seed',center_units='5-minute lag slots',
        spread='weighted standard deviation; all-zero support yields zero center/spread with height zero',
        reference_archive='dataset reference/reference.npz contains full physical-edge/phase/lag periodic evidence'))


def verify_prediction(run,data,split,expected):
    reader=PredictionReader(run);origins=[]
    for name in reader.manifest['parts']:
        with np.load(run/'predictions'/name) as p:origins.extend(p['origin'].tolist())
    assert origins==list(map(int,expected))
    assert reader.manifest['split']==split
    for name in (reader.manifest['parts'][0],reader.manifest['parts'][-1]):
        a=reader.read(name);h=a['prediction'].shape[1];ix=a['origin'][:,None]+np.arange(h)
        np.testing.assert_array_equal(a['truth'],data.raw[ix])
        np.testing.assert_array_equal(a['timestamps'],data.timestamps[ix])
        np.testing.assert_array_equal(a['residual'],a['prediction']-a['truth'])
        np.testing.assert_array_equal(a['valid_mask'],np.isfinite(a['truth'])&(a['truth']>=1e-4))
        assert ix.min()>=data.bounds[split][0] and ix.max()<data.bounds[split][1]


def collect(root):
    rows=[]
    for path in root.glob('*/runs/*/seed*/full/PRF/metrics/final_results.json'):
        rows.extend(json.loads(path.read_text(encoding='utf-8')))
    if rows:
        write_csv(root/'metrics/results.csv',rows)
        write_csv(root/'metrics/seed_results.csv',rows)
        for ds in sorted({x['dataset'] for x in rows}):
            summary_csv(root/ds/'metrics',[x for x in rows if x['dataset']==ds])
    lines=['# 完整 I123：六数据集×六预测长度','',
        '单种子2026；只训练PRF。验证集选模后一次最终测试；参数来源见experiment_plan.json。',
        '历史最优参数来自不同I1/I12设置，仅作为迁移预设，不代表当前I123已验证最优。',
        '', '|数据集|H|历史天数|集合|MAE|RMSE|MAPE %|SMAPE %|','|---|---:|---:|---|---:|---:|---:|---:|']
    for r in sorted(rows,key=lambda x:(x['dataset'],x['horizon'],x['split'])):
        lines.append(f'|{r["dataset"]}|{r["horizon"]}|{r["history_days"]}|{r["split"]}|{r["MAE"]:.6f}|{r["RMSE"]:.6f}|{r["MAPE"]:.6f}|{r["SMAPE"]:.6f}|')
    lines+=['','预测采用共享真值与无损float32分片；读取phase_i123_full.predictions.PredictionReader。测试预测位于各组evaluation_test/predictions。',
        'PEMS-BAY原始日历标签有一小时跳跃；包含该缺口的历史或目标窗口已排除，未插值或伪造观测。']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path)
    p.add_argument('--smoke',action='store_true');p.add_argument('--device',default='cuda:0')
    p.add_argument('--datasets',nargs='+',choices=['PEMS03','PEMS04','PEMS07','PEMS08','METR-LA','PEMS-BAY']);p.add_argument('--horizons',nargs='+',type=int,choices=[12,48,96,144,192,288])
    args=p.parse_args();root=args.output.resolve();directories(root)
    lock=root/'suite.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    install(root,'worker')
    try:
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda,'enable_cudnn_sdp'):torch.backends.cuda.enable_cudnn_sdp(False)
        torch.use_deterministic_algorithms(True);device=torch.device(args.device)
        if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(.75,device)
        plan=json.loads((ROOT/'configs/experiment_plan.json').read_text(encoding='utf-8'))
        planfile=root/'experiment_plan.json'
        if planfile.exists():assert json.loads(planfile.read_text(encoding='utf-8'))==plan,'Frozen plan changed'
        else:write_json(planfile,plan)
        snapshot=root/'environment/source';snapshot.mkdir(exist_ok=True)
        for file in Path(__file__).parent.glob('*.py'):
            dest=snapshot/file.name
            if dest.exists() and sha256(dest)!=sha256(file):dest=snapshot/(file.stem+'_'+sha256(file)[:12]+'.py')
            if not dest.exists():shutil.copy2(file,dest)
        write_json(root/'environment/runtime.json',runtime())
        completed=0
        for spec in plan['runs']:
            ds,h=spec['dataset'],spec['horizon']
            if args.datasets and ds not in args.datasets or args.horizons and h not in args.horizons:continue
            datasetroot=root/ds;directories(datasetroot)
            cfg=Config(dataset=ds,horizon=h,history=spec['history_days']*288,train_start=max(5760,spec['history_days']*288),
                batch_size=spec['batch_size'],eval_batch_size=spec['eval_batch_size'])
            run=datasetroot/'runs'/f'H{h:03d}'/'seed2026/full/PRF'
            marker=run/'environment/full_complete.json'
            if marker.exists():
                assert json.loads(marker.read_text())['smoke']==args.smoke, '请使用独立目录分别保存小规模验证和正式实验'
                assert json.loads(marker.read_text())['checkpoint_sha256']==sha256(run/'checkpoints/best.pt')
                completed+=1;continue
            write_json(root/'status.json',dict(state='running',dataset=ds,horizon=h,completed_runs=completed,smoke=args.smoke,pid=os.getpid()))
            data=TrafficData(cfg,device,datasetroot/'audit'/f'H{h:03d}')
            ref=Reference(data,cfg,datasetroot/'reference')
            run_audit(cfg,data,ref,datasetroot/'audit'/f'H{h:03d}'/'implementation')
            experiment=Experiment(datasetroot,cfg,data,ref,'PRF','full',smoke=args.smoke)
            write_json(experiment.directory/'config/parameter_provenance.json',spec)
            model,val=experiment.run()
            checkpoint=sha256(run/'checkpoints/best.pt');testdir=run/'evaluation_test';directories(testdir)
            
            test_origins=data.origins['test'][:8] if args.smoke else data.origins['test']
            started=time.perf_counter();test=evaluate(model,data,test_origins,directory=testdir,save_predictions=True,split='test',checkpoint_path=run/'checkpoints/best.pt')
            assert checkpoint==sha256(run/'checkpoints/best.pt')
            diagnostics(model,data,run)
            verify_prediction(run,data,'val',experiment.validation);verify_prediction(testdir,data,'test',test_origins)
            rows=[]
            for split,metrics in (('val',val),('test',test)):
                rows.append(dict(dataset=ds,horizon=h,history_days=spec['history_days'],seed=2026,stage='full',variant='PRF',split=split,
                    **{k:metrics[k] for k in ('MAE','RMSE','MAPE','SMAPE')},checkpoint_sha256=checkpoint))
            write_json(run/'metrics/final_results.json',rows);summary_csv(run/'metrics',rows)
            for file in (testdir/'metrics').glob('*.csv'):shutil.copy2(file,run/'metrics'/file.name)
            seed_file=run/'metrics/seed.json'
            seed_record=json.loads(seed_file.read_text(encoding='utf-8'));seed_record['test']='evaluated after checkpoint freeze; see final_results.json'
            write_json(seed_file,seed_record)
            write_json(run/'predictions/test_status.json',dict(status='evaluated',directory='../evaluation_test/predictions',checkpoint_sha256=checkpoint))
            write_json(run/'efficiency/test_evaluation.json',dict(seconds=time.perf_counter()-started,scope='test evaluation plus final diagnostics and archive verification'))
            write_json(marker,dict(status='passed',checkpoint_sha256=checkpoint,smoke=args.smoke,validation_windows=len(experiment.validation),test_windows=len(test_origins)))
            completed+=1;collect(root)
            print(f'{ds} H{h} complete: val MAE={val["MAE"]:.6f}; test MAE={test["MAE"]:.6f}',flush=True)
            del model,experiment,ref,data
            if device.type=='cuda':torch.cuda.empty_cache()
        collect(root);write_json(root/'status.json',dict(state='complete',completed_runs=completed,smoke=args.smoke))
    except Exception as exc:
        import traceback
        write_json(root/'status.json',dict(state='failed',error=repr(exc),traceback=traceback.format_exc()))
        raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
