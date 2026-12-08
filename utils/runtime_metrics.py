import json
import time
from pathlib import Path

import torch


def parameter_summary(model):
    parameters = list(model.parameters())  
    return dict(total_parameters=sum(p.numel() for p in parameters),
                trainable_parameters=sum(p.numel() for p in parameters if p.requires_grad),
                parameter_size_mib=sum(p.numel()*p.element_size() for p in parameters)/1024**2)


class RuntimeMetrics:
    def __init__(self, model, device, args):
        self.devices = []
        if device.type == 'cuda':
            self.devices = list(model.device_ids) if isinstance(model, torch.nn.DataParallel) else [device]
        self.info = dict(parameter_summary(model), device=str(device),
                         torch_version=torch.__version__, batch_size=args.batch_size,
                         torch_num_threads=torch.get_num_threads(), use_amp=args.use_amp,
                         seq_len=args.seq_len, pred_len=args.pred_len, nodes=args.enc_in,
                         max_train_batches=getattr(args, 'max_train_batches', 0),
                         max_eval_batches=getattr(args, 'max_eval_batches', 0),
                         sample_definition='one input window across ALL nodes; predicts the entire horizon',
                         cuda_devices=[torch.cuda.get_device_name(d) for d in self.devices])

    def sync(self):
        for device in self.devices:
            torch.cuda.synchronize(device)
        if self.info['device'].startswith('mps') and hasattr(torch, 'mps'):
            torch.mps.synchronize()

    def clock(self):
        self.sync()
        return time.perf_counter()

    def reset_peak(self):
        self.sync()
        for device in self.devices:
            torch.cuda.reset_peak_memory_stats(device)

    def peak(self):
        if not self.devices:
            return None
        return {str(d): dict(allocated_mib=torch.cuda.max_memory_allocated(d)/1024**2,
                             reserved_mib=torch.cuda.max_memory_reserved(d)/1024**2)
                for d in self.devices}

    def benchmark_single_sample(self, predict, inputs):

        single = tuple(x[:1] if isinstance(x, torch.Tensor) else x for x in inputs)
        for _ in range(3):
            output = predict(*single)
            del output
        elapsed = []
        for _ in range(5):
            start = self.clock()
            output = predict(*single)
            elapsed.append(self.clock() - start)
            del output
        return dict(inference_latency_per_sample_ms=1000*sum(elapsed)/len(elapsed),
                    latency_repeats_ms=[1000*t for t in elapsed],
                    latency_warmup_runs=3, latency_measured_runs=5, latency_batch_size=1)

    @staticmethod
    def save(path, report):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
