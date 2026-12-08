import csv
import hashlib
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from utils.runtime_metrics import parameter_summary


FOLDERS = ('config', 'metrics', 'training', 'efficiency', 'predictions',
           'diagnostics', 'checkpoints', 'environment')
METRICS = ('MAE', 'RMSE', 'MAPE', 'SMAPE')
MIN_TARGET = 1e-4
INTERVAL_ENDS = (12, 24, 48, 96, 144, 288, 360, 432, 576)


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows, *, snapshot_if_locked=False):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        tmp.replace(path)
    except PermissionError as error:
        if not snapshot_if_locked or getattr(error, 'winerror', None) not in (5, 32, 33) or not path.is_file():
            raise
        
        snapshot = path.with_name(f'{path.stem}.{time.time_ns()}{path.suffix}')
        tmp.replace(snapshot)
        print(f'Summary file in use: saved current results to {snapshot}', flush=True)


def write_npz(path, **arrays):
    tmp = path.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for key, value in arrays.items():
            with archive.open(f'{key}.npy', 'w', force_zip64=True) as member:
                np.lib.format.write_array(member, np.ascontiguousarray(value), allow_pickle=False)
    tmp.replace(path)


def save_checkpoint(path, record):
    tmp = path.with_suffix('.tmp')
    torch.save(record, tmp)
    tmp.replace(path)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'])


@torch.no_grad()
def clip_gradients(parameters, limit, *, recover=False):

    try:
        nn.utils.clip_grad_norm_(parameters, limit, error_if_nonfinite=True)
    except RuntimeError as error:
        if not recover or 'non-finite' not in str(error):
            raise
        grads = [param.grad for param in parameters if param.grad is not None]
        norms = torch.stack([grad.norm(dtype=torch.float64) for grad in grads])
        total = norms.norm()
        if not total.isfinite().item():
            return False
        for grad in grads:
            grad.mul_((limit / (total + 1e-6)).clamp(max=1))
    return True


def windows(series, origins, lookback, horizon):
    t = torch.as_tensor(origins, device=series.x.device)[:, None]
    past = torch.arange(-lookback, 0, device=t.device)
    future = torch.arange(horizon, device=t.device)
    return series.x[t + past], series.y[t + future]


def loss_terms(normalized, truth, mean, std, kind='standardized_mse', huber_delta=1.):
    valid = truth >= MIN_TARGET
    if kind == 'raw_mse_all_finite':
        valid = torch.isfinite(truth)
        error = (normalized.float() * std + mean - truth).square()
    elif kind == 'raw_mae_scaled_all_finite':
        valid = torch.isfinite(truth)
        error = (normalized.float() * std + mean - truth).abs() / std.mean()
    elif kind == 'raw_mae':
        error = (normalized.float() * std + mean - truth).abs()
    elif kind == 'raw_huber':
        error = nn.functional.huber_loss(normalized.float() * std + mean, truth,
                                         reduction='none', delta=huber_delta)
    elif kind == 'standardized_mse':
        error = (normalized.float() - (truth - mean) / std).square()
    else:
        raise ValueError(f'Unknown loss {kind}')
    return torch.where(valid, error, 0).sum(), valid.sum()


def metric_terms(pred, truth):
    valid = truth >= MIN_TARGET
    error = torch.where(valid, (pred - truth).abs(), 0)
    return (error, error.square(), 100 * error / truth.clamp_min(MIN_TARGET),
            200 * error / (pred.abs() + truth.abs()).clamp_min(MIN_TARGET), valid)


def calculate(sums):
    count = int(sums[-1])
    values = [sums[0]/count, math.sqrt(sums[1]/count), sums[2]/count, sums[3]/count] if count else [None]*4
    return dict(zip(METRICS, values), valid_count=count)


def write_detail(directory, split, leads, nodes):
    horizon = len(leads)
    write_csv(directory / f'{split}_per_step.csv',
              [dict(step=i+1, **calculate(row)) for i, row in enumerate(leads)])
    ends = [n for n in INTERVAL_ENDS if n < horizon] + [horizon]
    write_csv(directory / f'{split}_intervals.csv',
              [dict(first=a+1, last=b, **calculate(leads[a:b].sum(0)))
               for a, b in zip([0]+ends[:-1], ends)])
    node_rows = [dict(node=i, **calculate(row)) for i, row in enumerate(nodes)]
    write_csv(directory / f'{split}_per_node.csv', node_rows)
    stats = []
    for metric in METRICS:
        data = np.sort([row[metric] for row in node_rows if row[metric] is not None])
        n = len(data)
        stats.append(dict(metric=metric, valid_nodes=n, mean=float(data.mean()) if n else None,
                          median=float(np.median(data)) if n else None,
                          std_ddof0=float(data.std()) if n else None,
                          worst_10pct_mean=float(data[-math.ceil(.1*n):].mean()) if n else None))
    write_csv(directory / f'{split}_node_summary.csv', stats)


class Predictions:
    def __init__(self, directory, series, origins, horizon, checkpoint_sha):
        self.directory = directory
        start, stop = int(origins[0]), int(origins[-1]) + horizon
        self.parts, self.buffer = [], []
        write_npz(directory / 'index.npz', origins=origins, first_row=start,
                  truth_timeline=series.raw[start:stop], timestamps=series.timestamp[start:stop],
                  node_index=np.arange(series.nodes), sensor_id=series.sensor_id)
        self.meta = dict(axes=['origin', 'lead', 'node'], units=series.manifest['units'],
                         source_clock=series.manifest['timestamp_source'], checkpoint_sha256=checkpoint_sha,
                         horizon=horizon, target_lookup='origin - first_row + zero-based lead',
                         truth='index.npz truth_timeline at target_lookup',
                         timestamp='index.npz timestamps at target_lookup',
                         mask='truth >= 1e-4; applies to all metrics', residual='prediction minus truth, float32',
                         dtype='float32', archive='NPZ DEFLATE level 1; lossless')

    def add(self, pred, truth):
        prediction = pred.cpu().numpy()
        self.buffer.append((prediction, prediction - truth.cpu().numpy()))
        if sum(len(part[0]) for part in self.buffer) >= 32:
            self.flush()

    def flush(self):
        if self.buffer:
            name = f'part_{len(self.parts):04d}.npz'
            pred, residual = (np.concatenate(parts) for parts in zip(*self.buffer))
            write_npz(self.directory / name, prediction=pred, residual=residual)
            self.parts.append(dict(file=name, windows=len(pred)))
            self.buffer.clear()

    def finish(self):
        self.flush()
        write_json(self.directory / 'manifest.json', dict(self.meta, parts=self.parts))


@torch.inference_mode()
def evaluate(model, series, origins, lookback, horizon, batch, detail=None, writer=None,
             loss_kind='standardized_mse', huber_delta=1.):
    model.eval()
    leads = np.zeros((horizon, 5), dtype=np.float64)
    nodes = np.zeros((series.nodes, 5), dtype=np.float64)
    loss = 0.
    loss_count = 0
    for offset in range(0, len(origins), batch):
        x, truth = windows(series, origins[offset:offset+batch], lookback, horizon)
        normalized = model(x)
        pred = (normalized * series.std + series.mean).clamp_min(0)
        loss_sum, valid_loss = loss_terms(normalized, truth, series.mean, series.std, loss_kind, huber_delta)
        loss += loss_sum.item()
        loss_count += valid_loss.item()
        terms = metric_terms(pred, truth)
        leads += torch.stack([term.sum(dim=(0, 2)) for term in terms], -1).cpu().numpy()
        if detail:
            nodes += torch.stack([term.sum(dim=(0, 1)) for term in terms], -1).cpu().numpy()
        if writer:
            writer.add(pred, truth)
    result = calculate(leads.sum(0))
    if result['valid_count'] == 0 or not all(math.isfinite(result[name]) for name in METRICS):
        raise FloatingPointError('Nonfinite metrics or no valid targets')
    if detail:
        write_detail(*detail, leads, nodes)
    return dict(result, loss=loss/loss_count, windows=len(origins))


def save_curves(directory, history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout='constrained')
    for ax, key in zip(axes.flat, ['train_loss', 'val_loss', 'learning_rate', 'val_MAE', 'val_RMSE', 'val_MAPE']):
        ax.plot([row['epoch'] for row in history], [row[key] for row in history], marker='.')
        ax.set(xlabel='Epoch', title=key.replace('_', ' '))
    fig.savefig(directory / 'curves.png', dpi=140)
    plt.close(fig)


def cpu_peak():
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('peak', 'working', 'paged_peak', 'paged',
                                                   'nonpaged_peak', 'nonpaged', 'pagefile', 'pagefile_peak')]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        result = get_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        if result:
            return counters.peak, 'Windows worker lifetime peak working set'
    return None, 'CPU peak working set API unavailable'


@torch.inference_mode()
def efficiency(model, x, history, environment, matrix_flops, inference_protocol=None):
    device = x.device

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    records = []
    requested_batches = (1, 16, 32)
    omission_reason = None
    if isinstance(inference_protocol, dict):
        requested_batches = tuple(inference_protocol.get('batch_sizes', requested_batches))
        omission_reason = inference_protocol.get('omission_reason')
        if any(size not in (1, 16, 32) for size in requested_batches):
            raise ValueError('Inference benchmark batch sizes must be drawn from 1,16,32')
        if set(requested_batches) != {1, 16, 32} and not omission_reason:
            raise ValueError('Omitted inference batch sizes require an explicit reason')
    for size in (1, 16, 32):
        if size not in requested_batches:
            records.append(dict(batch=size, seconds=None, windows_per_second=None, reason=omission_reason))
            continue
        try:
            inputs = x[:1].expand(size, -1, -1).contiguous()
            for _ in range(3):
                model(inputs)
            times = []
            for _ in range(5):
                sync()
                start = time.perf_counter()
                model(inputs)
                sync()
                times.append(time.perf_counter() - start)
            latency = sum(times)/len(times)
            records.append(dict(batch=size, seconds=latency, windows_per_second=size/latency))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            records.append(dict(batch=size, seconds=None, windows_per_second=None, reason='CUDA out of memory'))
    cpu_bytes, cpu_scope = cpu_peak()
    total = sum(row['seconds'] for row in history) if history else None
    gpu = device.type == 'cuda'
    return dict(parameter_summary(model), flops=matrix_flops, training_seconds=total,
                epoch_seconds_mean=total/len(history) if history else None,
                cpu_peak_bytes=cpu_bytes, cpu_peak_scope=cpu_scope,
                training_gpu_peak_allocated_bytes=max((row['gpu_peak_bytes'] for row in history), default=None),
                inference_and_final_evaluation_gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if gpu else None,
                inference=records, inference_protocol=inference_protocol or
                'FP32, inputs on GPU, 3 warmups and 5 synchronized forwards; excludes IO',
                training_timing_scope=('training and validation per epoch, excludes checkpoint and logging'
                                       if history else 'model does not train'),
                gpu_memory_scope='PyTorch allocated memory' if gpu else 'model runs on CPU',
                gpu=environment['gpu'], cpu=environment['cpu'], device=str(device), used_gpu=gpu)


class Experiment:
    def __init__(self, directory, config, environment):
        self.directory = directory
        self.config = config
        self.environment = environment
        for name in FOLDERS:
            (directory / name).mkdir(parents=True, exist_ok=True)
        path = directory / 'config/effective.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8')) != json.loads(json.dumps(config)):
            raise RuntimeError(f'Configuration changed for {directory}')
        write_json(path, config)
        env = directory / 'environment/runtime.json'
        if env.exists():
            prior = json.loads(env.read_text(encoding='utf-8'))
            for key in ('source_sha256', 'python', 'torch', 'cuda', 'gpu', 'cpu', 'platform', 'driver'):
                if prior[key] != environment[key]:
                    raise RuntimeError(f'Resume environment changed ({key}) for {directory}')
            commands = prior['commands']
            if environment['commands'][0] not in commands:
                commands.extend(environment['commands'])
            environment = dict(environment, commands=commands)
        write_json(env, environment)

    def run(self, series, origins, model_factory, flops, diagnostic=None, *, diagnostic_status=None,
            training_forward=None, train_origins_for_epoch=None, epoch_start=None, validation_origins=None):
        run, cfg = self.directory, self.config
        report = run / 'metrics/seed.json'
        if report.exists():
            return json.loads(report.read_text(encoding='utf-8'))
        seed = cfg['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = model_factory().to(series.x.device)
        optimizer_class = torch.optim.AdamW if cfg.get('optimizer') == 'AdamW fused' else torch.optim.Adam
        optimizer = optimizer_class(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'],
                                    eps=cfg.get('optimizer_epsilon', 1e-8), fused=cfg.get('optimizer_fused', True))
        lookback, horizon, batch = cfg['model']['seq_len'], cfg['model']['pred_len'], cfg['batch_size']
        one_cycle = cfg['scheduler'] == 'OneCycleLR'
        plateau = cfg['scheduler'] == 'ReduceLROnPlateau'
        minimum_epochs = cfg.get('minimum_epochs', 0)
        steps_per_epoch = math.ceil(len(origins['train']) / batch)
        loss_kind = cfg.get('loss_kind', 'standardized_mse')
        huber_delta = cfg.get('huber_delta', 1.)
        validation_only = cfg.get('validation_only', False)
        gradient_clip = cfg.get('gradient_clip')
        nonfinite_budget = cfg.get('max_nonfinite_batches_per_epoch', 0)
        if nonfinite_budget and (one_cycle or gradient_clip is None):
            raise ValueError('Gradient recovery requires clipping and an epoch scheduler')
        parameters = list(model.parameters())
        if one_cycle:
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=cfg['learning_rate'], epochs=cfg['epochs'],
                steps_per_epoch=steps_per_epoch,
                **cfg['scheduler_options'])
        elif plateau:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **cfg['scheduler_options'])
        elif cfg['scheduler'] == 'MultiStepLR':
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, **cfg['scheduler_options'])
        elif cfg['scheduler'] == 'warmup_cosine':
            options = cfg['scheduler_options']
            warmup, lr = options['warmup_epochs'], cfg['learning_rate']
            initial_factor, floor = options['initial_lr'] / lr, options['min_lr'] / lr

            def multiplier(epoch):
                if epoch < warmup:
                    return initial_factor + (1 - initial_factor) * epoch / warmup
                return floor + (1 - floor) * (1 + math.cos(math.pi * epoch / cfg['epochs'])) / 2

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=multiplier)
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.)
        last, best = (run / 'checkpoints' / name for name in ('last.pt', 'best.pt'))
        best_mae, best_epoch, stale, history = math.inf, 0, 0, []
        if last.exists():
            state = torch.load(last, map_location='cpu', weights_only=False)
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            best_mae, best_epoch, stale, history = (state[key] for key in ('best_mae', 'best_epoch', 'stale', 'history'))
            restore_rng(state['rng'])
            if nonfinite_budget:
                for row in history:
                    row.setdefault('skipped_nonfinite_batches', 0)

        for epoch in range(len(history)+1, cfg['epochs']+1):
            if epoch > minimum_epochs and stale >= cfg['patience']:
                break
            model.train()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            if epoch_start is not None:
                epoch_start(model, epoch)
            total_loss = total_valid = total_auxiliary = 0.
            skipped = 0
            train_origins = origins['train']
            if train_origins_for_epoch is not None:
                train_origins = train_origins_for_epoch(train_origins, epoch)
                if len(train_origins) != len(origins['train']):
                    raise ValueError('Epoch sampler must preserve the number of optimizer steps')
            if cfg.get('shuffle_seed_stride'):
                order = np.random.default_rng(seed + cfg['shuffle_seed_stride'] * epoch).permutation(train_origins)
            else:
                order = np.random.permutation(train_origins)
            lr = optimizer.param_groups[0]['lr']
            for offset in range(0, len(order), batch):
                x, truth = windows(series, order[offset:offset+batch], lookback, horizon)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['train_bfloat16']):
                    if training_forward is None:
                        normalized = model(x)
                    else:
                        step = (epoch - 1) * steps_per_epoch + offset // batch
                        normalized = training_forward(model, x, truth, step)
                auxiliary = None
                if isinstance(normalized, tuple):
                    normalized, auxiliary = normalized
                numerator, count = loss_terms(normalized, truth, series.mean, series.std, loss_kind, huber_delta)
                loss = numerator / count.clamp_min(1)
                if auxiliary is not None:
                    loss = loss + cfg['auxiliary_loss_weight'] * auxiliary
                    total_auxiliary += auxiliary.detach().item() * count.item()
                loss.backward()
                if gradient_clip is not None and not clip_gradients(
                        parameters, gradient_clip, recover=bool(nonfinite_budget)):
                    skipped += 1
                    if skipped > nonfinite_budget:
                        raise FloatingPointError(f'Exceeded nonfinite gradient budget in epoch {epoch}')
                    optimizer.zero_grad(set_to_none=True)
                    print(f'{run}: skipped nonfinite gradients at epoch {epoch}, batch {offset // batch + 1}',
                          flush=True)
                    continue
                last_lr = optimizer.param_groups[0]['lr']
                optimizer.step()
                if one_cycle:
                    scheduler.step()
                total_loss += numerator.detach().item()
                total_valid += count.item()
            if total_valid == 0 or not math.isfinite(total_loss):
                raise FloatingPointError('Nonfinite training loss or no valid training targets')
            validation = evaluate(model, series, origins['val'] if validation_origins is None else validation_origins,
                                  lookback, horizon, cfg['eval_batch_size'],
                                  loss_kind=loss_kind, huber_delta=huber_delta)
            if plateau:
                scheduler.step(validation['MAE'])
            elif not one_cycle:
                scheduler.step()
            improved = validation['MAE'] < best_mae
            if improved:
                best_mae, best_epoch, stale = validation['MAE'], epoch, 0
            elif epoch > minimum_epochs:
                stale += 1
            history.append(dict(epoch=epoch, train_loss=total_loss/total_valid, val_loss=validation['loss'],
                                val_MAE=validation['MAE'], val_RMSE=validation['RMSE'], val_MAPE=validation['MAPE'],
                                learning_rate=lr, seconds=time.perf_counter()-start, best_epoch=best_epoch,
                                early_stopping_counter=stale, gpu_peak_bytes=torch.cuda.max_memory_allocated()))
            if one_cycle:
                history[-1]['learning_rate_last_batch'] = last_lr
            if cfg.get('record_auxiliary_loss'):
                history[-1]['train_auxiliary_loss'] = total_auxiliary / total_valid
                history[-1]['train_total_objective'] = (total_loss / total_valid +
                    cfg['auxiliary_loss_weight'] * total_auxiliary / total_valid)
            if nonfinite_budget:
                history[-1]['skipped_nonfinite_batches'] = skipped
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         history=history, rng=rng_state(), best_mae=best_mae, best_epoch=best_epoch, stale=stale)
            if improved:
                save_checkpoint(best, state)
            save_checkpoint(last, state)
            write_csv(run / 'training/epochs.csv', history)
            print(f'{run.parent.parent.name}/{run.parent.name}/{run.name} epoch {epoch:02d} '
                  f'val MAE {validation["MAE"]:.6f} ({history[-1]["seconds"]:.1f}s)', flush=True)

        write_csv(run / 'training/epochs.csv', history)
        write_json(run / 'training/final.json', dict(best_epoch=best_epoch, completed_epochs=len(history),
                                                   reached_max_epochs=len(history) == cfg['epochs']))
        save_curves(run / 'training', history)
        model.load_state_dict(torch.load(best, map_location='cpu', weights_only=False)['model'])
        digest = sha256(best)
        torch.cuda.reset_peak_memory_stats()
        validation = evaluate(model, series, origins['val'], lookback, horizon, cfg['eval_batch_size'],
                              detail=(run / 'metrics', 'val'), loss_kind=loss_kind, huber_delta=huber_delta)
        scores_by_split = [('val', validation)]
        if validation_only:
            write_json(run / 'predictions/status.json', dict(reason='Shared pretraining stage evaluates validation only'))
        else:
            writer = Predictions(run / 'predictions', series, origins['test'], horizon, digest)
            test = evaluate(model, series, origins['test'], lookback, horizon, cfg['eval_batch_size'],
                            detail=(run / 'metrics', 'test'), writer=writer, loss_kind=loss_kind, huber_delta=huber_delta)
            writer.finish()
            scores_by_split.append(('test', test))
        x, _ = windows(series, origins['val' if validation_only else 'test'][:1], lookback, horizon)
        write_json(run / 'efficiency/runtime.json', efficiency(model, x, history, self.environment, flops(model, x),
                                                              cfg.get('inference_protocol')))
        if diagnostic:
            diagnostic(model, series, origins['val'][:1], lookback, horizon, run / 'diagnostics', digest)
        else:
            write_json(run / 'diagnostics/status.json', diagnostic_status or dict(phase_routing='sampled on representative configuration',
                       semantic_graph='not present in model', propagation_delay='not present in model'))
        rows = [dict(dataset=series.manifest['name'], horizon=horizon, seed=seed, split=split,
                     best_epoch=best_epoch, checkpoint_sha256=digest, **scores)
                for split, scores in scores_by_split]
        write_json(report, rows)
        return rows

    def evaluate_only(self, series, origins, model, flops, *, diagnostic_status):

        run, cfg = self.directory, self.config
        report = run / 'metrics/seed.json'
        if report.exists():
            return json.loads(report.read_text(encoding='utf-8'))
        lookback, horizon, batch = cfg['model']['seq_len'], cfg['model']['pred_len'], cfg['eval_batch_size']
        writer = Predictions(run / 'predictions', series, origins['test'], horizon, None)
        rows = []
        for split in ('val', 'test'):
            score = evaluate(model, series, origins[split], lookback, horizon, batch,
                             detail=(run / 'metrics', split), writer=writer if split == 'test' else None,
                             loss_kind='raw_mae')
            rows.append(dict(dataset=series.manifest['name'], horizon=horizon, seed=cfg['seed'],
                             split=split, best_epoch=None, checkpoint_sha256=None, **score))
        writer.finish()
        x, _ = windows(series, origins['val'][:1], lookback, horizon)
        write_json(run / 'efficiency/runtime.json', efficiency(model, x, [], self.environment, flops(model, x),
                                                              cfg['inference_protocol']))
        write_json(run / 'training/final.json', dict(applicable=False, reason='model has no training',
                                                   completed_epochs=0, best_epoch=None, reached_max_epochs=None))
        write_json(run / 'checkpoints/status.json', dict(applicable=False, reason='model has no trainable state'))
        write_json(run / 'diagnostics/status.json', diagnostic_status)
        write_json(report, rows)
        return rows


def summarize(root, *, include_seed_std=True):
    rows = [row for file in sorted(root.glob('*/H*/seed*/metrics/seed.json'))
            for row in json.loads(file.read_text(encoding='utf-8'))]
    if not rows:
        return 0
    rows.sort(key=lambda row: (row['dataset'], row['horizon'], row['split'], row['seed']))
    exports = [('seed_results.csv', rows)]
    if include_seed_std:
        groups = {}
        for row in rows:
            key = row['dataset'], row['horizon'], row['split']
            groups.setdefault(key, []).append(row)
        summary = []
        for (dataset, horizon, split), group in groups.items():
            result = dict(dataset=dataset, horizon=horizon, split=split, valid_seeds=len(group), std_ddof=1)
            for metric in METRICS:
                values = [row[metric] for row in group]
                result[metric+'_mean'] = float(np.mean(values))
                result[metric+'_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            summary.append(result)
        exports.append(('mean_std_summary.csv', summary))
    for name, data in exports:
        write_csv(root / 'metrics' / name, data, snapshot_if_locked=True)
        for dataset, horizon in sorted({(row['dataset'], row['horizon']) for row in rows}):
            directory = root / dataset / f'H{horizon:03d}' / 'metrics'
            directory.mkdir(exist_ok=True)
            subset = [row for row in data if (row['dataset'], row['horizon']) == (dataset, horizon)]
            write_csv(directory / name, subset, snapshot_if_locked=True)
    return len(rows)//2
