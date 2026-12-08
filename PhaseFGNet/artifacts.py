import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from utils.experiment_manager import (FOLDERS, METRICS, calculate, metric_terms,
    write_detail, write_csv, write_json, write_npz, sha256, save_checkpoint,
    rng_state, restore_rng, save_curves, cpu_peak)


def directories(path):
    for name in FOLDERS:
        (path / name).mkdir(parents=True, exist_ok=True)


def summary_csv(path, rows):

    import numpy as np
    if not rows:
        return
    write_csv(path / 'seed_results.csv', rows)
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ('horizon', 'variant', 'stage', 'split'))
        groups.setdefault(key, []).append(row)
    result = []
    for key, values in groups.items():
        for metric in METRICS:
            data = np.array([v[metric] for v in values], dtype=float)
            result.append(dict(zip(('horizon', 'variant', 'stage', 'split'), key),
                metric=metric, mean=float(data.mean()), std=float(data.std(ddof=1)) if len(data)>1 else None,
                valid_seeds=len(data), std_ddof=1))
    write_csv(path / 'mean_std_summary.csv', result)
