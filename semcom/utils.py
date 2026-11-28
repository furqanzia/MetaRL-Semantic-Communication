from __future__ import annotations
import csv, json, random, platform, os
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch


def seed_all(seed, threads=2):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device_for(value):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if value == 'auto' else torch.device(value)


def sync(device):
    if torch.device(device).type == 'cuda': torch.cuda.synchronize(device)


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def append_csv(path, rows):
    if not rows: return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]));
        if not exists: w.writeheader()
        w.writerows(rows)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def environment(device):
    return dict(python=platform.python_version(), platform=platform.platform(),
                torch=str(torch.__version__), numpy=np.__version__, device=str(device),
                gpu=torch.cuda.get_device_name(device) if torch.device(device).type=='cuda' else None,
                cuda=torch.version.cuda, precision='float32', threads=torch.get_num_threads())


def atomic_save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); torch.save(obj, tmp); os.replace(tmp, path)


def load_checkpoint(path, device='cpu'):
    # Only load locally generated, trusted checkpoints. Python pickle is unsafe for untrusted files.
    return torch.load(path, map_location=device, weights_only=False)

@contextmanager
def temporary_seed(seed, device):
    devices = [torch.device(device).index or torch.cuda.current_device()] if torch.device(device).type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices: torch.cuda.manual_seed(seed)
        yield
