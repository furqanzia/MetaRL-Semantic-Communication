from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import yaml


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    base = cfg.pop('base', None)
    if base:
        cfg = merge(load_config(path.parent / base), cfg)
    validate(cfg)
    return cfg


def validate(c):
    m, p, t, e = (c[k] for k in ('model','policy','training','evaluation'))
    assert m['d_model'] % m['n_heads'] == 0
    assert m['min_tokens'] <= m['max_tokens']
    assert m['pilots'] >= 2
    assert p['gain_max'] > 0 and 0 <= p['discount'] < 1
    assert p['horizon'] * t['support_trajectories'] >= 2
    assert p['horizon'] * t['query_trajectories'] >= 2
    assert p['horizon'] * e['feedback_trajectories'] >= 2
    assert p['horizon'] * t['joint_trajectories'] >= c['mi']['batch'] >= 2
    assert abs(sum(c['reward']['weights']) - 1) < 1e-6
    if c['mode'] != 'smoke' and c['reward']['metric_backend'] != 'sbert':
        raise ValueError('Research runs require the real sentence encoder.')


def digest(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:16]
