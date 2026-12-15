import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
from PIL import Image

NAME = re.compile(r'^(\d{4})_(\d{3})_(\d{2})\.png$')


def auroc(score, label):
    s = np.asarray(score, np.float64).ravel()
    y = np.asarray(label, bool).ravel()
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0 or np.isnan(s).any():
        return np.nan
    order = np.argsort(s, kind='mergesort')
    sv = s[order]
    gid = np.cumsum(np.r_[0, sv[1:] != sv[:-1]])
    cnt = np.bincount(gid)
    ranks = np.empty(len(s))
    ranks[order] = (np.cumsum(cnt) - (cnt - 1) / 2.0)[gid]
    return (ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def fpr_at_tpr(score, label, tpr=0.95):
    s = np.asarray(score, np.float64)
    y = np.asarray(label, bool)
    pos, neg = np.sort(s[y]), s[~y]
    if len(pos) == 0 or len(neg) == 0 or np.isnan(s).any():
        return np.nan
    return float((neg >= pos[int(np.floor((1 - tpr) * len(pos)))]).mean())


def tiles(arr, T):
    return [arr[:T, i * T:(i + 1) * T] for i in range(arr.shape[1] // T)]


def background_fraction(grays, T):
    ts = [np.array([((x >= 250) | (x <= 5)).mean() for x in tiles(g, T)]) for g in grays]
    n = min(len(t) for t in ts)
    return np.mean([t[:n] for t in ts], axis=0)


def read(path, mode):
    return np.asarray(Image.open(path).convert(mode))


def aitex_strips(root):
    groups = []
    for pattern in ('NODefect_images/*/*.png', 'Defect_images/*.png'):
        d = defaultdict(list)
        for p in sorted(glob.glob(os.path.join(root, pattern))):
            m = NAME.match(os.path.basename(p))
            if m:
                d[m.group(3)].append(p)
        groups.append(d)
    return groups


def load_mask(root, strip_path):
    stem = os.path.splitext(os.path.basename(strip_path))[0]
    files = glob.glob(os.path.join(root, 'Mask_images', stem + '_mask*.png'))
    if not files:
        return None
    return np.logical_or.reduce([read(f, 'L') > 127 for f in files])


def list_category(root, cat):
    refs = sorted(glob.glob(os.path.join(root, cat, 'train', 'good', '*.*')))
    tests = [(d, p) for d in sorted(os.listdir(os.path.join(root, cat, 'test')))
             for p in sorted(glob.glob(os.path.join(root, cat, 'test', d, '*.*')))]
    return refs, tests


def tile_key(d, path):
    return f'{d}/{os.path.basename(path)}'


def read_mask(root, cat, key, size):
    d, name = key.split('/', 1)
    if d == 'good':
        return np.zeros((size, size), bool)
    path = os.path.join(root, cat, 'ground_truth', d, os.path.splitext(name)[0] + '_mask.png')
    return np.asarray(Image.open(path).convert('L').resize((size, size), Image.NEAREST)) > 127


def score_records(cat, method, shots, keys, scores):
    return [{'category': cat, 'method': method, 'shots': shots, 'key': k, 'label': int(k.split('/')[0] != 'good'),
             'type': k.split('/')[0], 'score': float(s)} for k, s in zip(keys, scores)]


def time_record(cat, method, shots, **fields):
    return {'category': cat, 'method': method, 'shots': shots, 'key': '__time__', **fields}


def save_scores(path, source, meta, records):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({'source': source, 'meta': meta, 'records': records}, f, ensure_ascii=False)
    print('оценки снимков сохранены в', path)


def load_records(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)['records']
    except Exception:
        return None


def tile_scores(records, method, shots=None):
    out = {}
    for r in records:
        if r.get('key') == '__time__' or r.get('method') != method:
            continue
        if shots is not None and r.get('shots') is not None and int(r['shots']) != shots:
            continue
        out.setdefault(r['category'], {})[r['key']] = (int(r['label']), float(r['score']))
    return out


def time_records(records, method):
    return {r['category']: r for r in records if r.get('key') == '__time__' and r.get('method') == method}


def category_metric(records, method, shots=None, metric=auroc):
    out = {}
    for c, d in sorted(tile_scores(records, method, shots).items()):
        lab = [v[0] for v in d.values()]
        out[c] = (metric([v[1] for v in d.values()], lab), sum(lab), len(lab) - sum(lab))
    return out
