import glob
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
    if n1 == 0 or n0 == 0:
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
    if len(pos) == 0 or len(neg) == 0:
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
