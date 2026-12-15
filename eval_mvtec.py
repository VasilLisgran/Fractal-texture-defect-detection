import argparse
import os
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from common import auroc, list_category, read_mask, save_scores, score_records, tile_key, time_record


@dataclass
class Params:
    block: int = 16
    stride: int = 4
    smin: float = 0.6
    smax: float = 1.7
    norm: bool = False
    mean_w: float = 0.0
    mean_win: int = 15


VARIANTS = {
    'plain': ('plain', Params()),
    'center': ('affine', Params(smin=1.0, smax=1.0)),
    'light': ('affine', Params(norm=True)),
    'full': ('affine_iso', Params(norm=True, mean_w=0.1)),
}


def windows(g, B, step):
    return sliding_window_view(g, (B, B))[::step, ::step]


def build_bank(refs, B, step, method):
    w = np.concatenate([windows(g, B, step).reshape(-1, B, B) for g in refs])
    if method == 'affine_iso':
        w = np.stack([np.rot90(f, k, (1, 2)) for f in (w, w[:, :, ::-1]) for k in range(4)], 1)
    C = w.reshape(-1, B * B).astype(np.float32)
    if method != 'plain':
        C = C - C.mean(1, keepdims=True)
    return C, (C ** 2).sum(1)


def local_median(a, win):
    w = sliding_window_view(np.pad(a, win // 2, mode='edge'), (win, win))
    return np.median(w.reshape(*a.shape, -1), axis=2)


def paint(grid, shape, B, step):
    m = np.full(shape, np.nan, np.float32)
    o, half = B // 2 - step // 2, step // 2 * 2
    for (i, j), v in np.ndenumerate(grid):
        y, x = i * step + o, j * step + o
        m[y:y + half, x:x + half] = v
    return np.where(np.isnan(m), np.nanmin(m), m)


def score_map(g, bank, method, p, step=None):
    C, V = bank
    B, step = p.block, step or p.stride
    win = windows(g, B, step)
    ny, nx = win.shape[:2]
    R = win.reshape(ny * nx, -1).astype(np.float32)
    n2 = float(B * B)
    sc = np.zeros(len(R), np.float32)
    for s in range(0, len(R), 256):
        r = R[s:s + 256]
        if method == 'plain':
            sc[s:s + 256] = ((r ** 2).sum(1)[:, None] + V[None, :] - 2 * r @ C.T).min(1) / n2
            continue
        rc = r - r.mean(1, keepdims=True)
        cov = rc @ C.T
        sv = np.where(V[None, :] > 1e-6, cov / (V[None, :] + 1e-9), 0.0)
        if p.smax > 0:
            sv = np.clip(sv, p.smin, p.smax)
        res = ((rc ** 2).sum(1)[:, None] - 2 * sv * cov + sv ** 2 * V[None, :]) / n2
        if p.norm:
            res = res / np.maximum(sv, 1e-3) ** 2
        sc[s:s + 256] = res.min(1)
    grid = sc.reshape(ny, nx)
    if method != 'plain' and p.mean_w > 0:
        mr = R.mean(1).reshape(ny, nx)
        bg = local_median(mr, p.mean_win)
        grid = grid + p.mean_w * ((mr - bg) / np.maximum(bg, 0.05)) ** 2
    return paint(grid, g.shape, B, step)


def load_gray(path, size):
    return np.asarray(Image.open(path).convert('L').resize((size, size), Image.BILINEAR), np.float32) / 255.0


def apply_shift(g, m, shift):
    if shift == 'light':
        yy, xx = np.indices(g.shape)
        g = g * (0.6 + 0.8 * xx / g.shape[0]) + 0.15 * yy / g.shape[0]
    elif shift == 'rot90':
        g, m = np.rot90(g), np.rot90(m)
    elif shift.startswith('gain'):
        g = g * float(shift[4:])
    return np.ascontiguousarray(g, np.float32), m


def save_viz(folder, name, g, sm, m):
    os.makedirs(folder, exist_ok=True)
    v = (255 * (sm - sm.min()) / (np.ptp(sm) + 1e-9)).astype(np.uint8)
    Image.fromarray(np.concatenate([(255 * g).astype(np.uint8), v, (255 * m).astype(np.uint8)], 1)).save(os.path.join(folder, name))


def run_category(root, cat, a, p, methods, log):
    refs_files, tests = list_category(root, cat)
    print(f'\n=== {cat}: эталонов в train/good: {len(refs_files)}, тестовых изображений: {len(tests)}, сдвиг условий: {a.shift} ===')
    imgs = []
    for d, path in tests:
        key = tile_key(d, path)
        g, m = apply_shift(load_gray(path, a.size), read_mask(root, cat, key, a.size), a.shift)
        imgs.append((g, m, key))
    keys = [key for _, _, key in imgs]
    types = np.array([key.split('/')[0] for key in keys])
    labels = types != 'good'
    gt = np.concatenate([m[::2, ::2].ravel() for _, m, _ in imgs])
    results = {}
    for k in a.shots:
        refs = [load_gray(f, a.size) for f in refs_files[:k]]
        for meth in methods:
            t0 = time.time()
            bank = build_bank(refs, p.block, p.stride, meth)
            maps = [score_map(g, bank, meth, p) for g, _, _ in imgs]
            scores = [sm.max() for sm in maps]
            top = [np.sort(sm.ravel())[-max(1, sm.size // 100):].mean() for sm in maps]
            ia, it = auroc(scores, labels), auroc(top, labels)
            pa = auroc(np.concatenate([sm[::2, ::2].ravel() for sm in maps]), gt)
            dt = time.time() - t0
            results[(k, meth)] = (ia, pa, it)
            if a.save_maps:
                os.makedirs(a.save_maps, exist_ok=True)
                np.savez_compressed(os.path.join(a.save_maps, f'ours_{meth}_{cat}_{k}shot.npz'), keys=np.array(keys), maps=np.stack(maps))
            if a.viz:
                for idx, ((g, m, key), sm) in enumerate(zip(imgs, maps)):
                    if labels[idx] and idx % 20 == 0:
                        save_viz(a.viz, f'{cat}_{meth}_{k}shot_{idx:03d}.png', g, sm, m)
            log += score_records(cat, meth, int(k), keys, scores)
            log.append(time_record(cat, meth, int(k), seconds_total=float(dt), n_images=len(keys), pixel_AUROC=float(pa), image_AUROC=float(ia)))
            print(f'  эталонов {k}  {meth:11s} AUROC(изобр., max) {ia:.3f}  (изобр., топ-1%) {it:.3f}   AUROC(пиксель) {pa:.3f}   ({dt:.0f} с)', flush=True)
            sc = np.array(scores)
            per = [f'{d} {auroc(sc[(types == "good") | (types == d)], labels[(types == "good") | (types == d)]):.2f}' for d in sorted(set(types) - {'good'})]
            print('      по типам дефектов (AUROC изобр.): ' + ', '.join(per), flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--cat', nargs='+', default=['carpet', 'grid', 'leather', 'tile', 'wood'])
    ap.add_argument('--shots', nargs='+', type=int, default=[1])
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--variant', choices=list(VARIANTS), default='full')
    ap.add_argument('--methods', nargs='+', default=None)
    ap.add_argument('--block', type=int)
    ap.add_argument('--stride', type=int)
    ap.add_argument('--smin', type=float)
    ap.add_argument('--smax', type=float)
    ap.add_argument('--norm', action='store_true', default=None)
    ap.add_argument('--mean-w', type=float)
    ap.add_argument('--mean-win', type=int)
    ap.add_argument('--shift', default='none')
    ap.add_argument('--viz', default='')
    ap.add_argument('--save-scores', default='')
    ap.add_argument('--save-maps', default='')
    a = ap.parse_args()
    method, p = VARIANTS[a.variant]
    given = dict(block=a.block, stride=a.stride, smin=a.smin, smax=a.smax, norm=a.norm, mean_w=a.mean_w, mean_win=a.mean_win)
    p = replace(p, **{k: v for k, v in given.items() if v is not None})
    methods, log = a.methods or [method], []
    allres = {c: run_category(a.root, c, a, p, methods, log) for c in a.cat}
    if a.save_scores:
        save_scores(a.save_scores, 'ours', {'variant': a.variant, **asdict(p), 'shift': a.shift, 'size': a.size}, log)
    print('\n=== Сводка: среднее по категориям ===')
    for k in a.shots:
        for m in methods:
            ia, pa, it = np.nanmean([allres[c][(k, m)] for c in a.cat], axis=0)
            print(f'  эталонов {k}  {m:11s} AUROC(изобр., max) {ia:.3f}  (изобр., топ-1%) {it:.3f}  AUROC(пикс.) {pa:.3f}')


if __name__ == '__main__':
    main()
