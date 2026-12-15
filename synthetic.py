import argparse
import json
import os
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from common import auroc
from eval_mvtec import Params, apply_shift, build_bank, paint, score_map, windows

N = 256
B, STEP_BANK, STEP_TEST = 16, 4, 8


def weave(rng, noise=0.02, thread_jitter=0.0, size=N):
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    g = 0.5 + 0.18 * np.cos(2 * np.pi * x / 8) * np.cos(2 * np.pi * y / 8) + 0.10 * np.cos(2 * np.pi * (x + y) / 16)
    if thread_jitter > 0:
        cj = rng.normal(0, thread_jitter, size // 8 + 1)[(x // 8).astype(int)]
        rj = rng.normal(0, thread_jitter, size // 8 + 1)[(y // 8).astype(int)]
        g = g + cj + rj
    return (g + rng.normal(0, noise, g.shape)).astype(np.float32)


def random_texture(rng, size=N, sigma=2.0, noise=0.02):
    t = gaussian_filter(rng.normal(0, 1, (size, size)), sigma)
    t = 0.5 + 0.18 * t / t.std()
    return (t + rng.normal(0, noise, t.shape)).astype(np.float32)


def add_defects(img, rng):
    g = img.copy()
    m = np.zeros(g.shape, bool)
    g[30:200, 96:102] = 0.5 + rng.normal(0, 0.02, (170, 6))
    m[30:200, 96:102] = True
    for t in range(110):
        yy, xx = 200 + t // 3, 130 + t
        g[yy:yy + 2, xx:xx + 2] -= 0.30
        m[yy:yy + 2, xx:xx + 2] = True
    g[40:70, 170:200] = 0.5 + 0.18 * rng.normal(0, 1, (30, 30))
    m[40:70, 170:200] = True
    g[150:175, 40:65] = 0.08
    m[150:175, 40:65] = True
    return g, m


def add_stain(img, factor=0.75):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    m = (yy - 128) ** 2 + (xx - 128) ** 2 <= 32 ** 2
    g = img.copy()
    g[m] = g[m] * factor
    return g, m


def pix_auc(sm, m):
    return auroc(sm[::2, ::2].ravel(), m[::2, ::2].ravel())


def ref_score(test, ref, meth, w=0.0, b=B):
    bank = build_bank([ref], b, STEP_BANK, meth)
    return score_map(test, bank, meth, Params(block=b, stride=STEP_BANK, smin=0.6, smax=1.7, norm=True, mean_w=w))


def self_score(test, b):
    C, V = build_bank([test], b, STEP_BANK, 'affine_iso')
    ys = range(0, N - b + 1, STEP_BANK)
    cy = np.repeat(np.array([(y, x) for y in ys for x in ys]), 8, axis=0)
    win = windows(test, b, STEP_TEST)
    ny, nx = win.shape[:2]
    R = win.reshape(ny * nx, -1).astype(np.float32)
    out = np.zeros(len(R), np.float32)
    for i, r in enumerate(R):
        ok = (np.abs(cy[:, 0] - i // nx * STEP_TEST) >= b) | (np.abs(cy[:, 1] - i % nx * STEP_TEST) >= b)
        rc = r - r.mean()
        cov = C[ok] @ rc
        s = np.clip(cov / (V[ok] + 1e-9), 0.6, 1.7)
        out[i] = ((float((rc ** 2).sum()) - 2 * s * cov + s ** 2 * V[ok]) / float(b * b) / np.maximum(s, 1e-3) ** 2).min()
    return paint(out.reshape(ny, nx), test.shape, b, STEP_TEST)


def table2(a, res):
    keys = ('plain', 'fit_w0', 'fit_w0.1', 'fit_w0.3')
    rows = []
    for cond in ('Even light', 'Illumination gradient'):
        vals = {k: [] for k in keys}
        for r in range(a.repeats):
            rng = np.random.default_rng(a.seed * 1000 + r)
            ref = weave(rng)
            test, m = add_stain(weave(rng))
            if cond != 'Even light':
                test, _ = apply_shift(test, m, 'light')
            vals['plain'].append(pix_auc(ref_score(test, ref, 'plain'), m))
            for w in (0.0, 0.1, 0.3):
                vals[f'fit_w{w:g}'].append(pix_auc(ref_score(test, ref, 'affine_iso', w), m))
            if r == 0 and cond != 'Even light':
                keep = (ref, test, m)
        rows.append((cond, {k: (float(np.mean(v)), float(np.std(v))) for k, v in vals.items()}))
        print(cond, {k: round(float(np.mean(v)), 3) for k, v in vals.items()}, flush=True)
    res['table2'] = dict(rows)
    with open(os.path.join(a.out, 'table2.txt'), 'w') as f:
        f.write(f'Pixel-level AUROC of a synthetic stain (25% darker), one reference; mean (sd) over {a.repeats} realisations\n')
        f.write(f'{"Condition":24s} {"Plain":>14s} {"Fit w=0":>14s} {"Fit w=0.1":>14s} {"Fit w=0.3":>14s}\n')
        for c, v in rows:
            f.write(f'{c:24s} ' + ' '.join(f'{v[k][0]:6.3f} ({v[k][1]:.3f})' for k in keys) + '\n')
    ref, test, m = keep
    maps = [ref_score(test, ref, 'affine_iso', 0.0), ref_score(test, ref, 'affine_iso', 0.1)]

    def vis(x):
        lo, hi = np.nanmin(x), np.nanpercentile(x, 90)
        return (255 * np.clip((x - lo) / (hi - lo + 1e-12), 0, 1)).astype(np.uint8)
    row = np.concatenate([(255 * np.clip(test, 0, 1)).astype(np.uint8), (255 * m).astype(np.uint8), vis(maps[0]), vis(maps[1])], 1)
    Image.fromarray(row).save(os.path.join(a.out, 'fig2.png'))


def table3(a, res):
    lines = ['99th percentile of residual, normal image (B=16, 256x256 reference)',
             f'{"Stride":>6s} {"Bank rows":>10s} {"Memory, MB":>11s} {"Regular weave":>14s} {"Random texture":>15s}']
    res['table3'] = {}
    for stride in (2, 4, 8, 16):
        r1 = {}
        for name, gen in (('weave', weave), ('random', random_texture)):
            rng = np.random.default_rng(a.seed + 7)
            ref, test = gen(rng), gen(rng)
            bank = build_bank([ref], B, stride, 'affine_iso')
            sm = score_map(test, bank, 'affine_iso', Params(block=B, stride=STEP_TEST, smin=0.6, smax=1.7, norm=True))
            r1[name] = float(np.percentile(sm, 99))
        rows = bank[0].shape[0]
        res['table3'][stride] = {'rows': rows, 'MB': rows * B * B * 4 / 1e6, **r1}
        lines.append(f'{stride:6d} {rows:10d} {rows * B * B * 4 / 1e6:11.0f} {r1["weave"]:14.5f} {r1["random"]:15.5f}')
        print(lines[-1], flush=True)
    open(os.path.join(a.out, 'table3.txt'), 'w').write('\n'.join(lines) + '\n')


def selfsim(a, res):
    lines = [f'Pixel-level AUROC, weave with four defects, mean over {a.repeats} realisations',
             'columns: block size / thread irregularity; self = matching against the test image itself (overlapping blocks excluded),',
             'ref = matching against a separate defect-free reference (fit + isometries)',
             f'{"block":>5s} {"irreg.":>7s} {"self":>7s} {"ref":>7s}']
    res['selfsim'] = {}
    for b in (8, 12, 16):
        for jit in (0.0, 0.01, 0.03):
            vs, vr = [], []
            for r in range(a.repeats):
                rng = np.random.default_rng(a.seed * 1000 + 100 + r)
                ref = weave(rng, thread_jitter=jit)
                test, m = add_defects(weave(rng, thread_jitter=jit), rng)
                vs.append(pix_auc(self_score(test, b), m))
                vr.append(pix_auc(ref_score(test, ref, 'affine_iso', b=b), m))
            lines.append(f'{b:5d} {jit:7.2f} {np.mean(vs):7.3f} {np.mean(vr):7.3f}')
            print(lines[-1], flush=True)
            res['selfsim'][f'b{b}_j{jit}'] = {'self': float(np.mean(vs)), 'ref': float(np.mean(vr))}
    lines += ['', 'Reference matching under condition shifts (block 16, irregularity 0.01), mean (sd):']
    out = {k: [] for k in ('light_plain', 'light_fit', 'rot_plain', 'rot_fit')}
    for r in range(a.repeats):
        rng = np.random.default_rng(a.seed * 1000 + 100 + r)
        ref = weave(rng, thread_jitter=0.01)
        test, m = add_defects(weave(rng, thread_jitter=0.01), rng)
        tl, _ = apply_shift(test, m, 'light')
        tr, mr = apply_shift(test, m, 'rot90')
        out['light_plain'].append(pix_auc(ref_score(tl, ref, 'plain'), m))
        out['light_fit'].append(pix_auc(ref_score(tl, ref, 'affine_iso'), m))
        out['rot_plain'].append(pix_auc(ref_score(tr, ref, 'plain'), mr))
        out['rot_fit'].append(pix_auc(ref_score(tr, ref, 'affine_iso'), mr))
    for k, v in out.items():
        lines.append(f'  {k:12s} {np.mean(v):.3f} ({np.std(v):.3f})')
        print(lines[-1], flush=True)
    res['shifts'] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in out.items()}
    open(os.path.join(a.out, 'selfsim.txt'), 'w').write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='synth_out')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--repeats', type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res, t0 = {}, time.time()
    table2(a, res)
    table3(a, res)
    selfsim(a, res)
    json.dump(res, open(os.path.join(a.out, 'results.json'), 'w'), indent=1)
    print(f'готово за {time.time() - t0:.0f} с, файлы в {a.out}')


if __name__ == '__main__':
    main()
