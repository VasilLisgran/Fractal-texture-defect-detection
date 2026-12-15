import argparse, glob, json, os, time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from common import auroc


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


def score_map(g, bank, method, a):
    C, V = bank
    B, step = a.block, a.stride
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
        if a.smax > 0:
            sv = np.clip(sv, a.smin, a.smax)
        res = ((rc ** 2).sum(1)[:, None] - 2 * sv * cov + sv ** 2 * V[None, :]) / n2
        if a.norm:
            res = res / np.maximum(sv, 1e-3) ** 2
        sc[s:s + 256] = res.min(1)
    grid = sc.reshape(ny, nx)
    if method != 'plain' and a.mean_w > 0:
        mr = R.mean(1).reshape(ny, nx)
        bg = local_median(mr, a.mean_win)
        grid = grid + a.mean_w * ((mr - bg) / np.maximum(bg, 0.05)) ** 2
    m = np.full(g.shape, np.nan, np.float32)
    o, half = B // 2 - step // 2, step // 2 * 2
    for (i, j), v in np.ndenumerate(grid):
        y, x = i * step + o, j * step + o
        m[y:y + half, x:x + half] = v
    return np.where(np.isnan(m), np.nanmin(m), m)


def load_gray(path, size):
    return np.asarray(Image.open(path).convert('L').resize((size, size), Image.BILINEAR), np.float32) / 255.0


def load_mask(path, size):
    return np.asarray(Image.open(path).convert('L').resize((size, size), Image.NEAREST)) > 127


def apply_shift(g, m, shift):
    if shift == 'light':
        yy, xx = np.indices(g.shape)
        g = g * (0.6 + 0.8 * xx / g.shape[0]) + 0.15 * yy / g.shape[0]
    elif shift == 'rot90':
        g, m = np.rot90(g), np.rot90(m)
    elif shift.startswith('gain'):
        g = g * float(shift[4:])
    return np.ascontiguousarray(g, np.float32), m


def run_category(root, cat, a, log):
    train = sorted(glob.glob(os.path.join(root, cat, 'train', 'good', '*.*')))
    tests = [(d, p) for d in sorted(os.listdir(os.path.join(root, cat, 'test')))
             for p in sorted(glob.glob(os.path.join(root, cat, 'test', d, '*.*')))]
    print(f'\n=== {cat}: эталонов в train/good: {len(train)}, тестовых изображений: {len(tests)}, сдвиг условий: {a.shift} ===')
    imgs = []
    for d, p in tests:
        g = load_gray(p, a.size)
        mp = os.path.join(root, cat, 'ground_truth', d, os.path.splitext(os.path.basename(p))[0] + '_mask.png')
        m = np.zeros(g.shape, bool) if d == 'good' else load_mask(mp, a.size)
        g, m = apply_shift(g, m, a.shift)
        imgs.append((d, g, m, f'{d}/{os.path.basename(p)}'))
    types = [d for d, _, _, _ in imgs]
    labels = [d != 'good' for d in types]
    keys = [key for _, _, _, key in imgs]
    results = {}
    for k in a.shots:
        refs = [load_gray(p, a.size) for p in train[:k]]
        for meth in a.methods:
            t0 = time.time()
            bank = build_bank(refs, a.block, a.stride, meth)
            scores, top, pix_s, pix_l = [], [], [], []
            for idx, (d, g, m, _) in enumerate(imgs):
                sm = score_map(g, bank, meth, a)
                scores.append(sm.max())
                flat = np.sort(sm.ravel())
                top.append(flat[-max(1, len(flat) // 100):].mean())
                pix_s.append(sm[::2, ::2].ravel())
                pix_l.append(m[::2, ::2].ravel())
                if a.viz and d != 'good' and idx % 20 == 0:
                    os.makedirs(a.viz, exist_ok=True)
                    v = (255 * (sm - sm.min()) / (np.ptp(sm) + 1e-9)).astype(np.uint8)
                    row = np.concatenate([(255 * g).astype(np.uint8), v, (255 * m).astype(np.uint8)], 1)
                    Image.fromarray(row).save(os.path.join(a.viz, f'{cat}_{meth}_{k}shot_{idx:03d}.png'))
            ia, it = auroc(scores, labels), auroc(top, labels)
            pa = auroc(np.concatenate(pix_s), np.concatenate(pix_l))
            results[(k, meth)] = (ia, pa, it)
            dt = time.time() - t0
            log += [{'category': cat, 'method': meth, 'shots': int(k), 'key': key, 'label': int(lab), 'type': ty, 'score': float(sc)}
                    for key, sc, lab, ty in zip(keys, scores, labels, types)]
            log.append({'category': cat, 'method': meth, 'shots': int(k), 'key': '__time__', 'seconds_total': float(dt),
                        'n_images': len(keys), 'pixel_AUROC': float(pa), 'image_AUROC': float(ia)})
            print(f'  эталонов {k}  {meth:11s} AUROC(изобр., max) {ia:.3f}  (изобр., топ-1%) {it:.3f}   AUROC(пиксель) {pa:.3f}   ({dt:.0f} с)', flush=True)
            sc_arr, ty_arr = np.array(scores), np.array(types)
            per = []
            for d in sorted(set(types) - {'good'}):
                sel = (ty_arr == 'good') | (ty_arr == d)
                per.append(f'{d} {auroc(sc_arr[sel], ty_arr[sel] != "good"):.2f}')
            print('      по типам дефектов (AUROC изобр.): ' + ', '.join(per), flush=True)
    return results


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--cat', nargs='+', default=['carpet', 'grid', 'leather', 'tile', 'wood'])
    ap.add_argument('--shots', nargs='+', type=int, default=[1, 5])
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--block', type=int, default=16)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--smin', type=float, default=0.6)
    ap.add_argument('--smax', type=float, default=1.7)
    ap.add_argument('--norm', action='store_true')
    ap.add_argument('--shift', default='none')
    ap.add_argument('--methods', nargs='+', default=['plain', 'affine', 'affine_iso'])
    ap.add_argument('--mean-w', type=float, default=0.0)
    ap.add_argument('--mean-win', type=int, default=15)
    ap.add_argument('--viz', default='')
    ap.add_argument('--save-scores', default='')
    a = ap.parse_args()
    log = []
    allres = {c: run_category(a.root, c, a, log) for c in a.cat}
    if a.save_scores:
        with open(a.save_scores, 'w') as f:
            json.dump({'source': 'ours', 'meta': vars(a), 'records': log}, f, ensure_ascii=False)
        print('оценки снимков сохранены в', a.save_scores)
    print('\n=== Сводка: среднее по категориям ===')
    for k in a.shots:
        for m in a.methods:
            ia, pa, it = np.nanmean([allres[c][(k, m)] for c in a.cat], axis=0)
            print(f'  эталонов {k}  {m:11s} AUROC(изобр., max) {ia:.3f}  (изобр., топ-1%) {it:.3f}  AUROC(пикс.) {pa:.3f}')
