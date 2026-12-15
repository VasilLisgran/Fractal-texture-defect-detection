import argparse
import json
import os
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter

from common import auroc, read_mask

cached_mask = lru_cache(maxsize=None)(read_mask)


def pixel_auroc(root, maps_dir, cats, shots, specs, crops=(0, 8), step=2):
    root = os.path.expanduser(root)
    res = {}
    for crop in crops:
        table = {lab: {} for lab, _, _ in specs}
        for cat in cats:
            for lab, prefix, sigma in specs:
                f = os.path.join(maps_dir, f'{prefix}_{cat}_{shots}shot.npz')
                if not os.path.exists(f):
                    table[lab][cat] = np.nan
                    continue
                z = np.load(f, allow_pickle=False)
                S, Y = [], []
                for key, mp in zip((str(k) for k in z['keys']), z['maps'].astype(np.float32)):
                    mp = gaussian_filter(mp, sigma=sigma) if sigma > 0 else mp
                    sl = (slice(crop, mp.shape[0] - crop, step), slice(crop, mp.shape[1] - crop, step))
                    S.append(mp[sl].ravel())
                    Y.append(cached_mask(root, cat, key, mp.shape[0])[sl].ravel())
                table[lab][cat] = auroc(np.concatenate(S), np.concatenate(Y))
        res[f'crop{crop}'] = {'per_category': table, 'mean': {lab: float(np.nanmean(list(t.values()))) for lab, t in table.items()}}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--maps-dir', required=True)
    ap.add_argument('--cat', nargs='+', required=True)
    ap.add_argument('--shots', type=int, required=True)
    ap.add_argument('--methods', nargs='+', required=True)
    ap.add_argument('--crop', nargs='+', type=int, default=[0, 8])
    ap.add_argument('--step', type=int, default=2)
    ap.add_argument('--out', default='pixel_eval.json')
    a = ap.parse_args()
    specs = [(m.split(':')[0], m.split(':')[1], float(m.split(':')[2])) for m in a.methods]
    res = pixel_auroc(a.root, a.maps_dir, a.cat, a.shots, specs, a.crop, a.step)
    for crop, r in res.items():
        print(f'\n=== AUROC по пикселям, {crop}, каждый {a.step}-й пиксель ===')
        print(f'{"категория":12s} ' + ' '.join(f'{lab:>14s}' for lab, _, _ in specs))
        for cat in a.cat:
            print(f'{cat:12s} ' + ' '.join(f'{r["per_category"][lab][cat]:14.3f}' for lab, _, _ in specs))
        print(f'{"среднее":12s} ' + ' '.join(f'{r["mean"][lab]:14.3f}' for lab, _, _ in specs))
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump({'args': vars(a), 'results': res}, f, indent=1, ensure_ascii=False)
    print('\nсохранено в', a.out)


if __name__ == '__main__':
    main()
