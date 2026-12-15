import argparse, os
import numpy as np
from common import aitex_strips, background_fraction, load_mask, read


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--tile', type=int, default=256)
    ap.add_argument('--bg-frac', type=float, default=0.01)
    a = ap.parse_args()
    root, T = os.path.expanduser(a.root), a.tile
    normal, defect = aitex_strips(root)
    print('ткань | полос норм./деф. | яркость полос: среднее, CV между полосами (норма), CV (дефектные) | '
          'профиль по позициям: размах средних яркостей (макс-мин)/среднее')
    for fab in sorted(normal):
        G = [read(p, 'L').astype(np.float64) for p in normal[fab]]
        fr = background_fraction(G, T)
        allowed = [i for i in range(len(fr)) if fr[i] <= a.bg_frac]
        cols = np.concatenate([np.arange(i * T, (i + 1) * T) for i in allowed])
        strip_means = np.array([g[:T, cols].mean() for g in G])
        pos_means = np.array([[g[:T, i * T:(i + 1) * T].mean() for i in allowed] for g in G]).mean(0)
        dmeans = []
        for p in defect.get(fab, []):
            full = read(p, 'L').astype(np.float64)
            cd = cols[cols < full.shape[1]]
            g = full[:T, cd]
            m = load_mask(root, p)
            mk = np.zeros_like(g, bool) if m is None else m[:T, cd]
            if (~mk).sum():
                dmeans.append(g[~mk].mean())
        dmeans = np.array(dmeans)
        cv = strip_means.std() / strip_means.mean()
        cvd = dmeans.std() / dmeans.mean() if len(dmeans) > 1 else float('nan')
        prof = (pos_means.max() - pos_means.min()) / pos_means.mean()
        print(f'{fab}    | {len(G):3d}/{len(dmeans):3d}           | {strip_means.mean():6.1f}, CV {cv:.3f}, CV деф. {cvd:.3f}'
              f' | размах по позициям {prof:.3f} (позиции {allowed[0]}..{allowed[-1]})')
        print('       профиль яркости по позициям (норма): ' + ' '.join(f'{v:.0f}' for v in pos_means))


if __name__ == '__main__':
    main()
