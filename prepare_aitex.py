import argparse, os
import numpy as np
from PIL import Image
from common import aitex_strips, background_fraction, load_mask, read, tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--shots', nargs='+', type=int, default=[1, 4])
    ap.add_argument('--tile', type=int, default=256)
    ap.add_argument('--good-every', type=int, default=4)
    ap.add_argument('--min-defect-px', type=int, default=20)
    ap.add_argument('--bg-frac', type=float, default=0.01)
    ap.add_argument('--keep-edges', action='store_true')
    a = ap.parse_args()
    root, out, T = os.path.expanduser(a.root), os.path.expanduser(a.out), a.tile
    normal, defect = aitex_strips(root)
    background = {fab: None if a.keep_edges else background_fraction([read(p, 'L') for p in strips], T)
                  for fab, strips in normal.items()}
    for k in a.shots:
        for fab in sorted(normal):
            dst = os.path.join(out, f'{k}shot', f'fabric_{fab}')
            for d in ('train/good', 'test/good', 'test/defect', 'ground_truth/defect'):
                os.makedirs(os.path.join(dst, d), exist_ok=True)
            strips, fr = normal[fab], background[fab]
            rt = tiles(read(strips[0], 'RGB'), T)
            bad = [] if fr is None else [i for i, f in enumerate(fr) if f > a.bg_frac]
            allowed = [i for i in range(len(rt)) if i not in bad]
            if bad:
                print(f'  fabric_{fab}: исключены позиции с фоном {bad} (доля фона: ' + ', '.join(f'{i}:{fr[i]:.2f}' for i in bad) + ')')
            pick = np.linspace(0, len(allowed) - 1, k + 2)[1:-1].round().astype(int) if k < len(allowed) else range(len(allowed))
            idx = [allowed[j] for j in pick]
            for i in idx:
                Image.fromarray(rt[i]).save(os.path.join(dst, 'train', 'good', f'ref_{i:02d}.png'))
            ng = 0
            for p in strips[1:]:
                st = tiles(read(p, 'RGB'), T)
                for i in allowed[::a.good_every]:
                    Image.fromarray(st[i]).save(os.path.join(dst, 'test', 'good', f'{os.path.basename(p)[:-4]}_t{i:02d}.png'))
                    ng += 1
            nd = 0
            for p in defect.get(fab, []):
                mk = load_mask(root, p)
                if mk is None:
                    print('нет маски для', os.path.basename(p))
                    continue
                mt = tiles(mk.astype(np.uint8) * 255, T)
                for i, (t, mm) in enumerate(zip(tiles(read(p, 'RGB'), T), mt)):
                    if i not in bad and (mm > 0).sum() >= a.min_defect_px:
                        name = f'{os.path.basename(p)[:-4]}_t{i:02d}'
                        Image.fromarray(t).save(os.path.join(dst, 'test', 'defect', name + '.png'))
                        Image.fromarray(mm).save(os.path.join(dst, 'ground_truth', 'defect', name + '_mask.png'))
                        nd += 1
            print(f'{k}shot/fabric_{fab}: эталонов {len(idx)}, нормальных тестовых {ng}, дефектных тестовых {nd} '
                  f'(дефектных полос {len(defect.get(fab, []))})')


if __name__ == '__main__':
    main()
