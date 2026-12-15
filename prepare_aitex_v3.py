import argparse, json, os
import numpy as np
from PIL import Image
from common import aitex_strips, background_fraction, load_mask, read, tiles


def stem(p):
    return os.path.basename(p)[:-4]


def save(arr, *path):
    Image.fromarray(arr).save(os.path.join(*path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--shots', nargs='+', type=int, default=[1, 4])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--variant', choices=['main', 'ctrl'], default='main')
    ap.add_argument('--tile', type=int, default=256)
    ap.add_argument('--good-every', type=int, default=4)
    ap.add_argument('--min-defect-px', type=int, default=20)
    ap.add_argument('--bg-frac', type=float, default=0.01)
    ap.add_argument('--ctrl-gap', type=int, default=1)
    a = ap.parse_args()
    root, out, T = os.path.expanduser(a.root), os.path.expanduser(a.out), a.tile
    normal, defect = aitex_strips(root)
    manifest = {'args': vars(a), 'fabrics': {}}
    for fab in sorted(normal):
        strips = normal[fab]
        fr = background_fraction([read(p, 'L') for p in strips], T)
        bad = [i for i, f in enumerate(fr) if f > a.bg_frac]
        allowed = [i for i in range(len(fr)) if i not in bad]
        rng = np.random.default_rng(1000 * a.seed + int(fab))
        info = {'bad_positions': {str(i): round(float(fr[i]), 4) for i in bad}, 'allowed': allowed, 'shots': {}}
        dtiles, ctrl_good, n_def_strips = [], [], 0
        for p in defect.get(fab, []):
            mk = load_mask(root, p)
            if mk is None:
                continue
            st = tiles(read(p, 'RGB'), T)
            mt = tiles(mk.astype(np.uint8) * 255, T)
            px = [int((m > 0).sum()) for m in mt]
            hit = [i for i in allowed if i < len(px) and px[i] >= a.min_defect_px]
            n_def_strips += bool(hit)
            dtiles += [(f'{stem(p)}_t{i:02d}', st[i], mt[i]) for i in hit]
            anyd = [i for i, n in enumerate(px) if n > 0]
            ctrl_good += [(f'{stem(p)}_t{i:02d}', st[i]) for i in allowed
                          if i < len(px) and px[i] == 0 and all(abs(i - j) > a.ctrl_gap for j in anyd)]
        for k in a.shots:
            dst = os.path.join(out, f'{k}shot', f'fabric_{fab}')
            for d in ('train/good', 'test/good', 'test/defect', 'ground_truth/defect'):
                os.makedirs(os.path.join(dst, d), exist_ok=True)
            n_ref = min(k, len(strips))
            if a.seed == 0:
                ref_strips = list(range(n_ref))
                ref_pos = [allowed[len(allowed) // 2]] * n_ref
            else:
                ref_strips = sorted(rng.choice(len(strips), size=n_ref, replace=False).tolist())
                ref_pos = [int(rng.choice(allowed)) for _ in ref_strips]
            refs = []
            for si, pos in zip(ref_strips, ref_pos):
                tl = tiles(read(strips[si], 'RGB'), T)
                refs.append(f'ref_{stem(strips[si])}_t{pos:02d}.png')
                save(tl[min(pos, len(tl) - 1)], dst, 'train', 'good', refs[-1])
            ng = 0
            if a.variant == 'main':
                rest = [s for i, s in enumerate(strips) if i not in ref_strips]
                for i, p in enumerate(rest):
                    st = tiles(read(p, 'RGB'), T)
                    for pos in allowed[i % a.good_every::a.good_every]:
                        if pos < len(st):
                            save(st[pos], dst, 'test', 'good', f'{stem(p)}_t{pos:02d}.png')
                            ng += 1
            else:
                for name, t in ctrl_good:
                    save(t, dst, 'test', 'good', name + '.png')
                    ng += 1
            for name, t, m in dtiles:
                save(t, dst, 'test', 'defect', name + '.png')
                save(m, dst, 'ground_truth', 'defect', name + '_mask.png')
            info['shots'][str(k)] = {'references': refs, 'test_good': ng, 'test_defect': len(dtiles), 'defect_strips': n_def_strips}
            print(f'{a.variant} seed {a.seed} {k}shot fabric_{fab}: исключены позиции {bad}; эталоны {refs}; '
                  f'норма {ng}, дефекты {len(dtiles)} из {n_def_strips} полос')
        manifest['fabrics'][fab] = info
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
