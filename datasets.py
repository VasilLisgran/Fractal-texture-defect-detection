import argparse
import glob
import json
import os
import random
import re

import numpy as np
from PIL import Image

from common import aitex_strips, background_fraction, load_mask, read, tiles


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def save(arr, *path):
    Image.fromarray(arr).save(os.path.join(*path))


def prepare_aitex(a):
    root, out, T = os.path.expanduser(a.root), os.path.expanduser(a.out), a.tile
    normal, defect = aitex_strips(root)
    manifest = {'args': {k: v for k, v in vars(a).items() if k != 'cmd'}, 'fabrics': {}}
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
    with open(os.path.join(out, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)


def shift_rgb(img, shift):
    a = np.asarray(img, np.float32) / 255.0
    if shift == 'light':
        h, w = a.shape[:2]
        yy, xx = np.indices((h, w))
        a = np.clip(a * (0.6 + 0.8 * xx / w)[..., None] + (0.15 * yy / h)[..., None], 0, 1)
    elif shift == 'rot90':
        a = np.rot90(a)
    return Image.fromarray((255 * a).round().astype(np.uint8))


def prepare_mvtec(a):
    root, out, S = os.path.expanduser(a.root), os.path.expanduser(a.out), a.size
    for sh in a.shifts:
        for k in a.shots:
            for cat in a.cat:
                dst = os.path.join(out, f'{sh}_{k}shot', cat)
                train = sorted(glob.glob(os.path.join(root, cat, 'train', 'good', '*.png')))[:k]
                os.makedirs(os.path.join(dst, 'train', 'good'), exist_ok=True)
                for p in train:
                    Image.open(p).convert('RGB').resize((S, S), Image.BILINEAR).save(os.path.join(dst, 'train', 'good', os.path.basename(p)))
                n = 0
                for d in sorted(os.listdir(os.path.join(root, cat, 'test'))):
                    os.makedirs(os.path.join(dst, 'test', d), exist_ok=True)
                    if d != 'good':
                        os.makedirs(os.path.join(dst, 'ground_truth', d), exist_ok=True)
                    for p in sorted(glob.glob(os.path.join(root, cat, 'test', d, '*.png'))):
                        shift_rgb(Image.open(p).convert('RGB').resize((S, S), Image.BILINEAR), sh).save(os.path.join(dst, 'test', d, os.path.basename(p)))
                        if d != 'good':
                            name = stem(p) + '_mask.png'
                            m = np.asarray(Image.open(os.path.join(root, cat, 'ground_truth', d, name)).convert('L').resize((S, S), Image.NEAREST))
                            save(np.ascontiguousarray(np.rot90(m) if sh == 'rot90' else m), dst, 'ground_truth', d, name)
                        n += 1
                print(f'{sh}_{k}shot/{cat}: эталонов {len(train)}, тестовых {n}')


def dagm_classes(root):
    out = {}
    for d, dirs, _ in os.walk(root):
        m = re.fullmatch(r'[Cc]lass_?(\d+)', os.path.basename(d))
        if m and any(x.lower() in ('train', 'test') for x in dirs):
            out[int(m.group(1))] = d
    return dict(sorted(out.items()))


def dagm_files(cdir):
    good, bad = [], []
    for split in sorted(x for x in os.listdir(cdir) if x.lower() in ('train', 'test')):
        sd = os.path.join(cdir, split)
        lab = next((os.path.join(sd, n) for n in os.listdir(sd) if n.lower() == 'label' and os.path.isdir(os.path.join(sd, n))), None)
        for f in sorted(os.listdir(sd)):
            if f.lower().endswith('.png'):
                mask = next((os.path.join(lab, c) for c in (stem(f) + '_label.PNG', stem(f) + '_label.png', stem(f) + '_Label.PNG')
                             if lab and os.path.exists(os.path.join(lab, c))), None)
                (bad if mask else good).append((os.path.join(sd, f), mask, f'{split.lower()}_{stem(f)}'))
    return good, bad


def prepare_dagm(a):
    root, out = os.path.expanduser(a.root), os.path.expanduser(a.out)
    classes = dagm_classes(root)
    if not classes:
        print('Не нашёл каталогов ClassN с Train/Test. Содержимое корня:', os.listdir(root)[:30])
        return
    for n, cdir in classes.items():
        good, bad = dagm_files(cdir)
        bad = [(p, mk, nm) for p, mk, nm in bad if (read(mk, 'L') > 0).sum() >= a.min_defect_px]
        print(f'Class{n}: бездефектных {len(good)}, дефектных с маской {len(bad)}')
        order = good[:]
        random.Random(a.seed * 100 + n).shuffle(order)
        for k in a.shots:
            refs, rest = order[:k], order[k:][:a.max_good]
            dst = os.path.join(out, f'{k}shot', f'dagm_class{n:02d}')
            for d in ('train/good', 'test/good', 'test/defect', 'ground_truth/defect'):
                os.makedirs(os.path.join(dst, d), exist_ok=True)
            for sub, items in (('train/good', refs), ('test/good', rest), ('test/defect', bad)):
                for p, _, nm in items:
                    save(read(p, 'L'), dst, sub, nm + '.png')
            for _, mk, nm in bad:
                save(np.where(read(mk, 'L') > 0, 255, 0).astype(np.uint8), dst, 'ground_truth', 'defect', nm + '_mask.png')
            print(f'   {k}shot: эталоны {[nm for _, _, nm in refs]}, тест: бездефектных {len(rest)}, дефектных {len(bad)}')


def measure_light(a):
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


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('aitex')
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--shots', nargs='+', type=int, default=[1, 4])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--variant', choices=['main', 'ctrl'], default='main')
    p.add_argument('--tile', type=int, default=256)
    p.add_argument('--good-every', type=int, default=4)
    p.add_argument('--min-defect-px', type=int, default=20)
    p.add_argument('--bg-frac', type=float, default=0.01)
    p.add_argument('--ctrl-gap', type=int, default=1)
    p = sub.add_parser('mvtec-shifted')
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--cat', nargs='+', default=['carpet', 'grid', 'leather', 'tile', 'wood'])
    p.add_argument('--shifts', nargs='+', default=['none', 'light', 'rot90'])
    p.add_argument('--shots', nargs='+', type=int, default=[1])
    p.add_argument('--size', type=int, default=256)
    p = sub.add_parser('dagm')
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--shots', nargs='+', type=int, default=[1, 4])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-good', type=int, default=150)
    p.add_argument('--min-defect-px', type=int, default=20)
    p = sub.add_parser('light')
    p.add_argument('--root', required=True)
    p.add_argument('--tile', type=int, default=256)
    p.add_argument('--bg-frac', type=float, default=0.01)
    a = ap.parse_args()
    {'aitex': prepare_aitex, 'mvtec-shifted': prepare_mvtec, 'dagm': prepare_dagm, 'light': measure_light}[a.cmd](a)


if __name__ == '__main__':
    main()
