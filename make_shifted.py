import argparse, glob, os
import numpy as np
from PIL import Image


def shift_rgb(img, shift):
    a = np.asarray(img, np.float32) / 255.0
    if shift == 'light':
        h, w = a.shape[:2]
        yy, xx = np.indices((h, w))
        a = np.clip(a * (0.6 + 0.8 * xx / w)[..., None] + (0.15 * yy / h)[..., None], 0, 1)
    elif shift == 'rot90':
        a = np.rot90(a)
    return Image.fromarray((255 * a).round().astype(np.uint8))


def shift_mask(m, shift):
    a = np.asarray(m)
    return Image.fromarray(np.ascontiguousarray(np.rot90(a) if shift == 'rot90' else a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cat', nargs='+', default=['carpet', 'grid', 'leather', 'tile', 'wood'])
    ap.add_argument('--shifts', nargs='+', default=['none', 'light', 'rot90'])
    ap.add_argument('--shots', nargs='+', type=int, default=[1, 5])
    ap.add_argument('--size', type=int, default=256)
    a = ap.parse_args()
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
                            name = os.path.splitext(os.path.basename(p))[0] + '_mask.png'
                            m = Image.open(os.path.join(root, cat, 'ground_truth', d, name)).convert('L').resize((S, S), Image.NEAREST)
                            shift_mask(m, sh).save(os.path.join(dst, 'ground_truth', d, name))
                        n += 1
                print(f'{sh}_{k}shot/{cat}: эталонов {len(train)}, тестовых {n}')


if __name__ == '__main__':
    main()
