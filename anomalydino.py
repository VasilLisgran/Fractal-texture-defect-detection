import argparse
import os
import time

import numpy as np
from PIL import Image

from common import auroc, list_category, read_mask, save_scores, score_records, tile_key, time_record


def pick_device(name):
    import torch
    if name != 'auto':
        return name
    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def load_backbone(kind, device):
    if kind in ('hub', 'auto'):
        try:
            import torch
            m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').eval().to(device)
            return (lambda x: m.forward_features(x)['x_norm_patchtokens']), 14, 'torch.hub dinov2_vits14'
        except Exception as e:
            print('torch.hub не сработал (%s), пробую transformers' % repr(e)[:200], flush=True)
    from transformers import AutoModel
    m = AutoModel.from_pretrained('facebook/dinov2-small').eval().to(device)
    return (lambda x: m(pixel_values=x).last_hidden_state[:, 1:, :]), 14, 'transformers facebook/dinov2-small'


def read_rgb(path, size):
    a = np.asarray(Image.open(path).convert('RGB').resize((size, size), Image.BICUBIC), np.float32) / 255.0
    return ((a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)).transpose(2, 0, 1)


def d4(a):
    out = []
    for k in range(4):
        r = np.rot90(a, k, axes=(1, 2))
        out += [r, r[:, :, ::-1]]
    return [np.ascontiguousarray(x) for x in out]


def run(a):
    import torch
    import torch.nn.functional as F
    from scipy.ndimage import gaussian_filter
    dev = pick_device(a.device)
    feats, P, bb_name = load_backbone(a.backbone, dev)
    g = a.res // P
    assert g * P == a.res, 'res должно делиться на 14'
    print(f'устройство {dev}, сеть {bb_name}, вход {a.res}, патчей {g * g} на снимок, банк {"с 8 симметриями" if a.aug_d4 else "без симметрий"}', flush=True)

    def sync():
        if dev == 'cuda':
            torch.cuda.synchronize()

    @torch.no_grad()
    def embed(arrs, bs=8):
        out = []
        for i in range(0, len(arrs), bs):
            x = torch.from_numpy(np.stack(arrs[i:i + bs])).to(dev)
            out.append(F.normalize(feats(x).float(), dim=-1))
        return torch.cat(out)

    root, log = os.path.expanduser(a.root), []
    for cat in a.cat:
        t0 = time.time()
        refs, tests = list_category(root, cat)
        refs = refs[:a.shots] if a.shots else refs
        if not refs:
            print(f'!!! {cat}: нет эталонов в {root}/{cat}/train/good')
            continue
        arrs = [x for p in refs for x in (d4(read_rgb(p, a.res)) if a.aug_d4 else [read_rgb(p, a.res)])]
        bank = embed(arrs)
        bank = bank.reshape(-1, bank.shape[-1])
        sync()
        t_bank = time.time() - t0
        t1 = time.time()
        keys, scores, dists = [], [], []
        for d, p in tests:
            with torch.no_grad():
                x = embed([read_rgb(p, a.res)])[0]
                dist = (1.0 - (x @ bank.T).max(dim=1).values).clamp_min(0)
                scores.append(float(dist.topk(max(1, int(round(a.topk * dist.numel())))).values.mean()))
            dists.append(dist.reshape(g, g).float().cpu().numpy() if a.save_maps else None)
            keys.append(tile_key(d, p))
        sync()
        t_test = time.time() - t1
        img_auc = auroc(scores, [k.split('/')[0] != 'good' for k in keys])
        pix_auc = None
        if a.save_maps:
            maps = [gaussian_filter(F.interpolate(torch.from_numpy(dm)[None, None], size=(a.map_size, a.map_size), mode='bilinear',
                                                  align_corners=False)[0, 0].numpy(), sigma=4.0).astype(np.float32) for dm in dists]
            os.makedirs(a.save_maps, exist_ok=True)
            np.savez_compressed(os.path.join(a.save_maps, f'{a.tag}_{cat}_{a.shots}shot.npz'), keys=np.array(keys), maps=np.stack(maps))
            pix_auc = auroc(np.concatenate([m[::2, ::2].ravel() for m in maps]),
                            np.concatenate([read_mask(root, cat, k, a.map_size)[::2, ::2].ravel() for k in keys]))
        log += score_records(cat, a.tag, a.shots, keys, scores)
        log.append(time_record(cat, a.tag, a.shots, seconds_total=t_bank + t_test, seconds_per_image=t_test / max(1, len(tests)),
                               n_images=len(tests), device=dev, image_AUROC=img_auc, pixel_AUROC=pix_auc))
        print(f'=== {cat}: {a.tag}  AUROC(изобр.) {img_auc:.3f}  AUROC(пиксель) {"-" if pix_auc is None else round(pix_auc, 3)}'
              f'  банк {bank.shape[0]} патчей, {t_test / max(1, len(tests)):.3f} с/снимок  ({time.time() - t0:.0f} с)', flush=True)
    if a.save_scores:
        save_scores(a.save_scores, 'anomalydino', vars(a), log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--cat', nargs='+', required=True)
    ap.add_argument('--shots', type=int, default=None)
    ap.add_argument('--res', type=int, default=448)
    ap.add_argument('--topk', type=float, default=0.01)
    ap.add_argument('--aug-d4', action='store_true')
    ap.add_argument('--backbone', default='auto', choices=['auto', 'hub', 'hf'])
    ap.add_argument('--device', default='auto')
    ap.add_argument('--tag', default='anomalydino')
    ap.add_argument('--map-size', type=int, default=256)
    ap.add_argument('--save-scores', default='')
    ap.add_argument('--save-maps', default='')
    run(ap.parse_args())


if __name__ == '__main__':
    main()
