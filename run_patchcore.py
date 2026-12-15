import argparse
import inspect
import os
import time

import numpy as np

from common import list_category, save_scores, score_records, time_record


def make_datamodule(root, cat):
    try:
        from anomalib.data import MVTecAD as DM
    except ImportError:
        from anomalib.data import MVTec as DM
    kw = dict(root=root, category=cat, train_batch_size=8, eval_batch_size=8, num_workers=0)
    try:
        return DM(**kw, val_split_mode='same_as_test')
    except TypeError:
        return DM(**kw)


def field(batch, names):
    for n in names:
        v = batch.get(n) if isinstance(batch, dict) else getattr(batch, n, None)
        if v is not None:
            return v


def to_list(x):
    if hasattr(x, 'detach'):
        x = x.detach().cpu()
    if hasattr(x, 'tolist'):
        x = x.tolist()
    return list(x) if isinstance(x, (list, tuple)) else [x]


def extract_predictions(preds, need_maps):
    out = {}
    for b in preds or []:
        paths = field(b, ['image_path', 'image_paths'])
        scores = field(b, ['pred_score', 'pred_scores', 'anomaly_score'])
        amap = field(b, ['anomaly_map', 'anomaly_maps'])
        if paths is None or scores is None or (need_maps and amap is None):
            raise RuntimeError('не нашёл image_path/pred_score/anomaly_map; поля батча: ' +
                               str(list(b.keys()) if isinstance(b, dict) else [n for n in dir(b) if not n.startswith('_')]))
        paths = to_list(paths)
        if amap is not None:
            amap = amap.detach().cpu().numpy() if hasattr(amap, 'detach') else np.asarray(amap)
            amap = np.asarray(amap, np.float32).reshape(len(paths), amap.shape[-2], amap.shape[-1])
        for i, (p, sc) in enumerate(zip(paths, to_list(scores))):
            sc = sc[0] if isinstance(sc, (list, tuple)) else sc
            d = os.path.basename(os.path.dirname(str(p)))
            out[f'{d}/{os.path.basename(str(p))}'] = (float(sc), None if amap is None else amap[i])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--cat', nargs='+', default=['carpet', 'grid', 'leather', 'tile', 'wood'])
    ap.add_argument('--shots', type=int, default=None)
    ap.add_argument('--accelerator', default='cpu')
    ap.add_argument('--coreset', type=float, default=1.0)
    ap.add_argument('--backbone', default=None)
    ap.add_argument('--layers', nargs='+', default=None)
    ap.add_argument('--neighbors', type=int, default=None)
    ap.add_argument('--tag', default='patchcore')
    ap.add_argument('--model', default='patchcore', choices=['patchcore', 'padim'])
    ap.add_argument('--save-scores', default='')
    ap.add_argument('--save-maps', default='')
    a = ap.parse_args()

    from anomalib.engine import Engine
    if a.model == 'padim':
        from anomalib.models import Padim as Model
    else:
        from anomalib.models import Patchcore as Model

    root = os.path.expanduser(a.root)
    want = {'coreset_sampling_ratio': a.coreset, 'backbone': a.backbone, 'layers': a.layers, 'num_neighbors': a.neighbors}
    want = {k: v for k, v in want.items() if v is not None}
    supported = set(inspect.signature(Model.__init__).parameters)
    kwargs = {k: v for k, v in want.items() if k in supported}
    skipped = sorted(set(want) - set(kwargs))

    log, aucs = [], []
    for cat in a.cat:
        t0 = time.time()
        dm = make_datamodule(root, cat)
        print(a.model, 'параметры:', kwargs, ('(не поддерживаются этой версией: %s)' % skipped) if skipped else '')
        model = Model(**kwargs)
        engine = Engine(accelerator=a.accelerator, devices=1)
        engine.fit(model=model, datamodule=dm)
        res = engine.test(model=model, datamodule=dm)
        t_fit_test = time.time() - t0
        transform = getattr(getattr(model, 'pre_processor', None), 'transform', None)
        if transform is not None:
            print('    препроцессинг:', transform, flush=True)
        r = res[0] if isinstance(res, list) and res else res
        img, pix = r.get('image_AUROC'), r.get('pixel_AUROC')
        print(f'=== {cat}: {a.tag}  AUROC(изобр.) {img}   AUROC(пиксель) {pix}   ({t_fit_test:.0f} с)', flush=True)
        t1 = time.time()
        preds = extract_predictions(engine.predict(model=model, datamodule=dm), bool(a.save_maps))
        keys = sorted(preds)
        if a.save_maps:
            os.makedirs(a.save_maps, exist_ok=True)
            np.savez_compressed(os.path.join(a.save_maps, f'{a.tag}_{cat}_{a.shots}shot.npz'), keys=np.array(keys),
                                maps=np.stack([preds[k][1] for k in keys]))
        n_test = len(list_category(root, cat)[1])
        log += score_records(cat, a.tag, a.shots, keys, [preds[k][0] for k in keys])
        log.append(time_record(cat, a.tag, a.shots, seconds_total=t_fit_test, n_images=n_test,
                               image_AUROC=None if img is None else float(img), pixel_AUROC=None if pix is None else float(pix)))
        aucs += [float(img)] if img is not None else []
        print(f'    оценок снимков: {len(preds)} из {n_test} (предсказание {time.time() - t1:.0f} с)', flush=True)
    if aucs:
        print(f'\n=== Среднее: {a.tag}  AUROC(изобр.) {sum(aucs) / len(aucs):.3f}')
    if a.save_scores:
        save_scores(a.save_scores, 'patchcore', vars(a), log)


if __name__ == '__main__':
    main()
