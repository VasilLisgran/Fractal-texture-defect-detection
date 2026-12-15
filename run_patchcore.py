import argparse, inspect, json, os, time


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


def extract_scores(preds):
    out = []
    for b in preds or []:
        paths = field(b, ['image_path', 'image_paths'])
        scores = field(b, ['pred_score', 'pred_scores', 'anomaly_score'])
        if paths is None or scores is None:
            raise RuntimeError('не нашёл image_path/pred_score; поля батча: ' +
                               str(list(b.keys()) if isinstance(b, dict) else [n for n in dir(b) if not n.startswith('_')]))
        for p, sc in zip(to_list(paths), to_list(scores)):
            sc = sc[0] if isinstance(sc, (list, tuple)) else sc
            d = os.path.basename(os.path.dirname(str(p)))
            out.append({'key': f'{d}/{os.path.basename(str(p))}', 'type': d, 'label': int(d != 'good'), 'score': float(sc)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--cat', nargs='+', default=['carpet', 'grid', 'leather', 'tile', 'wood'])
    ap.add_argument('--accelerator', default='cpu')
    ap.add_argument('--out', default='patchcore_results.json')
    ap.add_argument('--coreset', type=float, default=1.0)
    ap.add_argument('--backbone', default=None)
    ap.add_argument('--layers', nargs='+', default=None)
    ap.add_argument('--neighbors', type=int, default=None)
    ap.add_argument('--save-scores', default='')
    ap.add_argument('--tag', default='patchcore')
    ap.add_argument('--model', default='patchcore', choices=['patchcore', 'padim'])
    a = ap.parse_args()

    from anomalib.engine import Engine
    if a.model == 'padim':
        from anomalib.models import Padim as Model
    else:
        from anomalib.models import Patchcore as Model

    root = os.path.expanduser(a.root)
    want = {'coreset_sampling_ratio': a.coreset}
    if a.backbone:
        want['backbone'] = a.backbone
    if a.layers:
        want['layers'] = a.layers
    if a.neighbors:
        want['num_neighbors'] = a.neighbors
    supported = set(inspect.signature(Model.__init__).parameters)
    kwargs = {k: v for k, v in want.items() if k in supported}
    skipped = sorted(set(want) - set(kwargs))

    allres, score_log = {}, []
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
        allres[cat] = {'image_AUROC': float(img) if img is not None else None,
                       'pixel_AUROC': float(pix) if pix is not None else None,
                       'all_metrics': {k: float(v) for k, v in r.items()}}
        print(f'=== {cat}: PatchCore  AUROC(изобр.) {img}   AUROC(пиксель) {pix}   ({time.time() - t0:.0f} с)', flush=True)
        if a.save_scores:
            try:
                t1 = time.time()
                recs = extract_scores(engine.predict(model=model, datamodule=dm))
                score_log += [{**x, 'category': cat, 'method': a.tag, 'shots': None} for x in recs]
                print(f'    сохранено оценок снимков: {len(recs)} (предсказание {time.time() - t1:.0f} с)', flush=True)
            except Exception as e:
                print('    НЕ УДАЛОСЬ получить оценки снимков:', repr(e)[:400], flush=True)
        score_log.append({'category': cat, 'method': a.tag, 'key': '__time__', 'seconds_total': time.time() - t0,
                          'seconds_fit_test': t_fit_test, 'image_AUROC': allres[cat]['image_AUROC'],
                          'pixel_AUROC': allres[cat]['pixel_AUROC']})
    vals = [v for v in allres.values() if v['image_AUROC'] is not None]
    if vals:
        mi = sum(v['image_AUROC'] for v in vals) / len(vals)
        mp = [v['pixel_AUROC'] for v in vals if v['pixel_AUROC'] is not None]
        print(f'\n=== Среднее: PatchCore  AUROC(изобр.) {mi:.3f}   AUROC(пиксель) {sum(mp) / len(mp):.3f}' if mp
              else f'\n=== Среднее: AUROC(изобр.) {mi:.3f}')
    if a.save_scores:
        with open(a.save_scores, 'w') as f:
            json.dump({'source': 'patchcore', 'meta': vars(a), 'records': score_log}, f, ensure_ascii=False)
        print('оценки снимков сохранены в', a.save_scores)
    with open(a.out, 'w') as f:
        json.dump(allres, f, indent=2, ensure_ascii=False)
    print('сохранено в', a.out)


if __name__ == '__main__':
    main()
