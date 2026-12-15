import argparse, json, os, re
import numpy as np
from common import aitex_strips, auroc, background_fraction, read

TILE = re.compile(r'_t(\d+)\.png$')


def edge_positions(root, T=256, frac=0.01):
    out = {}
    for fab, strips in sorted(aitex_strips(root)[0].items()):
        acc = background_fraction([read(p, 'L') for p in strips], T)
        out[f'fabric_{fab}'] = [i for i, v in enumerate(acc) if v > frac]
        if out[f'fabric_{fab}']:
            print(f'fabric_{fab}: краевые позиции {out[f"fabric_{fab}"]} (доля фона ' +
                  ', '.join(f'{acc[i]:.2f}' for i in out[f'fabric_{fab}']) + ')')
    return out


def summary(records, title):
    groups = {}
    for r in records:
        if r.get('key') != '__time__':
            groups.setdefault((r['method'], r.get('shots')), {}).setdefault(r['category'], []).append(r)
    for (m, k), by_cat in sorted(groups.items()):
        d = {c: auroc([x['score'] for x in rs], [x['label'] for x in rs]) for c, rs in sorted(by_cat.items())}
        mean = np.mean([v for c, v in d.items() if c != 'fabric_05'])
        print(f'  {title:6s} {m:12s} эталонов {k}:  среднее без 05 = {mean:.3f}   ' + '  '.join(f'{c[-2:]}:{v:.3f}' for c, v in d.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--files', nargs='+', required=True)
    a = ap.parse_args()
    bad = edge_positions(os.path.expanduser(a.root))
    for fn in a.files:
        d = json.load(open(fn))
        keep = []
        for r in d['records']:
            m = None if r.get('key') == '__time__' else TILE.search(r['key'])
            if not (m and int(m.group(1)) in bad.get(r['category'], [])):
                keep.append(r)
        print(f'\n{fn}: убрано краевых снимков {len(d["records"]) - len(keep)}')
        summary(d['records'], 'было')
        summary(keep, 'стало')
        d['records'], d['edge_filter'] = keep, bad
        out = os.path.join(os.path.dirname(fn), 'noedge_' + os.path.basename(fn))
        json.dump(d, open(out, 'w'), ensure_ascii=False)
        print('  сохранено в', out)


if __name__ == '__main__':
    main()
