import argparse, json, re
import numpy as np
from common import auroc, fpr_at_tpr

STRIP = re.compile(r'^(?:[^/]+)/(.+)_t\d+\.png$')


def strip_id(key):
    m = STRIP.match(key)
    return m.group(1) if m else key


def load(path, method, shots):
    out = {}
    for r in json.load(open(path))['records']:
        if r.get('key') == '__time__' or r.get('method') != method:
            continue
        if shots is not None and r.get('shots') is not None and int(r['shots']) != shots:
            continue
        out.setdefault(r['category'], {})[r['key']] = (int(r['label']), float(r['score']))
    return out


def ci(x):
    x = np.asarray(x)
    x = x[~np.isnan(x)]
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--a-method', required=True)
    ap.add_argument('--a-shots', type=int)
    ap.add_argument('--b', required=True)
    ap.add_argument('--b-method', required=True)
    ap.add_argument('--b-shots', type=int)
    ap.add_argument('--exclude', nargs='*', default=[])
    ap.add_argument('--by-strip', action='store_true')
    ap.add_argument('--metric', choices=['auroc', 'fpr95'], default='auroc')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    metric, lower, name = (fpr_at_tpr, True, 'FPR95') if a.metric == 'fpr95' else (auroc, False, 'AUROC')
    A, B = load(a.a, a.a_method, a.a_shots), load(a.b, a.b_method, a.b_shots)
    cats = sorted(set(A) & set(B) - set(a.exclude))
    if not cats:
        raise SystemExit('нет общих категорий: проверьте имена методов (--a-method/--b-method) и число эталонов')
    rng = np.random.default_rng(a.seed)
    data = {}
    for c in cats:
        keys = sorted(set(A[c]) & set(B[c]))
        miss = len(set(A[c]) ^ set(B[c]))
        if miss:
            print(f'  {c}: {miss} снимков есть только у одного метода - исключены')
        lab = np.array([A[c][k][0] for k in keys])
        sa = np.array([A[c][k][1] for k in keys])
        sb = np.array([B[c][k][1] for k in keys])
        groups = {}
        for i, k in enumerate(keys):
            groups.setdefault((int(lab[i]), strip_id(k) if a.by_strip else k), []).append(i)
        gpos = [np.array(v) for (l, _), v in groups.items() if l == 1]
        gneg = [np.array(v) for (l, _), v in groups.items() if l == 0]
        data[c] = (lab, sa, sb, gpos, gneg)
    boot = {c: ([], []) for c in cats}
    for _ in range(a.n):
        for c in cats:
            lab, sa, sb, gpos, gneg = data[c]
            ip = rng.integers(0, len(gpos), len(gpos))
            ineg = rng.integers(0, len(gneg), len(gneg))
            idx = np.concatenate([gpos[i] for i in ip] + [gneg[i] for i in ineg])
            boot[c][0].append(metric(sa[idx], lab[idx]))
            boot[c][1].append(metric(sb[idx], lab[idx]))

    def line(label, n, pa, pb, ba, bb):
        diff = ba - bb
        (la, ha), (lb, hb), (ld, hd) = ci(ba), ci(bb), ci(diff)
        p = np.mean(diff >= 0) if lower else np.mean(diff <= 0)
        print(f'{label:12s} {n:8s}  {pa:.3f} [{la:.3f}, {ha:.3f}]  {pb:.3f} [{lb:.3f}, {hb:.3f}]  '
              f'{pa - pb:+.3f} [{ld:+.3f}, {hd:+.3f}]  {p:.3f}')

    print(f'\nA = {a.a_method} ({a.a}),  B = {a.b_method} ({a.b}),  перевыборок: {a.n},  режим: ' +
          ('по полосам (кластерный)' if a.by_strip else 'по квадратам (независимые, оптимистично)'))
    print(f'{"категория":12s} {"дефектов/полос":>8s}  {(name + " A [95%]"):>22s}  {(name + " B [95%]"):>22s}  {"A - B [95%]":>24s}  P(A<=B)')
    for c in cats:
        lab, sa, sb, gpos, _ = data[c]
        line(c, f'{int(lab.sum()):4d}/{len(gpos):<3d}', metric(sa, lab), metric(sb, lab), np.array(boot[c][0]), np.array(boot[c][1]))
    line('СРЕДНЕЕ', '', np.mean([metric(data[c][1], data[c][0]) for c in cats]), np.mean([metric(data[c][2], data[c][0]) for c in cats]),
         np.nanmean(np.array([boot[c][0] for c in cats]), axis=0), np.nanmean(np.array([boot[c][1] for c in cats]), axis=0))
    if lower:
        print('Метрика: доля ложных тревог при полноте 95 % (меньше - лучше); последний столбец: доля перевыборок, где A не лучше B.')
    print('\nКак читать: если интервал «A - B» целиком выше нуля, преимущество A надёжно; если он захватывает ноль - различие в пределах случайности.')


if __name__ == '__main__':
    main()
