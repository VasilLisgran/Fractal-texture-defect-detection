import argparse
import re
import warnings

import numpy as np

from common import auroc, fpr_at_tpr, load_records, tile_scores

warnings.filterwarnings('ignore')
STRIP = re.compile(r'^(?:[^/]+)/(.+)_t\d+\.png$')


def strip_id(key):
    m = STRIP.match(key)
    return m.group(1) if m else key


def ci(x):
    x = np.asarray(x)
    x = x[~np.isnan(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)


def paired_bootstrap(A, B, exclude=(), by_strip=True, metric=auroc, lower=False, n=2000, seed=0, log=print):
    cats = sorted(set(A) & set(B) - set(exclude))
    if not cats:
        raise ValueError('нет общих категорий: проверьте имена методов и число эталонов')
    rng = np.random.default_rng(seed)
    data = {}
    for c in cats:
        keys = sorted(set(A[c]) & set(B[c]))
        if len(set(A[c]) ^ set(B[c])):
            log(f'  {c}: {len(set(A[c]) ^ set(B[c]))} снимков есть только у одного метода - исключены')
        lab = np.array([A[c][k][0] for k in keys])
        sa = np.array([A[c][k][1] for k in keys])
        sb = np.array([B[c][k][1] for k in keys])
        groups = {}
        for i, k in enumerate(keys):
            groups.setdefault((int(lab[i]), strip_id(k) if by_strip else k), []).append(i)
        gpos = [np.array(v) for (l, _), v in groups.items() if l == 1]
        gneg = [np.array(v) for (l, _), v in groups.items() if l == 0]
        data[c] = (lab, sa, sb, gpos, gneg)
    boot = {c: ([], []) for c in cats}
    for _ in range(n):
        for c in cats:
            lab, sa, sb, gpos, gneg = data[c]
            ip = rng.integers(0, len(gpos), len(gpos))
            ineg = rng.integers(0, len(gneg), len(gneg))
            idx = np.concatenate([gpos[i] for i in ip] + [gneg[i] for i in ineg])
            boot[c][0].append(metric(sa[idx], lab[idx]))
            boot[c][1].append(metric(sb[idx], lab[idx]))

    def row(pa, pb, ba, bb, **extra):
        diff = ba - bb
        return {'a': pa, 'b': pb, 'diff': pa - pb, 'ci_a': ci(ba), 'ci_b': ci(bb), 'ci_diff': ci(diff),
                'p': np.nan if np.isnan(diff).all() else float(np.mean(diff >= 0) if lower else np.mean(diff <= 0)), **extra}

    rows = {c: row(metric(data[c][1], data[c][0]), metric(data[c][2], data[c][0]), np.array(boot[c][0]), np.array(boot[c][1]),
                   n_pos=int(data[c][0].sum()), n_groups=len(data[c][3])) for c in cats}
    rows['mean'] = row(np.mean([metric(data[c][1], data[c][0]) for c in cats]), np.mean([metric(data[c][2], data[c][0]) for c in cats]),
                       np.nanmean([boot[c][0] for c in cats], axis=0), np.nanmean([boot[c][1] for c in cats], axis=0))
    return {'cats': cats, 'per_cat': {c: rows[c] for c in cats}, 'mean': rows['mean'], 'metric': 'FPR95' if lower else 'AUROC'}


def format_comparison(res):
    name = res['metric']

    def line(label, n, r):
        return (f'{label:12s} {n:8s}  {r["a"]:.3f} [{r["ci_a"][0]:.3f}, {r["ci_a"][1]:.3f}]  {r["b"]:.3f} [{r["ci_b"][0]:.3f}, {r["ci_b"][1]:.3f}]  '
                f'{r["diff"]:+.3f} [{r["ci_diff"][0]:+.3f}, {r["ci_diff"][1]:+.3f}]  {r["p"]:.3f}')
    lines = [f'{"категория":12s} {"дефектов/полос":>8s}  {(name + " A [95%]"):>22s}  {(name + " B [95%]"):>22s}  {"A - B [95%]":>24s}  P(A<=B)']
    lines += [line(c, f'{res["per_cat"][c]["n_pos"]:4d}/{res["per_cat"][c]["n_groups"]:<3d}', res['per_cat'][c]) for c in res['cats']]
    return '\n'.join(lines + [line('СРЕДНЕЕ', '', res['mean'])])


def compare_files(fa, ma, ka, fb, mb, kb, **kw):
    ra, rb = load_records(fa), load_records(fb)
    if ra is None or rb is None:
        return None
    return paired_bootstrap(tile_scores(ra, ma, ka), tile_scores(rb, mb, kb), **kw)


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
    fpr = a.metric == 'fpr95'
    res = compare_files(a.a, a.a_method, a.a_shots, a.b, a.b_method, a.b_shots, exclude=a.exclude, by_strip=a.by_strip,
                        metric=fpr_at_tpr if fpr else auroc, lower=fpr, n=a.n, seed=a.seed)
    if res is None:
        raise SystemExit('не удалось прочитать файлы оценок')
    print(f'\nA = {a.a_method} ({a.a}),  B = {a.b_method} ({a.b}),  перевыборок: {a.n},  режим: ' +
          ('по полосам (кластерный)' if a.by_strip else 'по квадратам (независимые, оптимистично)'))
    print(format_comparison(res))
    if fpr:
        print('Метрика: доля ложных тревог при полноте 95 % (меньше - лучше); последний столбец: доля перевыборок, где A не лучше B.')
    print('\nКак читать: если интервал "A - B" целиком выше нуля, преимущество A надёжно; если он захватывает ноль - различие в пределах случайности.')


if __name__ == '__main__':
    main()
