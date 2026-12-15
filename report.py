import argparse
import glob
import json
import os
import time

import numpy as np

from bootstrap_ci import compare_files, format_comparison, strip_id
from common import auroc, category_metric, fpr_at_tpr, load_records, time_records
from pixel_eval import pixel_auroc

MIN_DEF = 5
ROWS = [('plain', 'ours', 'plain'), ('light', 'light', 'affine'), ('ours (full)', 'ours', 'affine_iso'),
        ('PatchCore A', 'pcA', 'patchcore_A'), ('PatchCore B', 'pcB', 'patchcore_B'), ('PaDiM', 'padim', 'padim'),
        ('AnomalyDINO-S', 'anomalydino', 'anomalydino'), ('AnomalyDINO-S +D4', 'anomalydino_d4', 'anomalydino_d4')]
ROW = {lab: (stem, meth) for lab, stem, meth in ROWS}
DESIGNS = [('s0', 1, 'ОСНОВНОЙ НАБОР, 1 эталон'), ('s0', 4, 'ОСНОВНОЙ НАБОР, 4 эталона'), ('ctrl', 1, 'КОНТРОЛЬ (норма из дефектных полос), 1 эталон')]
PIXEL_SPECS = [('plain', 'ours_plain', 4), ('light', 'ours_affine', 4), ('ours', 'ours_affine_iso', 4), ('patchcore_A', 'patchcore_A', 0),
               ('patchcore_B', 'patchcore_B', 0), ('anomalydino', 'anomalydino', 0), ('anomalydino_d4', 'anomalydino_d4', 0)]
PAIRS = [('ours (full)', 'PatchCore A', ('auroc', 'fpr95')), ('ours (full)', 'PatchCore B', ('auroc', 'fpr95')), ('ours (full)', 'PaDiM', ('auroc', 'fpr95')),
         ('light', 'PatchCore A', ('auroc',)), ('ours (full)', 'AnomalyDINO-S', ('auroc', 'fpr95')), ('ours (full)', 'AnomalyDINO-S +D4', ('auroc', 'fpr95')),
         ('light', 'AnomalyDINO-S', ('auroc',)), ('PatchCore A', 'AnomalyDINO-S', ('auroc',)), ('PatchCore B', 'AnomalyDINO-S', ('auroc',)),
         ('PatchCore A', 'AnomalyDINO-S +D4', ('auroc',)), ('PatchCore B', 'AnomalyDINO-S +D4', ('auroc',)),
         ('AnomalyDINO-S +D4', 'AnomalyDINO-S', ('auroc',)), ('ours (full)', 'plain', ('auroc',)), ('light', 'plain', ('auroc',))]


class Results:
    def __init__(self, res):
        self.res, self._rec, self._cmp = res, {}, {}

    def path(self, stem, design, k):
        return os.path.join(self.res, f'{stem}_{design}_{k}.json')

    def records(self, path):
        if path not in self._rec:
            self._rec[path] = load_records(path)
        return self._rec[path]

    def stats(self, path, method, k=None, metric=auroc):
        recs = self.records(path)
        return None if recs is None else category_metric(recs, method, k, metric)

    def table(self, design, k, metric=auroc):
        out = {lab: self.stats(self.path(stem, design, k), meth, k, metric) for lab, stem, meth in ROWS}
        return {lab: s for lab, s in out.items() if s}

    def kept(self, design, k):
        t = self.table(design, k)
        if not t:
            return [], []
        s = next(iter(t.values()))
        return [c for c in sorted(s) if s[c][1] >= MIN_DEF], [c for c in sorted(s) if s[c][1] < MIN_DEF]

    def seconds_per_tile(self, path, method, cats):
        recs = self.records(path)
        if recs is None:
            return None
        t = time_records(recs, method)
        v = [t[c]['seconds_total'] / t[c]['n_images'] for c in cats if c in t and t[c].get('n_images')]
        return float(np.mean(v)) if v else None

    def compare(self, fa, ma, fb, mb, k, exclude, metric='auroc', n=2000, notes=None):
        key = (fa, ma, fb, mb, k, tuple(exclude), metric, n)
        if key not in self._cmp:
            fpr = metric == 'fpr95'
            try:
                self._cmp[key] = compare_files(fa, ma, k, fb, mb, k, exclude=exclude, by_strip=True, metric=fpr_at_tpr if fpr else auroc,
                                               lower=fpr, n=n, seed=0, log=notes.append if notes is not None else (lambda *_: None))
            except ValueError:
                self._cmp[key] = None
        return self._cmp[key]

    def mean_of(self, stem, design, k, meth, cats):
        return mean_over(self.stats(self.path(stem, design, k), meth, k), cats)


def mean_over(stats, cats):
    if not stats or any(c not in stats for c in cats):
        return float('nan')
    return float(np.mean([stats[c][0] for c in cats]))


def verdict(lo, hi):
    if lo != lo:
        return 'нет данных'
    if lo > 0:
        return 'лучше'
    return 'хуже' if hi < 0 else f'различие не обнаружено (не исключены различия от {lo:+.3f} до {hi:+.3f})'


def f3(x):
    return '  -  ' if x != x else f'{x:.3f}'


def section_header(R, P):
    P('######## ОТЧЁТ ########')
    P(time.strftime('%Y-%m-%d %H:%M'))
    env = os.path.join(R.res, 'environment.txt')
    P('\n==== Окружение прогона (для раздела Reproduction) ====')
    P(open(env, encoding='utf-8').read().rstrip() if os.path.exists(env) else '   нет environment.txt')
    light = os.path.join(R.res, 'logs', 'light.log')
    if os.path.exists(light):
        P('\n==== Освещённость полос AITEX (таблица в статье) ====')
        P(open(light, encoding='utf-8').read().rstrip())


def section_data(R, P):
    P('\n==== Состав наборов (число снимков; в скобках полос) и правило исключения (< %d дефектных) ====' % MIN_DEF)
    for design, k, title in DESIGNS:
        recs = R.records(R.path('ours', design, k))
        if recs is None:
            continue
        P(f'  {title}:')
        by = {}
        for r in recs:
            if r['key'] != '__time__' and r['method'] == 'plain':
                by.setdefault(r['category'], []).append(r)
        for c, rs in sorted(by.items()):
            d, g = [x for x in rs if x['label']], [x for x in rs if not x['label']]
            P(f'    {c}: дефектных {len(d)} ({len({strip_id(x["key"]) for x in d})} полос), '
              f'нормальных {len(g)} ({len({strip_id(x["key"]) for x in g})} полос)' + ('   <- ИСКЛЮЧЕНА правилом' if len(d) < MIN_DEF else ''))


def section_main(R, P):
    for design, k, title in DESIGNS:
        t = R.table(design, k)
        P(f'\n==== {title}: AUROC по изображению ====')
        if not t:
            P('   нет файлов')
            continue
        kept, dropped = R.kept(design, k)
        cats = kept + dropped
        P(f'{"метод":20s} ' + ' '.join(f'{c[-2:] + ("*" if c in dropped else ""):>6s}' for c in cats) +
          f'  | {"среднее":>7s} {"FPR95":>6s} {"с/снимок":>9s}    (среднее по {len(kept)} учитываемым тканям)')
        fp = R.table(design, k, fpr_at_tpr)
        for lab, s in t.items():
            stem, meth = ROW[lab]
            sec = R.seconds_per_tile(R.path(stem, design, k), meth, kept)
            P(f'{lab:20s} ' + ' '.join(f'{(f3(s[c][0]) if c in s else "-"):>6s}' for c in cats) +
              f'  | {f3(mean_over(s, kept)):>7s} {f3(mean_over(fp[lab], kept)):>6s} {"-" if sec is None else f"{sec:9.3f}"}')
        if dropped:
            P('   * ткань не входит в среднее (мало дефектных снимков)')


def section_ad_table(R, P):
    P('\n==== Таблица tab:ad (AUROC по изображению, среднее по учитываемым тканям; с/снимок: основной набор, 1 эталон) ====')
    P(f'{"метод":20s} {"1 эт.":>7s} {"4 эт.":>7s} {"контроль":>9s} {"с/снимок":>9s}')
    kept1 = R.kept('s0', 1)[0]
    for lab, stem, meth in ROWS:
        vals = [R.mean_of(stem, design, k, meth, R.kept(design, k)[0]) for design, k, _ in DESIGNS]
        sec = R.seconds_per_tile(R.path(stem, 's0', 1), meth, kept1)
        P(f'{lab:20s} ' + ' '.join(f'{f3(v):>7s}' if i < 2 else f'{f3(v):>9s}' for i, v in enumerate(vals)) + f' {"-" if sec is None else f"{sec:9.3f}"}')
    P('с/снимок = (построение банка по эталону + оценка всех тестовых снимков) / число снимков; у PatchCore включены накладные расходы anomalib.')


def best_of(R, design, k, labels, kept):
    best = (None, float('nan'))
    for lab in labels:
        v = R.mean_of(*ROW[lab][:1], design, k, ROW[lab][1], kept)
        if v == v and (best[0] is None or v > best[1]):
            best = (lab, v)
    return best


def section_decision(R, P, n):
    P('\n######## РЕШАЮЩЕЕ ПРАВИЛО (поправка 3 к протоколу) ########')
    P('Разность = AUROC нашего метода минус конкурента, среднее по учитываемым тканям, 95 %% интервал парного бутстрэпа по полосам (%d перевыборок).' % n)
    for design, k, title in DESIGNS:
        kept, dropped = R.kept(design, k)
        if not kept:
            continue
        P(f'\n--- {title} ---')
        for comp, labels in (('PatchCore', ['PatchCore A', 'PatchCore B']), ('AnomalyDINO-S', ['AnomalyDINO-S', 'AnomalyDINO-S +D4'])):
            lab, v = best_of(R, design, k, labels, kept)
            if lab is None:
                P(f'  {comp}: нет файлов')
                continue
            for ours in ('ours (full)', 'light'):
                res = R.compare(R.path(ROW[ours][0], design, k), ROW[ours][1], R.path(ROW[lab][0], design, k), ROW[lab][1], k, dropped)
                if res is not None:
                    m = res['mean']
                    P(f'  {ours:12s} против {lab} (лучший из {comp}, AUROC {v:.3f}): наш {m["a"]:.3f}, '
                      f'разность {m["diff"]:+.3f} [{m["ci_diff"][0]:+.3f}, {m["ci_diff"][1]:+.3f}]  ->  {verdict(*m["ci_diff"])}')
            if comp == 'PatchCore':
                a, b = R.stats(R.path('ours', design, k), 'affine_iso', k), R.stats(R.path(ROW[lab][0], design, k), ROW[lab][1], k)
                if a and b and all(c in a and c in b for c in kept):
                    wins = sum(a[c][0] > b[c][0] for c in kept)
                    P(f'      правило первой версии: наш не хуже в среднем: {mean_over(a, kept) >= v}; побед по тканям {wins} из {len(kept)} (нужно не меньше половины)')
        P('  (поправка: если AnomalyDINO-S лучше, это пишется прямо в аннотации и заключении)')


def pair_block(R, P, title, fa, ma, fb, mb, k, dropped, metric='auroc', n=2000):
    notes = []
    res = R.compare(fa, ma, fb, mb, k, dropped, metric, n, notes)
    P(f'\n######## {title} [{metric}] ########')
    if res is None:
        P(f'   нет файла {os.path.basename(fa)} или {os.path.basename(fb)}')
        return
    for x in notes:
        P(x)
    P(format_comparison(res))


def section_intervals(R, P, n):
    P('\n######## ДОВЕРИТЕЛЬНЫЕ ИНТЕРВАЛЫ (парный бутстрэп по полосам; A - B) ########')
    P('Читать так: интервал целиком выше нуля (для FPR95 ниже нуля) - A надёжно лучше; захватывает ноль - различие в пределах случайности.')
    for design, k, title in DESIGNS:
        kept, dropped = R.kept(design, k)
        for a, b, metrics in (PAIRS if kept else []):
            if design == 'ctrl' and 'PaDiM' in (a, b):
                continue
            for metric in metrics:
                pair_block(R, P, f'{title}: {a} против {b}', R.path(ROW[a][0], design, k), ROW[a][1], R.path(ROW[b][0], design, k), ROW[b][1], k, dropped, metric, n)


def section_pixel(R, P, paths, refresh):
    P('\n==== AUROC по пикселям, единая функция для всех методов (сетка 256x256, каждый 2-й пиксель; crop - обрезка рамки в px) ====')
    setups = [('s0', k, os.path.join(paths['aitex'], 's0', f'{k}shot')) for k in (1, 4)] + \
             [(f'mvtec_{c}', 1, os.path.join(paths['mvtec'], f'{c}_1shot')) for c in ('none', 'light', 'rot90')]
    out = {}
    for design, k, root in setups:
        cache, maps_dir = os.path.join(R.res, f'pixel_{design}_{k}.json'), os.path.join(R.res, 'maps', f'{design}_{k}')
        if not os.path.isdir(maps_dir):
            continue
        cats = R.kept('s0', k)[0] if design == 's0' else sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, '*')) if os.path.isdir(p))
        if os.path.exists(cache) and not refresh:
            r = json.load(open(cache, encoding='utf-8'))['results']
        else:
            r = pixel_auroc(root, maps_dir, cats, k, PIXEL_SPECS)
            json.dump({'cats': cats, 'results': r}, open(cache, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        out[(design, k)] = r
        if design == 's0':
            for crop, v in r.items():
                P(f'  основной набор, {k} эт., {crop}: ' + ', '.join(f'{m} {x:.3f}' for m, x in v['mean'].items() if x == x))
    return out


def section_times(R, P):
    P('\n==== Время на снимок 256x256 (с), основной набор, 1 эталон, все методы на этой машине (подробнее: environment.txt) ====')
    kept = R.kept('s0', 1)[0]
    for lab, stem, meth in ROWS:
        sec = R.seconds_per_tile(R.path(stem, 's0', 1), meth, kept)
        rec = R.records(R.path(stem, 's0', 1))
        extra = ''
        if rec and stem.startswith('anomalydino'):
            t = time_records(rec, meth)
            v = [t[c]['seconds_per_image'] for c in kept if c in t and t[c].get('seconds_per_image')]
            extra = f'   (только оценка снимков, без построения банка: {np.mean(v):.3f})' if v else ''
        P(f'  {lab:20s} ' + ('-' if sec is None else f'{sec:.3f}') + extra)


def section_ablation(R, P, n):
    kept, dropped = R.kept('s0', 1)
    r = lambda f: os.path.join(R.res, f + '.json')
    P('\n==== АБЛЯЦИЯ (основной набор, 1 эталон): AUROC по изображению ====')
    variants = [('plain', 'ours_s0_1', 'plain'), ('centring only (s=1)', 'abl_1_center_only', 'affine'),
                ('fit, unbounded, no norm', 'abl_2_fit_unbounded', 'affine'), ('fit, unbounded, norm', 'abl_3_fit_unbounded_norm', 'affine'),
                ('fit, bounded, no norm', 'abl_4_fit_bounded_nonorm', 'affine'), ('fit, bounded, norm (light)', 'light_s0_1', 'affine'),
                ('light + local brightness', 'abl_5_fit_plus_brightness', 'affine'), ('isometries, no brightness', 'abl_6_iso_no_brightness', 'affine_iso'),
                ('full (iso + brightness)', 'ours_s0_1', 'affine_iso'), ('PatchCore A', 'pcA_s0_1', 'patchcore_A')]
    P(f'{"вариант":28s} ' + ' '.join(f'{c[-2:]:>6s}' for c in kept) + '   среднее  с (ткань 03)')
    for lab, f, meth in variants:
        s = R.stats(r(f), meth, 1)
        if not s:
            P(f'{lab:28s} нет файла {f}.json')
            continue
        t = time_records(R.records(r(f)), meth).get('fabric_03', {}).get('seconds_total')
        P(f'{lab:28s} ' + ' '.join(f3(s[c][0]) if c in s else '  -  ' for c in kept) + f'   {f3(mean_over(s, kept))}   ' + ('-' if t is None else f'{t:.0f}'))
    pairs = [('centring only - plain', 'abl_1_center_only', 'affine', 'ours_s0_1', 'plain'), ('light - plain', 'light_s0_1', 'affine', 'ours_s0_1', 'plain'),
             ('full - plain', 'ours_s0_1', 'affine_iso', 'ours_s0_1', 'plain'), ('light - centring only', 'light_s0_1', 'affine', 'abl_1_center_only', 'affine'),
             ('unbounded no-norm - centring only', 'abl_2_fit_unbounded', 'affine', 'abl_1_center_only', 'affine'),
             ('unbounded norm - centring only', 'abl_3_fit_unbounded_norm', 'affine', 'abl_1_center_only', 'affine'),
             ('bounded no-norm - centring only', 'abl_4_fit_bounded_nonorm', 'affine', 'abl_1_center_only', 'affine'),
             ('full - light', 'ours_s0_1', 'affine_iso', 'light_s0_1', 'affine'),
             ('light + brightness - light', 'abl_5_fit_plus_brightness', 'affine', 'light_s0_1', 'affine'),
             ('isometries no brightness - light', 'abl_6_iso_no_brightness', 'affine_iso', 'light_s0_1', 'affine')]
    P('\n  Парные разности (среднее по тканям, интервал по полосам):')
    for lab, fa, ma, fb, mb in pairs:
        res = R.compare(r(fa), ma, r(fb), mb, 1, dropped, 'auroc', n)
        m = res and res['mean']
        P(f'    {lab:36s} ' + ('нет файла' if res is None else f'{m["diff"]:+.3f} [{m["ci_diff"][0]:+.3f}, {m["ci_diff"][1]:+.3f}]'))
    base = {'light': mean_over(R.stats(r('light_s0_1'), 'affine', 1), kept), 'full': mean_over(R.stats(r('ours_s0_1'), 'affine_iso', 1), kept)}
    P('\n==== ЧУВСТВИТЕЛЬНОСТЬ К ПАРАМЕТРАМ (1 эталон; параметры метода зафиксированы заранее, это проверка, не подбор) ====')
    P(f'  (опорные значения: light {f3(base["light"])}, full {f3(base["full"])})')
    for f in sorted(glob.glob(os.path.join(R.res, 'sens_*.json'))):
        for m in sorted({x['method'] for x in R.records(f) or []}):
            s = R.stats(f, m, 1)
            P(f'  {os.path.basename(f)[:-5]:24s} {m:11s} {f3(mean_over(s, kept))}   ' + ' '.join(f'{c[-2:]}:{s[c][0]:.3f}' for c in kept if c in s))
    P('\n==== ОБЩЕЕ УСИЛЕНИЕ ЯРКОСТИ ТЕСТОВЫХ СНИМКОВ (1 эталон; множитель на тестовый снимок, без обрезки) ====')
    P(f'{"усиление":>9s} {"centring":>9s} {"light":>7s} {"full":>7s}')
    rows = [('1.0', (mean_over(R.stats(r('abl_1_center_only'), 'affine', 1), kept), base['light'], base['full']))]
    rows += [(g, tuple(mean_over(R.stats(r(f'gain_{g}_{tag}'), meth, 1), kept) for tag, meth in (('center', 'affine'), ('light', 'affine'), ('full', 'affine_iso'))))
             for g in ('0.7', '0.85', '1.2', '1.4')]
    for g, vals in rows:
        P(f'{g:>9s} ' + ' '.join(f'{f3(v):>{w}s}' for v, w in zip(vals, (9, 7, 7))))


def section_seeds(R, P):
    P('\n==== РАЗБРОС ПО ВЫБОРУ ЭТАЛОНА (1 эталон; seed 0 - основной набор, seed 1-5 - другие случайные полосы и позиции) ====')
    methods = [('plain', 'ours', 'plain'), ('light', 'light', 'affine'), ('ours (full)', 'ours', 'affine_iso'),
               ('PatchCore A', 'pcA', 'patchcore_A'), ('AnomalyDINO-S', 'anomalydino', 'anomalydino')]
    rows = {lab: [] for lab, _, _ in methods}
    for s in range(6):
        kept = R.kept(f's{s}', 1)[0]
        vals = {lab: R.mean_of(stem, f's{s}', 1, meth, kept) if kept else float('nan') for lab, stem, meth in methods}
        for lab, v in vals.items():
            rows[lab].append(v)
        if any(v == v for v in vals.values()):
            P(f'  seed {s}: ' + '  '.join(f'{k} {f3(v)}' for k, v in vals.items()))
    for lab, v in rows.items():
        v = [x for x in v if x == x]
        if len(v) > 1:
            P(f'  {lab:14s} среднее {np.mean(v):.3f}, ст. откл. {np.std(v, ddof=1):.3f}, мин {min(v):.3f}, макс {max(v):.3f} (n={len(v)})')
    for other in ('PatchCore A', 'AnomalyDINO-S'):
        d = [a - b for a, b in zip(rows['ours (full)'], rows[other]) if a == a and b == b]
        if len(d) > 1:
            P(f'  наш - {other}: среднее {np.mean(d):+.3f}, мин {min(d):+.3f}, макс {max(d):+.3f}, положительна в {sum(x > 0 for x in d)} из {len(d)}')


def section_mvtec(R, P, pixel):
    P('\n==== ТЕКСТУРЫ MVTec AD, 1 эталон: AUROC по изображению (по пикселям, единая функция) ====')
    cols = [('plain', 'ours', 'plain'), ('ours', 'ours', 'affine_iso'), ('ours w=0', 'oursnb', 'affine_iso'), ('PatchCore A', 'pcA', 'patchcore_A'),
            ('PatchCore B', 'pcB', 'patchcore_B'), ('AnomalyDINO', 'anomalydino', 'anomalydino'), ('AD +D4', 'anomalydino_d4', 'anomalydino_d4')]
    pixmap = {'plain': 'plain', 'ours': 'ours', 'PatchCore A': 'patchcore_A', 'PatchCore B': 'patchcore_B', 'AnomalyDINO': 'anomalydino', 'AD +D4': 'anomalydino_d4'}
    for cond in ('none', 'light', 'rot90'):
        design = f'mvtec_{cond}'
        tabs = {lab: R.stats(R.path(stem, design, 1), meth, 1) for lab, stem, meth in cols}
        tabs = {k: v for k, v in tabs.items() if v}
        if not tabs:
            continue
        P(f'\n  условие тестовых снимков: {cond}')
        cats = sorted(set().union(*[set(t) for t in tabs.values()]))
        P(f'  {"класс":9s} ' + ' '.join(f'{k:>15s}' for k in tabs))
        pix = pixel.get((design, 1), {}).get('crop0', {}).get('per_category', {})
        for c in cats + ['среднее']:
            cells = []
            for lab, t in tabs.items():
                img = np.mean([t[x][0] for x in cats if x in t]) if c == 'среднее' else (t[c][0] if c in t else float('nan'))
                pl, pv = pixmap.get(lab), float('nan')
                if pl in pix:
                    pv = np.nanmean([pix[pl][x] for x in cats]) if c == 'среднее' else pix[pl].get(c, float('nan'))
                cells.append(f'{f3(img)} ({f3(pv).strip()})'.rjust(15))
            P(f'  {c:9s} ' + ' '.join(cells))


def section_dagm(R, P):
    P('\n==== DAGM 2007 (дополнительный набор, в решающее правило не входит): AUROC по изображению ====')
    for k in (1, 4):
        for lab, stem, meth in ROWS:
            s = R.stats(R.path(stem, 'dagm', k), meth, k) if stem != 'padim' else None
            if s:
                P(f'  {k} эт. {lab:18s} ' + ' '.join(f'{c[-2:]}:{v[0]:.2f}' for c, v in s.items()) + f'   среднее {np.mean([v[0] for v in s.values()]):.3f}')


def section_synth(R, P):
    d = os.path.join(R.res, 'synth')
    if os.path.isdir(d):
        P('\n==== СИНТЕТИЧЕСКИЕ ОПЫТЫ (раздел 6) ====')
        for f in ('table2.txt', 'table3.txt', 'selfsim.txt'):
            if os.path.exists(os.path.join(d, f)):
                P(open(os.path.join(d, f), encoding='utf-8').read().rstrip() + '\n')


def section_problems(R, P, paths):
    from run import DEFAULT_GROUPS, build_experiments, is_done
    P('\n==== ПРОБЛЕМЫ (если пусто - всё прошло) ====')
    plan = [e for e in build_experiments(paths) if e['cats']]
    missing = []
    for group in sorted({e['group'] for e in plan}):
        es = [e for e in plan if e['group'] == group]
        if (group in DEFAULT_GROUPS or any(is_done(e, R.res) for e in es)) and not (group == 'mvtec' and not os.path.isdir(es[0]['root'])):
            missing += [e['name'] for e in es if not is_done(e, R.res)]
    P('  не посчитано или неполно: ' + (', '.join(missing) if missing else 'нет'))
    bad = [os.path.basename(f) for f in sorted(glob.glob(os.path.join(R.res, 'logs', '*.log'))) if 'Traceback' in open(f, encoding='utf-8', errors='replace').read()]
    P('  журналы с Traceback: ' + (', '.join(bad) if bad else 'нет'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default='results')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--refresh', action='store_true')
    a = ap.parse_args()
    R = Results(os.path.abspath(os.path.expanduser(a.res)))
    pj = os.path.join(R.res, 'paths.json')
    paths = json.load(open(pj, encoding='utf-8')) if os.path.exists(pj) else {'aitex': '', 'mvtec': '', 'dagm': ''}
    lines = []
    P = lines.append
    section_header(R, P)
    section_data(R, P)
    section_main(R, P)
    section_ad_table(R, P)
    section_decision(R, P, a.n)
    section_times(R, P)
    pixel = section_pixel(R, P, paths, a.refresh) if paths['aitex'] else {}
    section_intervals(R, P, a.n)
    section_ablation(R, P, a.n)
    section_seeds(R, P)
    section_mvtec(R, P, pixel)
    section_dagm(R, P)
    section_synth(R, P)
    if paths['aitex']:
        section_problems(R, P, paths)
    text = '\n'.join(lines) + '\n'
    out = os.path.join(R.res, 'REPORT.txt')
    open(out, 'w', encoding='utf-8').write(text)
    print(text)
    print('отчёт сохранён в', out)


if __name__ == '__main__':
    main()
