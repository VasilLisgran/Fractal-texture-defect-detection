import argparse
import fnmatch
import glob
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FABRICS_ALL = [f'fabric_{i:02d}' for i in range(7)]
TEXTURES_ALL = ['carpet', 'grid', 'leather', 'tile', 'wood']
GROUPS = ['main', 'ctrl', 'abl', 'sens', 'gain', 'seeds', 'mvtec', 'dagm', 'synth']
DEFAULT_GROUPS = ['main', 'ctrl', 'abl', 'mvtec', 'synth']

METHODS = {
    'ours': ('eval_mvtec.py', ['--variant', 'full', '--methods', 'plain', 'affine_iso'], ['ours_plain', 'ours_affine_iso']),
    'light': ('eval_mvtec.py', ['--variant', 'light'], ['ours_affine']),
    'pcA': ('run_patchcore.py', ['--coreset', '1.0', '--tag', 'patchcore_A'], ['patchcore_A']),
    'pcB': ('run_patchcore.py', ['--coreset', '0.1', '--tag', 'patchcore_B'], ['patchcore_B']),
    'padim': ('run_patchcore.py', ['--model', 'padim', '--tag', 'padim'], ['padim']),
    'anomalydino': ('anomalydino.py', ['--tag', 'anomalydino'], ['anomalydino']),
    'anomalydino_d4': ('anomalydino.py', ['--tag', 'anomalydino_d4', '--aug-d4'], ['anomalydino_d4']),
}
MAIN_METHODS = ['ours', 'light', 'pcA', 'pcB', 'padim', 'anomalydino', 'anomalydino_d4']
COMPARED = ['ours', 'light', 'pcA', 'pcB', 'anomalydino', 'anomalydino_d4']
EM = 'eval_mvtec.py'

ABLATION = {
    'abl_1_center_only': ['--variant', 'center'],
    'abl_2_fit_unbounded': ['--variant', 'center', '--smin', '0.6', '--smax', '0'],
    'abl_3_fit_unbounded_norm': ['--variant', 'light', '--smax', '0'],
    'abl_4_fit_bounded_nonorm': ['--variant', 'center', '--smin', '0.6', '--smax', '1.7'],
    'abl_5_fit_plus_brightness': ['--variant', 'light', '--mean-w', '0.1'],
    'abl_6_iso_no_brightness': ['--variant', 'full', '--methods', 'affine_iso', '--mean-w', '0'],
}
SENSITIVITY = {
    'sens_light_B8': ['--variant', 'light', '--block', '8'],
    'sens_light_B32': ['--variant', 'light', '--block', '32'],
    'sens_light_stride2': ['--variant', 'light', '--stride', '2'],
    'sens_light_stride8': ['--variant', 'light', '--stride', '8'],
    'sens_light_s0.5-2.0': ['--variant', 'light', '--smin', '0.5', '--smax', '2.0'],
    'sens_light_s0.8-1.25': ['--variant', 'light', '--smin', '0.8', '--smax', '1.25'],
    'sens_full_w0.03': ['--variant', 'full', '--methods', 'affine_iso', '--mean-w', '0.03'],
    'sens_full_w0.3': ['--variant', 'full', '--methods', 'affine_iso', '--mean-w', '0.3'],
}
GAIN_VARIANTS = {'light': ['--variant', 'light'], 'center': ['--variant', 'center'], 'full': ['--variant', 'full', '--methods', 'affine_iso']}


def experiment(name, group, script, root, cats, k, args, setup=None, prefixes=()):
    return dict(name=name, group=group, script=script, root=root, cats=cats, k=k, args=list(args), setup=setup, prefixes=list(prefixes))


def method_experiment(m, design, k, root, cats, group, maps=False):
    script, args, prefixes = METHODS[m]
    return experiment(f'{m}_{design}_{k}', group, script, root, cats, k, args, f'{design}_{k}' if maps else None, prefixes if maps else ())


def build_experiments(P):
    E = []
    fabrics, textures = P.get('fabrics', FABRICS_ALL), P.get('textures', TEXTURES_ALL)
    s0 = lambda k: os.path.join(P['aitex'], 's0', f'{k}shot')
    for k in (1, 4):
        E += [method_experiment(m, 's0', k, s0(k), fabrics, 'main', m != 'padim') for m in MAIN_METHODS]
    E += [method_experiment(m, 'ctrl', 1, os.path.join(P['aitex'], 'ctrl', '1shot'), fabrics, 'ctrl') for m in COMPARED]
    E += [experiment(n, 'abl', EM, s0(1), fabrics, 1, args) for n, args in ABLATION.items()]
    E += [experiment(n, 'sens', EM, s0(1), fabrics, 1, args) for n, args in SENSITIVITY.items()]
    E += [experiment(f'gain_{g}_{tag}', 'gain', EM, s0(1), fabrics, 1, args + ['--shift', f'gain{g}'])
          for g in ('0.7', '0.85', '1.2', '1.4') for tag, args in GAIN_VARIANTS.items()]
    for s in range(1, 6):
        root = os.path.join(P['aitex'], f's{s}', '1shot')
        E += [method_experiment(m, f's{s}', 1, root, fabrics, 'seeds') for m in ('ours', 'light', 'pcA', 'anomalydino')]
    for cond in ('none', 'light', 'rot90'):
        root = os.path.join(P['mvtec'], f'{cond}_1shot')
        E += [method_experiment(m, f'mvtec_{cond}', 1, root, textures, 'mvtec', True) for m in ('ours', 'pcA', 'pcB', 'anomalydino', 'anomalydino_d4')]
        E.append(experiment(f'oursnb_mvtec_{cond}_1', 'mvtec', EM, root, textures, 1, ['--variant', 'full', '--methods', 'affine_iso', '--mean-w', '0']))
    droot = os.path.join(P['dagm'], 's0')
    dcats = sorted(os.path.basename(p) for p in glob.glob(os.path.join(droot, '1shot', 'dagm_class*')))
    for k in (1, 4):
        E += [method_experiment(m, 'dagm', k, os.path.join(droot, f'{k}shot'), dcats, 'dagm') for m in COMPARED]
    return E


def run_command(args, log):
    os.makedirs(os.path.dirname(log), exist_ok=True)
    t = time.time()
    print(f'[{time.strftime("%H:%M:%S")}] {os.path.basename(log)[:-4]}', flush=True)
    with open(log, 'w', encoding='utf-8') as f:
        f.write(' '.join(map(str, args)) + '\n\n')
        f.flush()
        r = subprocess.run([sys.executable] + [str(x) for x in args], stdout=f, stderr=subprocess.STDOUT, cwd=HERE,
                           env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    print(f'     {"готово" if r.returncode == 0 else "!!! ОШИБКА, см. " + log} ({time.time() - t:.0f} с)', flush=True)
    return r.returncode == 0


def is_done(e, res):
    try:
        with open(os.path.join(res, e['name'] + '.json'), encoding='utf-8') as f:
            have = {r['category'] for r in json.load(f)['records'] if r['key'] != '__time__'}
    except Exception:
        return False
    maps = [os.path.join(res, 'maps', e['setup'], f'{p}_{c}_{e["k"]}shot.npz') for c in e['cats'] for p in e['prefixes']] if e['setup'] else []
    return set(e['cats']) <= have and all(os.path.exists(m) for m in maps)


def command(e, res, device, accelerator):
    cmd = [e['script'], '--root', e['root'], '--cat'] + e['cats'] + ['--shots', e['k']] + e['args']
    cmd += ['--device', device] if e['script'] == 'anomalydino.py' else []
    cmd += ['--accelerator', accelerator] if e['script'] == 'run_patchcore.py' else []
    cmd += ['--save-scores', os.path.join(res, e['name'] + '.json')]
    return cmd + (['--save-maps', os.path.join(res, 'maps', e['setup'])] if e['setup'] else [])


def prepared(out):
    return os.path.exists(os.path.join(out, '.prepared'))


def prepare_data(a, P, logs):
    need = lambda *groups: any(g in a.groups for g in groups)

    def step(out, args, log):
        if (a.force or not prepared(out)) and run_command(['datasets.py'] + args + ['--out', out], os.path.join(logs, log)):
            open(os.path.join(out, '.prepared'), 'w').close()

    if need('main', 'abl', 'sens', 'gain'):
        step(os.path.join(P['aitex'], 's0'), ['aitex', '--root', a.aitex, '--shots', 1, 4, '--seed', 0], 'prep_s0.log')
    if need('ctrl'):
        step(os.path.join(P['aitex'], 'ctrl'), ['aitex', '--root', a.aitex, '--shots', 1, '--seed', 0, '--variant', 'ctrl'], 'prep_ctrl.log')
    if need('seeds'):
        for s in range(1, 6):
            step(os.path.join(P['aitex'], f's{s}'), ['aitex', '--root', a.aitex, '--shots', 1, '--seed', s], f'prep_s{s}.log')
    if need('main', 'ctrl') and a.aitex and not a.quick and not os.path.exists(os.path.join(logs, 'light.log')):
        run_command(['datasets.py', 'light', '--root', a.aitex], os.path.join(logs, 'light.log'))
    if need('mvtec'):
        step(P['mvtec'], ['mvtec-shifted', '--root', a.mvtec, '--shots', 1, '--cat'] + P['textures'], 'prep_mvtec.log')
    if need('dagm') and a.dagm:
        step(os.path.join(P['dagm'], 's0'), ['dagm', '--root', a.dagm, '--shots', 1, 4, '--seed', 0], 'prep_dagm.log')


def has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def write_environment(res, device, accelerator):
    from importlib import metadata
    lines = [time.strftime('%Y-%m-%d %H:%M'), platform.platform(), 'Python ' + platform.python_version(),
             'CPU: ' + (platform.processor() or platform.machine())]
    for lib in ('numpy', 'scipy', 'pillow', 'torch', 'torchvision', 'anomalib', 'transformers'):
        try:
            lines.append(f'{lib} {metadata.version(lib)}')
        except Exception:
            lines.append(f'{lib}: не установлен')
    try:
        import torch
        ok = torch.cuda.is_available()
        lines.append('CUDA доступна: %s%s' % (ok, ', ' + torch.cuda.get_device_name(0) if ok else ''))
    except Exception:
        pass
    lines.append(f'AnomalyDINO: --device {device};  PatchCore/PaDiM: --accelerator {accelerator};  наш метод: процессор')
    with open(os.path.join(res, 'environment.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--aitex', default='')
    ap.add_argument('--mvtec', default='')
    ap.add_argument('--dagm', default='')
    ap.add_argument('--data', default='~/fractal_data')
    ap.add_argument('--res', default='results')
    ap.add_argument('--groups', nargs='+', default=DEFAULT_GROUPS, choices=GROUPS)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--accelerator', default='auto')
    ap.add_argument('--fabrics', nargs='+', default=FABRICS_ALL)
    ap.add_argument('--textures', nargs='+', default=TEXTURES_ALL)
    ap.add_argument('--only', nargs='+', default=None)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    full = lambda p: os.path.abspath(os.path.expanduser(p)) if p else ''
    res, data = full(a.res), full(a.data)
    os.makedirs(res, exist_ok=True)
    logs = os.path.join(res, 'logs')
    a.aitex, a.mvtec, a.dagm = full(a.aitex), full(a.mvtec), full(a.dagm)
    P = {'aitex': os.path.join(data, 'aitex'), 'mvtec': os.path.join(data, 'mvtec_shifted'), 'dagm': os.path.join(data, 'dagm'),
         'fabrics': a.fabrics, 'textures': a.textures}
    with open(os.path.join(res, 'paths.json'), 'w', encoding='utf-8') as f:
        json.dump(P, f, indent=1)
    a.groups = ['main'] if a.quick else list(a.groups)
    if 'dagm' in a.groups and not a.dagm and not prepared(os.path.join(P['dagm'], 's0')):
        a.groups.remove('dagm')
    if 'mvtec' in a.groups and not a.mvtec and not prepared(P['mvtec']):
        print('!!! группа mvtec пропущена: укажите --mvtec <папка MVTec AD>')
        a.groups.remove('mvtec')
    if any(g in a.groups for g in ('main', 'ctrl', 'abl', 'sens', 'gain', 'seeds')) and not a.aitex and not prepared(os.path.join(P['aitex'], 's0')):
        sys.exit('нужен --aitex <папка с исходным AITEX> (в ней NODefect_images, Defect_images, Mask_images)')
    accelerator = ('gpu' if has_cuda() else 'cpu') if a.accelerator == 'auto' else a.accelerator

    if not a.dry_run:
        prepare_data(a, P, logs)
        write_environment(res, a.device, accelerator)
    plan = [e for e in build_experiments(P) if e['group'] in a.groups]
    if a.only:
        plan = [e for e in plan if any(fnmatch.fnmatch(e['name'], pat) for pat in a.only)]
    if a.quick:
        plan = [dict(e, cats=['fabric_03']) for e in plan if e['k'] == 1 and e['name'].split('_')[0] in ('ours', 'light', 'anomalydino')]
    if a.dry_run:
        for e in plan:
            print(('  [готово] ' if is_done(e, res) else '  [нужно]  ') + ' '.join(map(str, command(e, res, a.device, accelerator))))
        print(f'\nвсего опытов: {len(plan)}, не посчитано: {sum(not is_done(e, res) for e in plan)}')
        return

    failed = []
    for i, e in enumerate(plan, 1):
        if a.force or not is_done(e, res):
            print(f'--- опыт {i} из {len(plan)}: {e["name"]}')
            if not run_command(command(e, res, a.device, accelerator), os.path.join(logs, e['name'] + '.log')) or not is_done(e, res):
                failed.append(e['name'])
    if 'synth' in a.groups and not a.quick and (a.force or not os.path.exists(os.path.join(res, 'synth', 'selfsim.txt'))):
        run_command(['synthetic.py', '--out', os.path.join(res, 'synth')], os.path.join(logs, 'synth.log'))
    print('\n=== Готово. Не удались: ' + (', '.join(failed) if failed else 'нет') + '. Дальше: python report.py --res ' + a.res)


if __name__ == '__main__':
    main()
