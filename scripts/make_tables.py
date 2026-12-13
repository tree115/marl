"""Rebuild every number of the report's result tables from the raw results in results/.

    python scripts/make_tables.py            # writes reports/tables.md and reports/tables.json, prints the markdown

Inputs (all produced by the two submitted notebooks or by scripts/panel_eval.py; nothing is typed by hand):
  results/main/{lomaqt,ppot}_e{321,322,323}_h{457,458,459}/   results_A.json, training_stats.json of the 6 main runs
  results/ablation/{lomaqt,ppot}_{no_online,no_rl,no_teacher}/ the same files for the ablation runs (seed 321, 457)
  results/eval/eval_rows.jsonl                                 head-to-head / temperature / equal-step matches
Tables (labels as in main.tex): tab:subA, tab:fair, tab:abl, tab:easy, tab:temp, the equal-step check of F6.
A missing input leaves its cells as 'n/a' instead of failing, so the script runs at any stage.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
FAMS = {'lomaqt': 'LOMAQ-T', 'ppot': 'PPO-T'}
ROWS = [('easy_to_easy', 'easy→easy'), ('hard_to_hard', 'hard→hard'), ('easy_to_hard', 'easy→hard')]
OPP = {'random': 'random', 'base_policy': 'base'}


def score(m):
    return 0.8 * (m['win'] + 0.5 * m['draw']) + 0.2 * (m['kill_pct'] - m['death_pct'] + 100) / 200


def ms(xs, nd=1, scale=1.0):
    """mean ± sample std (ddof=1) over runs, the convention of every mean±std in the report."""
    xs = [x * scale for x in xs if x is not None]
    if not xs:
        return 'n/a'
    if len(xs) == 1:
        return f'{xs[0]:.{nd}f}'
    return f'{np.mean(xs):.{nd}f} ± {np.std(xs, ddof=1):.{nd}f}'


def load_run(d):
    p = os.path.join(d, 'results_A.json')
    if not os.path.exists(p):
        return None
    r = json.load(open(p, encoding='utf-8'))
    st = json.load(open(os.path.join(d, 'training_stats.json'), encoding='utf-8'))
    rows = {(x['experiment'], x['opponent']): x['metrics'] for x in r['rows'] if x.get('metrics')}
    return dict(rows=rows, phases=st['phases'], seeds=st['train_seeds'])


def main_runs(fam):
    return [x for x in (load_run(d) for d in sorted(glob.glob(os.path.join(RES, 'main', f'{fam}_e*')))) if x]


def metric(run, exp, opp, key):
    m = run['rows'].get((exp, opp)) if run else None
    return None if m is None else (score(m) if key == 'S' else m[key])


def steps(run, phase):
    return run['phases'][phase]['env_steps'] if run else None


def tab_subA(out, J):
    out += ['## tab:subA: Subtask A (official evaluate()), mean ± std over the 3 runs', '',
            '| Family | Row | Opponent | Win % | Draw % | Kill % | Death % | K/D |', '|---|---|---|---|---|---|---|---|']
    for fam, label in FAMS.items():
        runs = main_runs(fam)
        J['subA'][fam] = {}
        for exp, el in ROWS:
            for opp, ol in OPP.items():
                g = lambda k: [metric(r, exp, opp, k) for r in runs]  # noqa: E731
                kd = [None if v is None else (float('inf') if v > 1000 else v) for v in g('kd_ratio')]
                kd_s = '∞' if all(v == float('inf') for v in kd if v is not None) else ms(kd, 2)
                out.append(f"| {label} | {el} | {ol} | {ms(g('win'), 1, 100)} | {ms(g('draw'), 1, 100)} | "
                           f"{ms(g('kill_pct'))} | {ms(g('death_pct'))} | {kd_s} |")
                J['subA'][fam][f'{exp}/{opp}'] = {k: g(k) for k in ('win', 'draw', 'kill_pct', 'death_pct')}
    out.append('')


def eval_rows():
    p = os.path.join(RES, 'eval', 'eval_rows.jsonl')
    if not os.path.exists(p):
        return []
    rows = [json.loads(line) for line in open(p, encoding='utf-8') if line.strip()]
    return list({(r['group'], r['red'], r['blue']): r for r in rows}.values())


def h2h_s(E, group, red, blue):
    r = [x for x in E if x['group'] == group and x['red'] == red and x['blue'] == blue]
    return r[0]['score'] if r else None


def tab_fair(out, J, E):
    out += ['## tab:fair: the two families under the shared protocol (mean ± std over the 3 runs)', '',
            '| Metric | LOMAQ-T | PPO-T |', '|---|---|---|']
    R = {f: main_runs(f) for f in FAMS}
    line = lambda name, fn, nd=1, sc=1.0: out.append(  # noqa: E731
        f"| {name} | {ms([fn(r) for r in R['lomaqt']], nd, sc)} | {ms([fn(r) for r in R['ppot']], nd, sc)} |")
    line('Easy env steps in 13 min (k)', lambda r: steps(r, 'easy'), 1, 1e-3)
    line('Hard env steps in 42 min (k)', lambda r: steps(r, 'hard'), 1, 1e-3)
    line('Win vs base hard→hard (%)', lambda r: metric(r, 'hard_to_hard', 'base_policy', 'win'), 1, 100)
    line('S vs base hard→hard', lambda r: metric(r, 'hard_to_hard', 'base_policy', 'S'), 3)
    line('Win vs base easy→hard (%)', lambda r: metric(r, 'easy_to_hard', 'base_policy', 'win'), 1, 100)
    line('S vs base easy→hard', lambda r: metric(r, 'easy_to_hard', 'base_policy', 'S'), 3)
    J['fair'] = {}
    opps = [('teacher', 'S vs teacher bot'), ('mappo_rl', 'S vs MAPPO-RL'), ('lomaq_pfsp', 'S vs LOMAQ-PFSP'),
            ('lomaq_bot', 'S vs LOMAQ-Bot'), ('base', 'S vs base (h2h run)')]
    for o, name in opps:
        v = {f: [h2h_s(E, 'h2h', f'{f}_s{s}', o) for s in (1, 2, 3)] for f in FAMS}
        out.append(f"| {name} | {ms(v['lomaqt'], 3)} | {ms(v['ppot'], 3)} |")
        J['fair'][o] = v
    cross = {'lomaqt': [h2h_s(E, 'cross', f'lomaqt_s{s}', f'ppot_s{s}') for s in (1, 2, 3)],
             'ppot': [h2h_s(E, 'cross', f'ppot_s{s}', f'lomaqt_s{s}') for s in (1, 2, 3)]}
    out.append(f"| S vs the other family (red) | {ms(cross['lomaqt'], 3)} | {ms(cross['ppot'], 3)} |")
    # mean head-to-head S of one run: its 5 panel opponents + the other family, then mean ± std over runs
    mean = {}
    for f in FAMS:
        per_run = []
        for s in (1, 2, 3):
            v = [h2h_s(E, 'h2h', f'{f}_s{s}', o) for o, _ in opps] + [cross[f][s - 1]]
            per_run.append(float(np.mean(v)) if None not in v else None)
        mean[f] = per_run
    out.append(f"| Mean head-to-head S (5 opponents + other family) | {ms(mean['lomaqt'], 3)} | {ms(mean['ppot'], 3)} |")
    J['fair']['cross'], J['fair']['mean'] = cross, mean
    out += ['', 'Per-run mean head-to-head S (to pick the strongest run of each family): ' +
            ', '.join(f"{f}_s{s}: {'n/a' if mean[f][s-1] is None else f'{mean[f][s-1]:.3f}'}"
                      for f in FAMS for s in (1, 2, 3)), '']


def tab_abl(out, J):
    out += ['## tab:abl and tab:easy: ablations on the submitted notebooks, seed (321, 457)', '',
            '| Variant | Family | hard→hard win % | hard→hard S | easy→hard win % | easy→easy win % | hard steps |',
            '|---|---|---|---|---|---|---|']
    J['abl'] = {}
    for var, name in [('full', 'Submitted (full)'), ('no_online', 'No online labels'),
                      ('no_rl', 'No RL (BC + DAgger only)'), ('no_teacher', 'No teacher (pure RL)')]:
        for fam, label in FAMS.items():
            d = (os.path.join(RES, 'main', f'{fam}_e321_h457') if var == 'full'
                 else os.path.join(RES, 'ablation', f'{fam}_{var}'))
            r = load_run(d)
            f = lambda v, nd=1, sc=100: 'n/a' if v is None else f'{v * sc:.{nd}f}'  # noqa: E731
            vals = [metric(r, 'hard_to_hard', 'base_policy', 'win'), metric(r, 'hard_to_hard', 'base_policy', 'S'),
                    metric(r, 'easy_to_hard', 'base_policy', 'win'), metric(r, 'easy_to_easy', 'base_policy', 'win')]
            out.append(f'| {name} | {label} | {f(vals[0], 0)} | {f(vals[1], 2, 1)} | {f(vals[2], 0)} | '
                       f'{f(vals[3], 0)} | {steps(r, "hard") if r else "n/a"} |')
            J['abl'][f'{fam}/{var}'] = vals
    out += ['', 'PPO-T variants against the head-to-head panel (S, red, 50 games): base alone no longer separates them.',
            '', '| Variant | base | MAPPO-RL | LOMAQ-PFSP | LOMAQ-Bot | teacher | LOMAQ-T s1 | PPO-T s1 (full) | mean |',
            '|---|---|---|---|---|---|---|---|---|']
    E = eval_rows()
    for var, src in [('full', ('h2h', 'ppot_s1')), ('no_online', ('abl', 'ppot_abl_no_online')),
                     ('no_rl', ('abl', 'ppot_abl_no_rl')), ('no_teacher', ('abl', 'ppot_abl_no_teacher'))]:
        opps = ['base', 'mappo_rl', 'lomaq_pfsp', 'lomaq_bot', 'teacher', 'lomaqt_s1', 'ppot_s1']
        v = [None if (var == 'full' and o == 'ppot_s1') else
             (h2h_s(E, 'cross', 'ppot_s1', o) if (var == 'full' and o == 'lomaqt_s1') else h2h_s(E, src[0], src[1], o))
             for o in opps]
        got = [x for x in v if x is not None]
        out.append(f'| {var} | ' + ' | '.join('-' if x is None else f'{x:.3f}' for x in v) +
                   f" | {np.mean(got):.3f} |" if got else f'| {var} | ' + ' | '.join('n/a' for _ in opps) + ' | n/a |')
        J['abl_panel'][var] = v
    out += ['', 'tab:easy reads the easy→easy and easy→hard columns: the easy model of "No teacher" is the pure-RL '
            'easy model (13 min), the one of "Submitted" is the teacher easy model.', '']


def tab_temp(out, J, E):
    out += ['## tab:temp: execution temperature, seed-(321, 457) hard files, no retraining', '',
            'Mean S over base, MAPPO-RL, teacher bot and the other family (each 50 games, red).', '',
            '| Execution | LOMAQ-T | PPO-T |', '|---|---|---|']
    J['temp'] = {}
    for t in (0, 0.3, 0.5, 0.7, 1.0, 1.5):
        cell = {}
        for fam, other in (('lomaqt', 'ppot_s1'), ('ppot', 'lomaqt_s1')):
            v = [h2h_s(E, 'temp', f'{fam}_s1@{t}', o) for o in ('base', 'mappo_rl', 'teacher', other)]
            cell[fam] = None if None in v else float(np.mean(v))
        J['temp'][str(t)] = cell
        f = lambda v: 'n/a' if v is None else f'{v:.3f}'  # noqa: E731
        out.append(f"| {'greedy' if t == 0 else f'T = {t}'} | {f(cell['lomaqt'])} | {f(cell['ppot'])} |")
    out.append('')


def tab_p147(out, J, E):
    out += ['## F6 equal-step check: PPO-T checkpoint at 147,456 hard steps vs LOMAQ-T final (120-132k steps)', '',
            '| Opponent | PPO-T @147k (S, mean ± std) | PPO-T submitted | LOMAQ-T submitted |', '|---|---|---|---|']
    J['p147'] = {}
    for o in ['base', 'mappo_rl', 'lomaq_pfsp', 'lomaq_bot', 'teacher']:
        a = [h2h_s(E, 'p147', f'ppo147_s{s}', o) for s in (1, 2, 3)]
        b = [h2h_s(E, 'h2h', f'ppot_s{s}', o) for s in (1, 2, 3)]
        c = [h2h_s(E, 'h2h', f'lomaqt_s{s}', o) for s in (1, 2, 3)]
        out.append(f'| {o} | {ms(a, 3)} | {ms(b, 3)} | {ms(c, 3)} |')
        J['p147'][o] = a
    a = [h2h_s(E, 'p147', f'ppo147_s{s}', f'lomaqt_s{s}') for s in (1, 2, 3)]
    b = [h2h_s(E, 'p147', f'lomaqt_s{s}', f'ppo147_s{s}') for s in (1, 2, 3)]
    out += [f'| PPO-T @147k (red) vs LOMAQ-T | {ms(a, 3)} | | |', f'| LOMAQ-T (red) vs PPO-T @147k | | | {ms(b, 3)} |', '']
    J['p147']['cross'] = dict(ppo147_red=a, lomaqt_red=b)


def main():
    J = defaultdict(dict)
    J['abl_panel'] = {}
    E = eval_rows()
    out = ['# Report tables, rebuilt from results/ by scripts/make_tables.py', '',
           f'Head-to-head rows available: {len(E)} matches in results/eval/eval_rows.jsonl.', '']
    tab_subA(out, J)
    tab_fair(out, J, E)
    tab_abl(out, J)
    tab_temp(out, J, E)
    tab_p147(out, J, E)
    os.makedirs(os.path.join(ROOT, 'reports'), exist_ok=True)
    md = '\n'.join(out) + '\n'
    open(os.path.join(ROOT, 'reports', 'tables.md'), 'w', encoding='utf-8').write(md)
    json.dump(J, open(os.path.join(ROOT, 'reports', 'tables.json'), 'w', encoding='utf-8'), indent=1)
    print(md)


if __name__ == '__main__':
    main()
