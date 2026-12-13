"""The evaluation plans behind the report's head-to-head, temperature and equal-step tables.

    python scripts/panel_eval.py --plan h2h   --base path/to/base_policy_hard.pt     # tab:fair (head-to-head rows)
    python scripts/panel_eval.py --plan temp  --base path/to/base_policy_hard.pt     # tab:temp
    python scripts/panel_eval.py --plan p147  --base path/to/base_policy_hard.pt     # equal-step check (Section F6)
    python scripts/panel_eval.py --plan abl   --base path/to/base_policy_hard.pt     # tab:abl panel columns
    python scripts/panel_eval.py --plan all   --base ... --jobs 4 --episodes 50

Every match: hard map, the listed model plays red, official evaluate() and EVAL_SEED (evaluate_with_bots only adds
the attach() hook the teacher bot needs). Rows are appended to results/eval/eval_rows.jsonl (resumable), the file
scripts/make_tables.py reads. The Kaggle run of this exact plan wrote the same file.

Names used in the plans (all files under policies/):
  lomaqt_s{1,2,3} / ppot_s{1,2,3}   submitted hard files of the 3 runs, seed pairs (321,457) (322,458) (323,459)
  <file>@T                          the same file re-sampled at execution temperature T (0 = greedy)
  ppot_abl_{no_online,no_teacher,no_rl}  PPO-T ablation hard files (seed 321, 457)
  ppo147_s{1,2,3}                   PPO-T checkpoint at 147,456 hard steps, sampled at T = 0.7 like the export
  mappo_rl, lomaq_pfsp, lomaq_bot   fixed development models (pure RL / RL league / earlier bot student)
  teacher                           the privileged flank bot (reads the global state)
  base                              course base policy (evaluation only)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bzmarl.agent import load_agent  # noqa: E402
from bzmarl.common import EVAL_SEED, evaluate_with_bots, sb_score  # noqa: E402

POL = os.path.join(ROOT, 'policies')
OPPONENTS = ['base', 'mappo_rl', 'lomaq_pfsp', 'lomaq_bot', 'teacher']
TEMPS = [0, 0.3, 0.5, 0.7, 1.0, 1.5]


def spec_of(name, base):
    stem, at, t = name.partition('@')
    if stem == 'base':
        return base
    if stem == 'teacher':
        return 'teacher'
    if stem in ('mappo_rl', 'lomaq_pfsp', 'lomaq_bot'):
        return os.path.join(POL, 'opponents', stem + '.pt')
    if stem.startswith('ppot_abl_'):
        return os.path.join(POL, 'ablation', stem + '.pt')
    if stem.startswith('ppo147_s'):
        return os.path.join(POL, 'checkpoints_147k', f'ppot_s{stem[-1]}_step147456.pt') + '@0.7'
    path = os.path.join(POL, stem + '_hard.pt')
    return path + (at + t if at else '')


def plan(name):
    J = []
    if name in ('h2h', 'all'):
        for s in (1, 2, 3):
            for fam in ('lomaqt', 'ppot'):
                J += [('h2h', f'{fam}_s{s}', o) for o in OPPONENTS]
            J += [('cross', f'lomaqt_s{s}', f'ppot_s{s}'), ('cross', f'ppot_s{s}', f'lomaqt_s{s}')]
    if name in ('temp', 'all'):
        for fam, other in (('ppot', 'lomaqt_s1'), ('lomaqt', 'ppot_s1')):
            J += [('temp', f'{fam}_s1@{t}', o) for t in TEMPS for o in ('base', 'mappo_rl', 'teacher', other)]
    if name in ('p147', 'all'):
        for s in (1, 2, 3):
            J += [('p147', f'ppo147_s{s}', o) for o in OPPONENTS + [f'lomaqt_s{s}']]
            J.append(('p147', f'lomaqt_s{s}', f'ppo147_s{s}'))
    if name in ('abl', 'all'):
        for m in ('ppot_abl_no_online', 'ppot_abl_no_teacher', 'ppot_abl_no_rl'):
            J += [('abl', m, o) for o in OPPONENTS + ['lomaqt_s1', 'ppot_s1']]
    return J


def play(job):
    group, red, blue, base, n = job
    t0 = time.time()
    r = evaluate_with_bots(load_agent(spec_of(red, base), seed=1), load_agent(spec_of(blue, base), seed=2),
                           'hard', n_episodes=n, seed=EVAL_SEED)
    r = {k: (v.item() if hasattr(v, 'item') else v) for k, v in r.items()}
    return dict(group=group, red=red, blue=blue, score=sb_score(r), sec=time.time() - t0, **r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan', default='all', choices=['h2h', 'temp', 'p147', 'abl', 'all'])
    ap.add_argument('--base', required=True, help='base_policy_hard.pt (course model, evaluation only)')
    ap.add_argument('--episodes', type=int, default=50)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'eval', 'eval_rows.jsonl'))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {(d['group'], d['red'], d['blue']) for d in map(json.loads, open(a.out, encoding='utf-8'))}
    jobs = [(g, r, b, a.base, a.episodes) for g, r, b in plan(a.plan) if (g, r, b) not in done]
    print(f'{len(jobs)} matches to play ({len(done)} already in {a.out}), {a.episodes} games each', flush=True)

    def keep(d):
        with open(a.out, 'a', encoding='utf-8') as f:
            f.write(json.dumps(d) + '\n')
        print(f"{d['group']:5s} {d['red']:16s} vs {d['blue']:12s} win {100*d['win']:5.1f} kill {d['kill_pct']:5.1f} "
              f"death {d['death_pct']:5.1f} | S {d['score']:.3f} | {d['sec']:.0f}s", flush=True)

    if a.jobs > 1:
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        with ProcessPoolExecutor(a.jobs) as ex:
            for f in as_completed([ex.submit(play, j) for j in jobs]):
                keep(f.result())
    else:
        for j in jobs:
            keep(play(j))


if __name__ == '__main__':
    main()
