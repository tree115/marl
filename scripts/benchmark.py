"""Benchmark any set of agents against each other with the OFFICIAL evaluate() and the Subtask-B score.

    # every agent vs every opponent, both colours (round robin), hard map, 50 games each:
    python scripts/benchmark.py --agents final=policies/final_hard.pt v13=policies/v13_hard.pt \
        --opponents random heuristic base=path/to/base_policy_hard.pt --setting hard --episodes 50

    # Subtask-B style: our nominated policy (red) vs a folder of baselines
    python scripts/benchmark.py --agents policies/final_hard.pt --opponents baselines/*.pt --red-only

An agent/opponent is 'name=path', a path (name = file stem), 'path@T' (temperature T, 0 = greedy), 'random',
'heuristic[_style]' or 'teacher' (privileged bot, attached to the env through evaluate_with_bots).
Output (--out, default reports/benchmark): benchmark.json (every match), benchmark.md (score matrix).
Score of a match = 0.8(W + 0.5D) + 0.2(kill% - death% + 100)/200, from the agent's side.
"""
import argparse
import glob
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from bzmarl.agent import load_agent, parse_named  # noqa: E402
from bzmarl.common import EVAL_SEED, evaluate_with_bots as evaluate, fmt, save_json, sb_score  # noqa: E402


def play(job):
    red, red_spec, blue, blue_spec, setting, n, seed = job
    t = time.monotonic()
    r = evaluate(load_agent(red_spec, seed=1), load_agent(blue_spec, seed=2), setting, n_episodes=n, seed=seed)
    r = {k: (v.item() if hasattr(v, 'item') else v) for k, v in r.items()}
    print(f'{red:>18s} (red) vs {blue:<18s} {fmt(r)} | score {sb_score(r):.3f} | {time.monotonic() - t:.0f}s',
          flush=True)
    return dict(red=red, blue=blue, score=sb_score(r), **r)


def expand(items):
    out = []
    for it in items:
        spec = it.split('=', 1)[-1]
        out += sorted(glob.glob(it)) if any(c in spec for c in '*?') else [it]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--agents', nargs='+', required=True)
    ap.add_argument('--opponents', nargs='*', default=None, help='default: the agents themselves (round robin)')
    ap.add_argument('--setting', default='hard', choices=['easy', 'hard'])
    ap.add_argument('--episodes', type=int, default=50)
    ap.add_argument('--seed', type=int, default=EVAL_SEED, help='default: official EVAL_SEED')
    ap.add_argument('--red-only', action='store_true', help='agents only play red (Subtask B format)')
    ap.add_argument('--jobs', type=int, default=1, help='parallel processes (CPU)')
    ap.add_argument('--out', default=os.path.join('reports', 'benchmark'))
    a = ap.parse_args()

    agents = parse_named(expand(a.agents))
    opps = parse_named(expand(a.opponents)) if a.opponents else dict(agents)
    allp = {**opps, **agents}
    pairs = []
    for x, y in itertools.product(agents, opps):
        if x == y:
            continue
        if (x, y) not in pairs:
            pairs.append((x, y))
        if not a.red_only and (y, x) not in pairs:
            pairs.append((y, x))
    jobs = [(r, allp[r], b, allp[b], a.setting, a.episodes, a.seed) for r, b in pairs]
    # resumable: every finished match is appended to partial.jsonl; a rerun skips matches already there
    os.makedirs(a.out, exist_ok=True)
    part = os.path.join(a.out, 'partial.jsonl')
    res = []
    if os.path.isfile(part):
        with open(part, encoding='utf-8') as f:
            res = [json.loads(l) for l in f if l.strip()]
        res = [m for m in res if (m['red'], m['blue']) in pairs and m.get('episodes') == a.episodes]
    done = {(m['red'], m['blue']) for m in res}
    jobs = [j for j in jobs if (j[0], j[2]) not in done]
    print(f'{len(jobs)} matches to play ({len(done)} already done) x {a.episodes} games, {a.setting}, seed {a.seed}')

    def keep(m):
        res.append(m)
        with open(part, 'a', encoding='utf-8') as f:
            f.write(json.dumps(m) + '\n')

    if a.jobs > 1:
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'   # workers run on CPU: many processes cannot share one GPU
        with ProcessPoolExecutor(a.jobs) as ex:
            for fut in as_completed([ex.submit(play, j) for j in jobs]):
                keep(fut.result())
    else:
        for j in jobs:
            keep(play(j))

    # agent score vs each opponent = mean over the colours it played
    def side_score(x, y):
        s = [m['score'] for m in res if m['red'] == x and m['blue'] == y]
        s += [1.0 - m['score'] for m in res if m['red'] == y and m['blue'] == x]   # exact: the score is zero-sum (81 v 81)
        return float(np.mean(s)) if s else float('nan')

    names_o = list(opps)
    lines = [f'# Benchmark ({a.setting}, {a.episodes} games per match, seed {a.seed})', '',
             'Score of the ROW agent (0.8(W+0.5D)+0.2(kill-death+100)/200; red side measured, blue side = 1 - score).',
             '', '| agent | ' + ' | '.join(names_o) + ' | mean |', '|---' * (len(names_o) + 2) + '|']
    summary = {}
    for x in agents:
        row = [side_score(x, y) if x != y else float('nan') for y in names_o]
        summary[x] = float(np.nanmean(row))
        lines.append(f'| {x} | ' + ' | '.join('-' if np.isnan(v) else f'{v:.3f}' for v in row) +
                     f' | **{summary[x]:.3f}** |')
    lines += ['', 'Ranking: ' + ' > '.join(f'{k} ({v:.3f})' for k, v in sorted(summary.items(), key=lambda t: -t[1]))]
    os.makedirs(a.out, exist_ok=True)
    save_json(dict(setting=a.setting, episodes=a.episodes, seed=a.seed, specs=allp, matches=res, summary=summary),
              os.path.join(a.out, 'benchmark.json'))
    with open(os.path.join(a.out, 'benchmark.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
