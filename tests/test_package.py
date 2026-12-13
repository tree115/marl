"""Checks that need no GPU and no battle_zones engine (runs on any machine in a few seconds):

    python tests/test_package.py

1. The two submitted notebooks differ only in the algorithm cells (title, network, update rule, the two training
   loops, the Subtask-B note); every other cell (protocol, reward, teacher, opponents, selection, export,
   official evaluation) is identical character for character.
2. Both notebooks default to the submitted run: ABLATION = "none", RUN_SEED_INDEX = 0, and accept the same switches.
3. Every code cell compiles and the concatenated code has no undefined name (pyflakes, if installed).
4. scripts/make_tables.py rebuilds the report's Subtask-A / step / ablation numbers from results/.
5. If battle_zones is importable: every policy file loads and returns 21 logits per agent.
"""
import ast
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = {f: os.path.join(ROOT, 'notebooks', f) for f in ('A_value_based_LOMAQ-T.ipynb', 'B_policy_based_PPO-T.ipynb')}
ALGORITHM_CELLS = {0, 10, 11, 12, 13, 25}


def cells(path):
    return [''.join(c['source']) for c in json.load(open(path, encoding='utf-8'))['cells']]


def test_notebooks_differ_only_in_algorithm_cells():
    a, b = (cells(p) for p in NB.values())
    assert len(a) == len(b), (len(a), len(b))
    diff = {i for i, (x, y) in enumerate(zip(a, b)) if x != y}
    assert diff <= ALGORITHM_CELLS, f'protocol cells differ: {sorted(diff - ALGORITHM_CELLS)}'


def test_switches_and_defaults():
    for name, path in NB.items():
        src = '\n'.join(cells(path))
        assert re.search(r'^ABLATION = "none"', src, re.M), name
        assert re.search(r'^RUN_SEED_INDEX = 0\b', src, re.M), name
        assert 'SEED_PAIRS = [(321, 457), (322, 458), (323, 459)]' in src, name
        for v in ('no_online', 'no_rl', 'no_teacher', 'easy_no_teacher'):
            assert f'"{v}"' in src, (name, v)


def test_code_compiles():
    for name, path in NB.items():
        code = [c for c in json.load(open(path, encoding='utf-8'))['cells'] if c['cell_type'] == 'code']
        src = '\n'.join(''.join(c['source']) for c in code)
        src = '\n'.join(l for l in src.splitlines() if not l.lstrip().startswith(('!', '%')))
        ast.parse(src)
        try:
            from pyflakes.api import check
            from pyflakes.reporter import Reporter
        except ImportError:
            continue

        class R(Reporter):
            def __init__(self):
                self.msgs = []

            def flake(self, m):
                if 'undefined name' in str(m):
                    self.msgs.append(str(m))

            def unexpectedError(self, *a):
                self.msgs.append(str(a))

            def syntaxError(self, *a):
                self.msgs.append(str(a))
        r = R()
        check(src, name, r)
        assert not r.msgs, r.msgs[:5]


def test_tables_match_report():
    out = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'make_tables.py')], capture_output=True,
                         text=True, encoding='utf-8', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    assert out.returncode == 0, out.stderr
    md = out.stdout
    for expected in ['| PPO-T | hard→hard | base | 100.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 47.6 ± 6.3 | 2.12 ± 0.28 |',
                     '| LOMAQ-T | easy→hard | base | 78.7 ± 16.7 |',
                     '| Hard env steps in 42 min (k) | 126.8 ± 5.8 | 212.5 ± 0.9 |',
                     '| S vs base hard→hard | 0.926 ± 0.010 | 0.952 ± 0.006 |',
                     '| No RL (BC + DAgger only) | PPO-T | 88 | 0.83 | 88 |']:
        assert expected in md, expected


def test_policies_load():
    try:
        sys.path.insert(0, ROOT)
        import torch
        import battle_zones  # noqa: F401
        from bzmarl.agent import load_agent
    except Exception as e:  # engine not built on this machine
        print('  skipped (battle_zones not importable:', type(e).__name__, ')')
        return
    import numpy as np
    pol = os.path.join(ROOT, 'policies')
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(pol) for f in fs if f.endswith('.pt')]
    obs = np.zeros((5, 13, 13, 7), np.float32)
    for f in files:
        m = torch.jit.load(f, map_location='cpu')
        assert tuple(m(torch.zeros(5, 13, 13, 7)).shape) == (5, 21), f
        assert load_agent(f).act(obs).shape == (5,), f
    assert load_agent(os.path.join(pol, 'ppot_s1_hard.pt') + '@0').act(obs).shape == (5,)


if __name__ == '__main__':
    fails = 0
    for k, fn in list(globals().items()):
        if k.startswith('test_'):
            try:
                fn(); print('PASS', k)
            except AssertionError as e:
                fails += 1; print('FAIL', k, e)
    sys.exit(1 if fails else 0)
