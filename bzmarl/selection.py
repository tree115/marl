"""Checkpoint selection on VALIDATION seeds (never EVAL_SEED, never a staff baseline) and checkpoint ensembling."""
import time

import numpy as np

from .common import bz, evaluate, run_episode, sb_score
from .heuristics import GreedyQPolicy, HeuristicPolicy
from .nets import EnsembleQ


def evaluate_vs_bot(policy, setting, n_episodes, seed, max_cycles=500):
    """Same loop and metrics as the official evaluate(); blue = full-strength global-state FocusFireBot."""
    from .strong_bot import FocusFireBot
    env = bz.parallel_env(setting, max_cycles=max_cycles)
    bot = FocusFireBot().attach(env, 'blue')
    eps = [run_episode(env, policy, bot, seed + k)[0] for k in range(n_episodes)]
    n_red, n_blue = eps[0]['n_red'], eps[0]['n_blue']
    kills = sum(e['red_kills'] for e in eps); deaths = sum(e['red_deaths'] for e in eps)
    return dict(setting=setting, episodes=n_episodes,
                win=np.mean([e['winner'] == 'red' for e in eps]), draw=np.mean([e['winner'] == 'draw' for e in eps]),
                loss=np.mean([e['winner'] == 'blue' for e in eps]),
                kill_pct=100 * kills / (n_blue * n_episodes), death_pct=100 * deaths / (n_red * n_episodes),
                kd_ratio=kills / max(1, deaths), mean_len=np.mean([e['frames'] for e in eps]))


class _BotJudge:
    pass


def select_checkpoint(ckpts, setting, deadline, cfg):
    """Score = fixed_weight * S(vs our heuristics) + (1 - fixed_weight) * S(vs the other checkpoints)."""
    pols = {k: GreedyQPolicy(q) for k, q in ckpts.items()}
    fixed = [(f'heur_{s}', HeuristicPolicy(s)) for s in cfg.get('select_styles', ('aggressive',))]
    if cfg.get('select_bot'):
        fixed.append(('bot', _BotJudge()))
    table, n_ep = {}, cfg['val_episodes']
    games = [(o, opp, max(1, n_ep // len(fixed))) for o, opp in fixed]
    for name, pol in pols.items():
        rs = {}
        for o, opp, n in games + [(o, pols[o], max(1, n_ep // 2)) for o in pols if o != name]:
            if time.monotonic() >= deadline:
                break
            rs[o] = (evaluate_vs_bot(pol, setting, n, cfg['val_seed']) if isinstance(opp, _BotJudge)
                     else evaluate(pol, opp, setting, n_episodes=n, seed=cfg['val_seed']))
        if len(rs) < len(fixed) + len(pols) - 1:
            print(f'  {name}: selection stopped at the budget deadline'); break
        s_fixed = sb_score([rs[o] for o, _ in fixed])
        s_peer = sb_score([rs[o] for o in rs if o not in dict(fixed)]) if len(pols) > 1 else s_fixed
        w = cfg['fixed_weight']
        table[name] = dict(score=w * s_fixed + (1 - w) * s_peer, fixed=s_fixed, peer=s_peer,
                           wins={o: float(r['win']) for o, r in rs.items()})
        print(f"  {name:12s} validation score {table[name]['score']:.3f} (fixed {s_fixed:.3f}, peer {s_peer:.3f})",
              flush=True)
    best = max(table, key=lambda k: table[k]['score']) if table else list(ckpts)[-1]
    return best, table


def make_ensemble(ckpts, table, k):
    """Average of the top-k validated checkpoints (Averaged-DQN). Returns (module, member names) or (None, None)."""
    ranked = sorted(table, key=lambda n: -table[n]['score'])[:k]
    if len(ranked) < 2:
        return None, None
    return EnsembleQ([ckpts[n] for n in ranked]).eval(), ranked
