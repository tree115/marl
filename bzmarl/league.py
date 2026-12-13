"""Training opponents: random only (staff baseline) or a league with optional PFSP."""
import copy

import numpy as np

from .common import RandomPolicy
from .heuristics import GreedyQPolicy, HeuristicPolicy


class League:
    """Opponent sampler (no staff baseline is ever used). Warm-up: random/heuristics. Then the latest network
    (p_latest), random (p_random) and, for the rest, {our heuristics, past snapshots} drawn either uniformly
    (pfsp=False) or by prioritized fictitious self-play (pfsp=True; Vinyals et al., Nature 2019):
    opponent k has weight (1 - w_k)^2 + 0.05, w_k = running win rate of the learner against k.
    mode='random' reproduces the starter kit (train against random only)."""

    def __init__(self, cfg, seed):
        self.cfg, self.rng = cfg, np.random.default_rng(seed + 900)
        self.mode = cfg.get('opponents', 'league')
        self.random = RandomPolicy(seed=seed + 901)
        self.heur = {f'heur_{s}': HeuristicPolicy(s) for s in cfg.get('heuristic_styles', ('aggressive',))}
        self.pool, self.next_id, self.winrate = [], 0, {k: 0.5 for k in self.heur}
        # global-state FocusFireBot (runs inside the env worker, see train._env_worker). Its difficulty follows a
        # 1-up/1-down staircase on its noise: win -> less noise, loss -> more. Such a staircase converges to the
        # 50%-win point (Levitt 1971), where the outcome is most uncertain, i.e. the learning signal is largest
        # (same reason as AlphaStar's f_var = x(1-x) weighting).
        self.p_bot, self.bot_noise = cfg.get('p_bot', 0.0), cfg.get('bot_noise0', 0.8)
        self.bot = _BotMarker(self)

    def add_snapshot(self, qnet):
        """pool_mode='recent' (default): keep the last pool_size snapshots (a sliding window over recent play).
        pool_mode='reservoir': Algorithm R (Vitter 1985) - every snapshot taken so far stays in the pool with equal
        probability pool_size/n, so the pool is a uniform sample of the WHOLE history, as fictitious play requires
        (best response to the average of all past policies; AlphaStar keeps every past player)."""
        if self.mode == 'random':
            return
        key = f'snap{self.next_id}'; self.next_id += 1
        snap, cap = (key, copy.deepcopy(qnet).eval()), self.cfg['pool_size']
        if self.cfg.get('pool_mode', 'recent') == 'reservoir':
            if len(self.pool) < cap:
                self.pool = self.pool + [snap]
            else:
                j = int(self.rng.integers(self.next_id))      # next_id = number of snapshots seen so far
                if j >= cap:
                    return
                self.pool = self.pool[:j] + [snap] + self.pool[j + 1:]
        else:
            self.pool = (self.pool + [snap])[-cap:]
        self.winrate[key] = 0.5
        live = set(self.heur) | {k for k, _ in self.pool}
        self.winrate = {k: v for k, v in self.winrate.items() if k in live}

    def update(self, key, outcome):
        if key == 'bot' and outcome != 0.5:
            step = self.cfg.get('bot_step', 0.05)
            self.bot_noise = float(np.clip(self.bot_noise + (-step if outcome > 0.5 else step), 0.0, 1.0))
        if key in self.winrate:
            a = self.cfg['pfsp_ema']
            self.winrate[key] = (1 - a) * self.winrate[key] + a * outcome

    def sample(self, qnet, minutes):
        if self.mode == 'random':
            return 'random', self.random
        if minutes < self.cfg['league_warmup_min']:
            if self.rng.random() < 0.5 or not self.heur:
                return 'random', self.random
            k = list(self.heur)[self.rng.integers(len(self.heur))]
            return k, self.heur[k]
        if self.p_bot > 0 and self.rng.random() < self.p_bot:
            return 'bot', self.bot
        if self.cfg.get('pfsp', True):
            u = self.rng.random()
            if u < self.cfg['p_latest']:
                return 'latest', GreedyQPolicy(copy.deepcopy(qnet))
            if u < self.cfg['p_latest'] + self.cfg['p_random']:
                return 'random', self.random
        keys = list(self.heur) + [k for k, _ in self.pool]
        if not self.cfg.get('pfsp', True):
            # earlier fixed-probability league: (latest, uniform snapshot, heuristic, random) = league_probs
            p_latest, p_pool, p_heur, _ = self.cfg.get('league_probs', (0.4, 0.3, 0.2, 0.1))
            u = self.rng.random()
            if u < p_latest:
                return 'latest', GreedyQPolicy(copy.deepcopy(qnet))
            if u < p_latest + p_pool and self.pool:
                k, q = self.pool[self.rng.integers(len(self.pool))]
                return k, GreedyQPolicy(q)
            if u < p_latest + p_pool + p_heur:
                k = list(self.heur)[self.rng.integers(len(self.heur))]
                return k, self.heur[k]
            return 'random', self.random
        w = np.array([(1.0 - self.winrate[k]) ** 2 + 0.05 for k in keys])
        k = keys[self.rng.choice(len(keys), p=w / w.sum())]
        return (k, self.heur[k]) if k in self.heur else (k, GreedyQPolicy(dict(self.pool)[k]))


class _BotMarker:
    """Stand-in for the bot in the main process: act() returns a command, the env worker computes the actions."""

    def __init__(self, league):
        self.league = league

    def act(self, obs):
        return ('bot', self.league.bot_noise)
