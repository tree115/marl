"""Scripted opponents (our own, local observation only) and a greedy wrapper for frozen Q-networks."""
import numpy as np
import torch

from battle_zones.env import ATTACK_OFFSETS, MOVE_OFFSETS

from .common import DEVICE, Policy

HEURISTIC_STYLES = ('aggressive', 'kite', 'healer', 'defensive')


class HeuristicPolicy(Policy):
    """aggressive: hit the weakest adjacent enemy, else step towards the nearest visible enemy, else advance;
    kite:       aggressive, but an agent below hp_low with an enemy within 3 cells steps away from it (hit and run);
    healer:     aggressive, but an agent below hp_low that sees a green square walks to it and stays (heals 2x);
    defensive:  hold the line: attack adjacent enemies, close in only on enemies within 4 cells, otherwise stay."""

    def __init__(self, style='aggressive', hp_low=0.5):
        assert style in HEURISTIC_STYLES, style
        self.style, self.hp_low = style, hp_low
        self.moves = np.array(MOVE_OFFSETS)
        self.dy, self.dx = np.mgrid[-6:7, -6:7]

    def _nearest(self, mask):
        n = len(mask)
        dist = np.where(mask, np.abs(self.dx) + np.abs(self.dy), 999).reshape(n, -1)
        idx = dist.argmin(1)
        return dist.min(1), idx // 13 - 6, idx % 13 - 6

    def _move(self, tx, ty, mode):
        d2 = (self.moves[None, :, 0] - tx[:, None]) ** 2 + (self.moves[None, :, 1] - ty[:, None]) ** 2
        if mode == 'adjacent':
            return np.where(d2 == 0, 10 ** 6, d2).argmin(1)
        return d2.argmin(1) if mode == 'onto' else d2.argmax(1)

    def act(self, obs):
        n = len(obs)
        a = np.full(n, 8, np.int64)                           # default: advance (+2, 0)
        if n == 0:
            return a
        enemy, ehp = obs[..., 3] > 0, obs[..., 4]
        best = np.full(n, np.inf)
        for k, (dx, dy) in enumerate(ATTACK_OFFSETS):
            hp = np.where(enemy[:, 6 + dy, 6 + dx], ehp[:, 6 + dy, 6 + dx], np.inf)
            better = hp < best
            a[better], best[better] = 13 + k, hp[better]
        attacking = np.isfinite(best)
        de, ty, tx = self._nearest(enemy)
        seen = de < 999
        chase = seen & ~attacking
        if self.style == 'defensive':
            a[~seen] = 6
            a[chase & (de > 4)] = 6
            chase = chase & (de <= 4)
        a[chase] = self._move(tx, ty, 'adjacent')[chase]
        low = obs[:, 6, 6, 2] < self.hp_low
        if self.style == 'kite':
            flee = low & seen & (de <= 3)
            a[flee] = self._move(tx, ty, 'away')[flee]
        elif self.style == 'healer':
            dg, gy, gx = self._nearest(obs[..., 6] > 0)
            go = low & (dg < 999)
            a[go & (dg > 0)] = self._move(gx, gy, 'onto')[go & (dg > 0)]
            a[go & (dg == 0) & ~attacking] = 6
        return a


class PhalanxPolicy(Policy):
    """Scripted 'push as one block' opponent, written to imitate what our behaviour analysis measured for a strong
    policy-based player (reports/opponent_v13_vs_*.md): dense formation, fights only with local superiority,
    always hits an adjacent enemy, never retreats. Local observation only; own army always starts on the left (+x =
    forward), as for every agent in Battle-Zones.

    Per agent, in priority order:
      1. an enemy on an attack cell      -> hit the weakest one;
      2. enemies visible                 -> if allies within `r` (self included) >= enemies within `r`: step next to
                                            the nearest enemy; otherwise hold (stay) and let the block arrive;
      3. no enemy visible                -> keep the line: wait if the visible team mates are on average more than
                                            `lag` cells behind, close a vertical gap to them, else advance +1."""

    def __init__(self, r=3, lag=1.0, gap=2.0, ratio=1.0, fwd=(1, 0)):
        self.r, self.lag, self.gap, self.ratio = r, lag, gap, ratio
        self.moves = np.array(MOVE_OFFSETS)
        self.dy, self.dx = np.mgrid[-6:7, -6:7]
        self.k_stay = MOVE_OFFSETS.index((0, 0))
        self.k_fwd = MOVE_OFFSETS.index(tuple(fwd))
        self.k_up, self.k_down = MOVE_OFFSETS.index((0, -1)), MOVE_OFFSETS.index((0, 1))

    def act(self, obs):
        n = len(obs)
        a = np.full(n, self.k_fwd, np.int64)
        if n == 0:
            return a
        enemy, ehp, ally = obs[..., 3] > 0, obs[..., 4], obs[..., 1] > 0
        cheb = np.maximum(np.abs(self.dx), np.abs(self.dy))
        # 3. no enemy visible: keep the line
        cnt = np.maximum(ally.sum((1, 2)), 1)
        mdx = (ally * self.dx).sum((1, 2)) / cnt       # self sits at (0, 0) and is counted, which pulls means to 0
        mdy = (ally * self.dy).sum((1, 2)) / cnt
        a[mdx < -self.lag] = self.k_stay
        a[(mdx >= -self.lag) & (mdy >= self.gap)] = self.k_down
        a[(mdx >= -self.lag) & (mdy <= -self.gap)] = self.k_up
        # 2. enemies visible: engage only with local superiority
        near = cheb <= self.r
        n_ally = (ally & near).sum((1, 2))
        n_enemy = (enemy & near).sum((1, 2))
        dist = np.where(enemy, np.abs(self.dx) + np.abs(self.dy), 999).reshape(n, -1)
        idx = dist.argmin(1)
        seen = dist.min(1) < 999
        ty, tx = idx // 13 - 6, idx % 13 - 6
        d2 = (self.moves[None, :, 0] - tx[:, None]) ** 2 + (self.moves[None, :, 1] - ty[:, None]) ** 2
        step_to = np.where(d2 == 0, 10 ** 6, d2).argmin(1)
        go = seen & (n_ally >= self.ratio * n_enemy)        # ratio 0 = always engage
        a[go] = step_to[go]
        a[seen & ~go] = self.k_stay
        # 1. adjacent enemy: hit the weakest
        best = np.full(n, np.inf)
        for k, (dx, dy) in enumerate(ATTACK_OFFSETS):
            hp = np.where(enemy[:, 6 + dy, 6 + dx], ehp[:, 6 + dy, 6 + dx], np.inf)
            better = hp < best
            a[better], best[better] = 13 + k, hp[better]
        return a


ACT_TAU = 0.0   # >0: play softmax(Q / ACT_TAU) instead of argmax Q (set by train_one_setting from cfg['act_tau'])


class GreedyQPolicy(Policy):
    """A frozen Q-network playing greedily, or Boltzmann if ACT_TAU > 0 (same actions as its exported file)."""

    def __init__(self, qnet, tau=None):
        self.q = qnet.eval(); self.tau = ACT_TAU if tau is None else tau

    @torch.no_grad()
    def act(self, obs):
        if len(obs) == 0:
            return np.zeros(0, np.int64)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=DEVICE.type == 'cuda'):
            q = self.q(torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)).float()
        if self.tau > 0:
            return torch.distributions.Categorical(logits=q / self.tau).sample().cpu().numpy()
        return q.argmax(-1).cpu().numpy()
