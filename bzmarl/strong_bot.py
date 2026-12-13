"""Scripted opponent that reads the GLOBAL state (training/evaluation opponent only, never submitted).

Theory (Lanchester square law): in a melee of aimed fire, fighting strength ~ N^2, so (1) concentrate force and
(2) kill units fast (a dead enemy stops shooting; HP regenerates 0.1/step, so spread damage is wasted).
  attack : agents with adjacent enemies are assigned greedily so damage goes to the enemy closest to death,
           without overkill (an enemy already 'killed' by assigned hits is skipped);
  advance: unengaged agents walk towards the nearest enemy (global), but the army keeps a front line: an agent
           more than `lag` columns ahead of the army's median and without enemy within `contact` cells waits;
  heal   : a badly wounded agent (hp <= hp_low) with no enemy within `safe` cells walks to the nearest green cell;
  wide   : (spread > 1) an unengaged agent aims at the enemy nearest to its own line slot stretched `spread` times
           around the enemy centre (y), so the line is wider than the enemy's and wraps its flanks (envelopment);
  hold   : an unengaged agent never moves into a cell adjacent to an enemy (let the enemy walk in): the engine
           resolves attacks before moves, so the side that walks in first loses (bot vs bot 100/0). It still walks in
           when (rule 'lanchester') its own visible hp >= `ratio` x the visible enemy hp (square law: local
           superiority pays for the first volley), or (rule 'patience') after a random stand-off of `patience` steps;
  retreat: (retreat_hp > 0) an engaged agent at hp <= retreat_hp steps back (max distance to enemies, prefer
           green) when a free cell exists, so a unit about to die stops feeding kills and regenerates.
Usage: bot.attach(env, 'red'|'blue') once, then act(obs) as any Policy (obs only gives the slot count).
noise = probability that an agent plays a uniformly random action instead (difficulty knob for the curriculum)."""
import numpy as np

from battle_zones.env import ATTACK_OFFSETS, MOVE_OFFSETS

from .common import Policy

MOV = np.array(MOVE_OFFSETS)          # (dx, dy)
ATT = np.array(ATTACK_OFFSETS)
STAY = MOVE_OFFSETS.index((0, 0))
DMG = 0.2                              # 2 HP of 10, hp channel is normalised


class FocusFireBot(Policy):
    def __init__(self, lag=2.0, contact=3, hp_low=0.3, safe=4, heal=True, cohesion=True, spread=1.4, retreat_hp=0.0, hold=True,
                 patience=(8, 24), rule='flank', ratio=1.25, view=6,
                 max_expo=1, seek=True):
        self.spread, self.retreat_hp, self.hold, self.patience = spread, retreat_hp, hold, patience
        self.rule, self.ratio, self.view = rule, ratio, view
        self.max_expo, self.seek = max_expo, seek
        self._last_n, self._idle, self._wait = 0, 0, patience[1]
        self.noise, self.rng = 0.0, np.random.default_rng(0)
        self.lag, self.contact, self.hp_low, self.safe = lag, contact, hp_low, safe
        self.heal, self.cohesion = heal, cohesion
        self.env = None

    def attach(self, env, team, seed=0):
        self.env, self.team, self.rng = env, team, np.random.default_rng(seed)
        return self

    def _units(self, t):
        """slot index, x, y (in this bot's own left-to-right frame) of the living units of team t (0 red, 1 blue)."""
        e, W = self.env.env, self.env.map_size
        h = self.env.handles[t]
        if e.get_num(h) == 0:
            return np.zeros(0, int), np.zeros((0, 2), int)
        ids = np.asarray(e.get_agent_id(h))
        pos = np.asarray(e.get_pos(h))[:, :2].astype(int)
        slot = ids - (self.env.initial_team_sizes[0] if t == 1 else 0)
        if self.team == 'blue':
            pos = np.stack([W - 1 - pos[:, 0], pos[:, 1]], 1)
        return slot, pos

    def act(self, obs):
        a = self._act(obs)
        if self.noise > 0:
            r = self.rng.random(len(a)) < self.noise
            a[r] = self.rng.integers(0, len(MOV) + len(ATT), int(r.sum()))
        return a

    def _act(self, obs):
        n = len(obs)
        a = np.full(n, STAY, np.int64)
        me, op = (0, 1) if self.team == 'red' else (1, 0)
        s_slot, s_pos = self._units(me)
        e_slot, e_pos = self._units(op)
        if len(s_slot) == 0 or len(e_slot) == 0:
            return a
        n_all = len(s_slot) + len(e_slot)
        if n_all > self._last_n:                                              # new episode
            self._idle, self._wait = 0, int(self.rng.integers(self.patience[0], self.patience[1] + 1))
        self._last_n = n_all
        st = self.env.state(self.team)                    # own-frame (y, x, c): own hp ch 2, enemy hp ch 4
        e_hp = st[e_pos[:, 1], e_pos[:, 0], 4].copy()
        s_hp = st[s_pos[:, 1], s_pos[:, 0], 2]
        W = st.shape[0]
        grid = -np.ones((W, W), int)
        grid[e_pos[:, 1], e_pos[:, 0]] = np.arange(len(e_pos))
        blocked = (st[..., 0] > 0) | (st[..., 1] > 0) | (st[..., 3] > 0)

        # --- attack: agents with fewest options choose first, target = lowest remaining hp still alive
        opts = []
        for i, (x, y) in enumerate(s_pos):
            c = []
            for k, (dx, dy) in enumerate(ATT):
                xx, yy = x + dx, y + dy
                if 0 <= xx < W and 0 <= yy < W and grid[yy, xx] >= 0:
                    c.append((k, grid[yy, xx]))
            opts.append(c)
        engaged = np.array([len(c) > 0 for c in opts])
        retreated = np.zeros(len(s_pos), bool)
        if self.retreat_hp > 0:
            for i in np.flatnonzero(engaged & (s_hp <= self.retreat_hp)):
                x, y = s_pos[i]
                best, bs = None, None
                for k, (dx, dy) in enumerate(MOV):
                    xx, yy = x + dx, y + dy
                    if (dx, dy) == (0, 0) or not (0 <= xx < W and 0 <= yy < W) or blocked[yy, xx]:
                        continue
                    dm = np.abs(e_pos - [xx, yy]).max(1).min()
                    sc = dm + 0.5 * st[yy, xx, 6] - 0.5 * st[yy, xx, 5]
                    if dm >= 2 and (bs is None or sc > bs):
                        best, bs = k, sc
                if best is not None:
                    a[s_slot[i]] = best
                    engaged[i], retreated[i] = False, True
        # hold: nobody steps into contact first (the engine resolves attacks BEFORE moves, so the side that walks
        # in arrives piecemeal and is hit first; bot-vs-bot: the side that steps in loses 100%). Anti-stalemate:
        # after `_wait` steps of a stand-off (no contact, armies <= 3 apart) the bot walks in anyway.
        standoff = not engaged.any() and np.abs(s_pos[:, None, :] - e_pos[None, :, :]).max(-1).min() <= 3
        self._idle = self._idle + 1 if standoff else 0
        if self.rule == 'patience':
            hold = np.full(len(s_pos), self.hold and self._idle <= self._wait)
        elif self.rule == 'flank':
            # Flank/corner entry: a unit stepping into contact is hit first by EVERY enemy adjacent to its cell
            # (exposure) and hits back one. Entering only cells of exposure <= max_expo (corners, flanks) turns the
            # first exchange into k-vs-1 at that point (square law locally). Deterministic, needs no clock, and the
            # exposure of a neighbouring cell is visible in the local observation.
            hold = np.full(len(s_pos), self.hold)
        else:
            # Lanchester square law on what an agent SEES (its view disc, radius `view`): fighting strength ~ (sum of
            # hp)^2, so walking in costs one free volley but pays when the local strength ratio is >= `ratio`.
            # Depends on the local observation only (no clock), so a memoryless local student can learn it.
            r2 = self.view ** 2 + 1e-8
            ds = ((s_pos[:, None, :] - s_pos[None, :, :]) ** 2).sum(-1) <= r2
            de = ((s_pos[:, None, :] - e_pos[None, :, :]) ** 2).sum(-1) <= r2
            own, enm = ds @ s_hp, de @ e_hp
            hold = self.hold & (own < self.ratio * enm)
            if self.rule == 'hybrid' and self._idle > self._wait:
                hold[:] = False                                              # stand-off breaker (bot only)
        expo = np.zeros((W + 2, W + 2), int)                                 # enemies adjacent to each cell
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                np.add.at(expo, (e_pos[:, 1] + 1 + oy, e_pos[:, 0] + 1 + ox), 1)
        expo = expo[1:-1, 1:-1]
        sup = (np.abs(s_pos[:, None, :] - e_pos[None, :, :]).max(-1) <= 1).sum(0)   # own units on each enemy
        rem = e_hp.copy()
        for i in sorted(np.flatnonzero(engaged), key=lambda i: len(opts[i])):
            live = [(k, j) for k, j in opts[i] if rem[j] > 1e-6]
            k, j = min(live or opts[i], key=lambda kj: rem[kj[1]])
            rem[j] -= DMG
            a[s_slot[i]] = 13 + k

        # --- movement for the others
        d = np.abs(s_pos[:, None, :] - e_pos[None, :, :]).max(-1)          # Chebyshev distance to every enemy
        near = d.argmin(1)
        if self.spread > 1:
            cy_e, cy_m = e_pos[:, 1].mean(), s_pos[:, 1].mean()
            slot_y = cy_e + self.spread * (s_pos[:, 1] - cy_m)
            fx = e_pos[:, 0].min()                                            # enemy front column
            dd = np.abs(e_pos[None, :, 1] - slot_y[:, None]) + 0.5 * np.abs(e_pos[None, :, 0] - fx)
            near = np.where(d.min(1) <= self.contact, near, dd.argmin(1))
        dmin = d.min(1)
        front = np.median(s_pos[:, 0])
        green = np.argwhere(st[..., 6] > 0)                                   # (y, x)
        for i in np.flatnonzero(~engaged):
            if retreated[i]:
                continue
            x, y = s_pos[i]
            tx, ty = e_pos[near[i]]
            if self.heal and s_hp[i] <= self.hp_low and dmin[i] > self.safe and len(green):
                g = green[np.abs(green - [y, x]).sum(1).argmin()]
                tx, ty = g[1], g[0]
                if (tx, ty) == (x, y):
                    continue
            elif self.retreat_hp > 0 and s_hp[i] <= self.retreat_hp:
                tx, ty = x - 3, y                                            # stay out of the fight, regenerate
            elif self.cohesion and dmin[i] > self.contact and x > front + self.lag:
                continue                                                     # wait for the line
            best, bd = STAY, (tx - x) ** 2 + (ty - y) ** 2
            cands = []
            for k, (dx, dy) in enumerate(MOV):
                xx, yy = x + dx, y + dy
                if (dx, dy) == (0, 0) or not (0 <= xx < W and 0 <= yy < W) or blocked[yy, xx]:
                    continue
                if hold[i] and expo[yy, xx] > 0:
                    if self.rule != 'flank' or expo[yy, xx] > self.max_expo:
                        continue                                             # let the enemy step into contact
                    if self.seek:                                            # join the best-supported corner
                        js = [grid[yy + ay, xx + ax] for ax, ay in ATT
                              if 0 <= xx + ax < W and 0 <= yy + ay < W and grid[yy + ay, xx + ax] >= 0]
                        j = max(js, key=lambda j: sup[j])
                        cands.append((sup[j], -expo[yy, xx], k, j))
                dd = (tx - xx) ** 2 + (ty - yy) ** 2
                if dd < bd:
                    best, bd = k, dd
            if cands:
                _, _, best, j = max(cands)
                sup[j] += 1
            a[s_slot[i]] = best
        return a
