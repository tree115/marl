"""Imitation of the global-state FocusFireBot by the LOCAL Q-network, before and during Q-learning.

Teacher-student with a privileged teacher (Chen et al., 'Learning by Cheating', CoRL 2019): the bot reads the global
state (training time only, CTDE), the student only the official (13,13,7) observation, so the exported policy is
still decentralised. Three pieces, all generated inside the run (no staff baseline, no file from outside):
  1. demonstrations: bot vs {bot, noisy bot, heuristic, random} games, (local obs, bot action) pairs;
  2. DAgger (Ross, Gordon & Bagnell, AISTATS 2011): the student plays (vs itself / bot / heuristic) and the bot,
     attached to the student's side, labels the states the STUDENT visits; fixes the distribution shift of plain
     behaviour cloning (errors compound in states the teacher never visits);
  3. DQfD large-margin loss (Hester et al., AAAI 2018), J_E = max_a[Q(s,a) + l(a_E,a)] - Q(s,a_E), l = 0.8 for
     a != a_E: the student stays a Q-network (value-based); during RL the same term is added with weight lambda.
A local cheap check (scripts/bc_check.py): plain cloning reached 87% action agreement in < 1 min and beat base,
heuristic and phalanx 100%, the bot 14% (every RL model: 1-2%)."""
import time

import numpy as np
import torch

from .common import DEVICE, RandomPolicy, bz, stack_obs, team_names
from .heuristics import GreedyQPolicy, HeuristicPolicy
from .strong_bot import FocusFireBot


def margin_loss(q, a, margin=0.8):
    l = torch.full_like(q, margin).scatter_(1, a[:, None], 0.0)
    return ((q + l).max(1).values - q.gather(1, a[:, None]).squeeze(1)).mean()


def _play(env, red, blue, seed, teachers, rng, keep, deadline, X, A):
    """One episode; for each side with a teacher, record (obs, teacher action) of a random `keep` share of agents."""
    R, B = team_names(env, 'red'), team_names(env, 'blue')
    obs, _ = env.reset(seed=seed)
    while env.agents and time.monotonic() < deadline:
        live = set(env.agents)
        xr, mr = stack_obs(obs, R, live); xb, mb = stack_obs(obs, B, live)
        ar, ab = red.act(xr), blue.act(xb)
        for x, m, a, t in ((xr, mr, ar, teachers[0]), (xb, mb, ab, teachers[1])):
            if t is not None:
                lab = a if t is True else t.act(x)            # True: the side IS the teacher
                i = np.flatnonzero((m > 0) & (rng.random(len(m)) < keep))
                X.append(np.rint(x[i] * 100).astype(np.uint8)); A.append(np.asarray(lab)[i].astype(np.int64))
        act = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
        act.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})
        obs, *_ = env.step(act)


def collect_demos(setting, seed, n_episodes, deadline, keep=0.5):
    env = bz.parallel_env(setting, max_cycles=500)
    rng = np.random.default_rng(seed)
    red = FocusFireBot().attach(env, 'red', seed)
    blues = [FocusFireBot().attach(env, 'blue', seed + 1), FocusFireBot().attach(env, 'blue', seed + 2),
             HeuristicPolicy('aggressive'), RandomPolicy(seed=seed)]
    blues[1].noise = 0.3
    X, A = [], []
    for ep in range(n_episodes):
        if time.monotonic() >= deadline:
            break
        k = ep % len(blues)
        _play(env, red, blues[k], seed + ep, (True, True if k == 0 else None), rng, keep, deadline, X, A)
    return X, A


def collect_dagger(net, setting, seed, n_episodes, deadline, keep=0.5, max_cycles=200):
    """Student (greedy) plays red vs {student, bot, heuristic}; teachers attached to the student sides label."""
    env = bz.parallel_env(setting, max_cycles=max_cycles)
    rng = np.random.default_rng(seed)
    stu = GreedyQPolicy(net)
    t_red, t_blue = FocusFireBot().attach(env, 'red', seed), FocusFireBot().attach(env, 'blue', seed + 1)
    opps = [('self', stu, t_blue), ('bot', FocusFireBot().attach(env, 'blue', seed + 2), None),
            ('heur', HeuristicPolicy('aggressive'), None)]
    X, A = [], []
    for ep in range(n_episodes):
        if time.monotonic() >= deadline:
            break
        _, blue, tb = opps[ep % len(opps)]
        _play(env, stu, blue, seed + 10_000 + ep, (t_red, tb), rng, keep, deadline, X, A)
    return X, A


def fit(net, X, A, epochs, deadline, batch=1024, lr=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    for _ in range(epochs):
        for b in np.array_split(rng.permutation(len(X)), max(1, len(X) // batch)):
            if time.monotonic() >= deadline:
                net.eval(); return
            bi = torch.as_tensor(b, device=DEVICE)
            loss = margin_loss(net(X[bi].float().div_(100.0)), A[bi])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()


@torch.no_grad()
def agreement(net, X, A, n=20_000):
    i = torch.randint(len(X), (min(n, len(X)),), device=DEVICE)
    return float((net(X[i].float().div_(100.0)).argmax(1) == A[i]).float().mean())


def pretrain(net, setting, seed, cfg, deadline, verbose=True):
    """Demonstrations + `dagger_rounds` DAgger rounds, all before `deadline`. Returns the aggregated dataset on the
    device (uint8 obs*100, actions) for the DQfD term during Q-learning."""
    t0 = time.monotonic()
    X, A = collect_demos(setting, seed, cfg['bc_episodes'], deadline)
    cat = lambda: (torch.as_tensor(np.concatenate(X), device=DEVICE), torch.as_tensor(np.concatenate(A), device=DEVICE))
    Xg, Ag = cat()
    fit(net, Xg, Ag, cfg['bc_epochs'], deadline, seed=seed)
    if verbose:
        print(f'[imitation {setting}] demos {len(Xg)} pairs, agreement {agreement(net, Xg, Ag):.3f} '
              f'({time.monotonic() - t0:.0f}s)', flush=True)
    for r in range(cfg['dagger_rounds']):
        if time.monotonic() >= deadline:
            break
        x2, a2 = collect_dagger(net, setting, seed + 100 * (r + 1), cfg['dagger_episodes'], deadline)
        X += x2; A += a2
        Xg, Ag = cat()
        fit(net, Xg, Ag, cfg['dagger_epochs'], deadline, seed=seed + r + 1)
        if verbose:
            print(f'[imitation {setting}] DAgger round {r + 1}: {len(Xg)} pairs, agreement '
                  f'{agreement(net, Xg, Ag):.3f} ({time.monotonic() - t0:.0f}s)', flush=True)
    return Xg, Ag


class DemoBuffer:
    """(obs*100 uint8, teacher action) on the device: the imitation data, then a FIFO ring once `cap` is reached
    (online DAgger appends the learner's labelled states, the oldest leave first)."""

    def __init__(self, X, A, cap):
        n = min(len(X), cap)
        self.X = torch.zeros((cap,) + tuple(X.shape[1:]), dtype=torch.uint8, device=DEVICE)
        self.A = torch.zeros(cap, dtype=torch.int64, device=DEVICE)
        self.X[:n], self.A[:n] = X[-n:], A[-n:]
        self.cap, self.size, self.ptr = cap, n, n % cap

    def add(self, x, a):
        x = torch.as_tensor(x, device=DEVICE); a = torch.as_tensor(a, device=DEVICE).long()
        idx = (self.ptr + torch.arange(len(x), device=DEVICE)) % self.cap
        self.X[idx], self.A[idx] = x, a
        self.ptr = (self.ptr + len(x)) % self.cap
        self.size = min(self.cap, self.size + len(x))

    def sample(self, n):
        j = torch.randint(self.size, (n,), device=DEVICE)
        return self.X[j].float().div_(100.0), self.A[j]

    def __len__(self):
        return self.size
