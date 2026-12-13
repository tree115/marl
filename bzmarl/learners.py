"""Value-based learners compared in the report, behind one interface.

    learner = make_learner('lomaq' | 'iql' | 'vdn' | 'qmix' | 'qtran' | 'qplex', cfg)
    learner.online            # shared AgentQ used to act (decentralised execution)
    learner.update(batch)     # one gradient step, returns the loss
    learner.sync_target()     # copy online -> target networks

All three share: parameter sharing over the 81 agents, Double-DQN targets, Huber loss, gradient clipping, AMP.
They differ only in how the per-agent utilities are turned into a TD target:
  iql   : y_i = r_i + g * Q^-(o'_i, a'*)                                 (independent, per agent)
  vdn   : y   = sum_i r_i + g * sum_i Q^-(o'_i, a'*)  (alive-masked mean) (one team target, Sunehag et al. 2018)
  lomaq : y_i = r_i + g * F_i^-(U_i, U_N(i))           (local monotonic mixer over neighbours, Zohar et al. 2022)
  qmix  : y   = r + g * f^-_s(Q_1..Q_N), f monotonic, weights from hypernetworks on the global state (Rashid 2018)
  qtran : Q_jt(s,u) learned by TD; Q_i fitted so that sum_i Q_i - Q_jt + V(s) = 0 at the greedy u, >= 0 elsewhere
          (QTRAN-base, Son et al. 2019)
  qplex : Q_tot = sum_i V_i(s) + sum_i lambda_i(s,u) A_i, lambda_i > 0 (duplex dueling, Wang et al. 2021)
Team quantities use the same normalisation as VDN: sums over the alive agents divided by N=81 (mean reward).
Option cfg['ind_coef'] > 0 adds the per-agent IQL TD loss to any global mixer (see MIXER_NOTES in the report).
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import DEVICE
from .nets import AgentQ

USE_AMP = DEVICE.type == 'cuda'


def autocast():
    return torch.autocast(device_type='cuda', dtype=torch.float16, enabled=USE_AMP)


def to_u8(x):   # exact: every observation value is a multiple of 0.01 in [0, 1]
    if isinstance(x, np.ndarray) and x.dtype == np.uint8:
        return torch.as_tensor(x, device=DEVICE)
    return torch.as_tensor(np.rint(np.asarray(x) * 100.0), dtype=torch.uint8, device=DEVICE)


class ReplayBuffer:
    """Ring buffer on the training device; one entry = one environment step of the whole red team
    (81 slots + alive masks), observations stored as exact uint8. Optional neighbour indices for LOMAQ."""

    def __init__(self, capacity, n_agents=81, K=0, state_shape=None):
        self.cap, self.ptr, self.size, self.K, self.S = capacity, 0, 0, K, state_shape is not None
        z = lambda shape, dt: torch.zeros((capacity,) + shape, dtype=dt, device=DEVICE)
        self.obs, self.next_obs = z((n_agents, 13, 13, 7), torch.uint8), z((n_agents, 13, 13, 7), torch.uint8)
        self.act = z((n_agents,), torch.int64)
        self.rew, self.alive, self.next_alive = (z((n_agents,), torch.float32) for _ in range(3))
        self.done = z((), torch.float32)
        if K:
            self.nb = torch.full((capacity, n_agents, K), -1, dtype=torch.int16, device=DEVICE)
            self.nb2 = torch.full((capacity, n_agents, K), -1, dtype=torch.int16, device=DEVICE)
        if self.S:   # global map (45,45,7), binary -> uint8; TRAINING-time information only (CTDE)
            self.state, self.next_state = z(tuple(state_shape), torch.uint8), z(tuple(state_shape), torch.uint8)

    def add(self, obs, act, rew, alive, next_obs, next_alive, done, nb=None, nb2=None, s=None, s2=None):
        i = self.ptr
        self.obs[i], self.next_obs[i] = to_u8(obs), to_u8(next_obs)
        self.act[i] = torch.as_tensor(act, device=DEVICE)
        self.rew[i] = torch.as_tensor(rew, device=DEVICE)
        self.alive[i] = torch.as_tensor(alive, device=DEVICE)
        self.next_alive[i] = torch.as_tensor(next_alive, device=DEVICE)
        self.done[i] = float(done)
        if self.K:
            self.nb[i] = torch.as_tensor(nb, device=DEVICE)
            self.nb2[i] = torch.as_tensor(nb2, device=DEVICE)
        if self.S:
            self.state[i] = torch.as_tensor(np.asarray(s), dtype=torch.uint8, device=DEVICE)
            self.next_state[i] = torch.as_tensor(np.asarray(s2), dtype=torch.uint8, device=DEVICE)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch):
        idx = torch.randint(0, self.size, (batch,), device=DEVICE)
        f = lambda t: t[idx].float() / 100.0
        out = dict(obs=f(self.obs), next_obs=f(self.next_obs), act=self.act[idx], rew=self.rew[idx],
                   alive=self.alive[idx], next_alive=self.next_alive[idx], done=self.done[idx])
        if self.K:
            out.update(nb=self.nb[idx].long(), nb2=self.nb2[idx].long())
        if self.S:
            out.update(state=self.state[idx].float(), next_state=self.next_state[idx].float())
        return out


# ---------------- LOMAQ pieces ----------------
def red_neighbors(env, R, K, radius=6):
    """(N,K) slot indices of the K nearest alive red team mates within the view radius (-1 = none).
    Uses agent POSITIONS from the engine: training-time information only (CTDE), never used at execution."""
    h = env.handles[0]
    nb = np.full((len(R), K), -1, np.int64)
    ids = env.env.get_agent_id(h)
    if len(ids) == 0:
        return nb
    pos = np.asarray(env.env.get_pos(h))[:, :2].astype(np.float32)
    slot_of = {n: i for i, n in enumerate(R)}
    slots = np.array([slot_of.get(env.possible_agents[i], -1) for i in ids])
    keep = slots >= 0
    slots, pos = slots[keep], pos[keep]
    if len(slots) == 0:
        return nb
    d = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    d[d > radius * radius] = np.inf
    k = min(K, len(slots))
    order = np.argsort(d, 1)[:, :k]
    valid = np.isfinite(np.take_along_axis(d, order, 1))
    nb[slots, :k] = np.where(valid, slots[order], -1)
    return nb


class LocalMixer(nn.Module):
    """F_i(U_i, U_N(i)): Linear-ELU-Linear-ELU-Linear (hidden 32), monotonic in every input because all weights are
    projected to >= 0 after each update (LOMAQ Alg. 3)."""

    def __init__(self, K, hidden=32):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(K + 1, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, 1)])
        self.project()

    @torch.no_grad()
    def project(self):
        for l in self.layers:
            l.weight.clamp_(min=0.0)

    def forward(self, u):
        z = F.elu(self.layers[0](u))
        z = F.elu(self.layers[1](z))
        return self.layers[2](z).squeeze(-1)


def mixer_inputs(u, alive, nb):
    """u (B,N) utilities, alive (B,N), nb (B,N,K) -> (B,N,K+1) = [U_i, U_j for alive neighbours j (0 if none)]."""
    B, N = u.shape; K = nb.shape[-1]
    idx = nb.clamp(min=0).view(B, N * K)
    vals = torch.gather(u, 1, idx).view(B, N, K)
    valid = (nb >= 0) & (torch.gather(alive, 1, idx).view(B, N, K) > 0)
    return torch.cat([(u * alive).unsqueeze(-1), vals * valid], -1)


def vdn_mix(agent_q, alive_mask):
    return (agent_q * alive_mask).sum(dim=-1) / agent_q.shape[-1]


# ---------------- learners ----------------
class _Learner:
    needs_neighbors = False
    needs_state = False

    def __init__(self, cfg):
        self.cfg = cfg
        self.online = AgentQ(mask=cfg.get('mask', True), dueling=cfg.get('dueling', True),
                             no_zones=cfg.get('no_zones', False)).to(DEVICE)
        self.target = copy.deepcopy(self.online).eval()
        self.extra = []                                   # extra trainable modules (mixer)
        self.scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    def _make_optim(self):
        params = list(self.online.parameters()) + [p for m in self.extra for p in m.parameters()]
        self.params = params
        self.optim = torch.optim.Adam(params, lr=self.cfg['lr'])

    def _q(self, net, obs, act=None):
        B, N = obs.shape[:2]
        q = net(obs.flatten(0, 1)).view(B, N, -1)
        return q if act is None else q.gather(-1, act.unsqueeze(-1)).squeeze(-1).float()

    def _step(self, loss):
        self.optim.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optim)
        nn.utils.clip_grad_norm_(self.params, self.cfg['max_grad_norm'])
        self.scaler.step(self.optim)
        self.scaler.update()
        return loss.item()

    def _double_q_next(self, o2):
        tau = self.cfg.get('act_tau', 0.0) if self.cfg.get('soft_target') else 0.0
        if tau > 0:   # value of the Boltzmann policy we actually play: sum_a softmax(Q_on/tau)_a Q_targ(a) (expected SARSA)
            with torch.no_grad():
                pi = torch.softmax(self._q(self.online, o2).float() / tau, -1)
                return (pi * self._q(self.target, o2).float()).sum(-1)
        with torch.no_grad():
            a2 = self._q(self.online, o2).argmax(-1)                  # online net chooses
            return self._q(self.target, o2, a2)                       # target evaluates

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def soft_update(self, tau):
        """Polyak target update theta' <- (1-tau) theta' + tau theta (Lillicrap et al. 2016). tau = 1/target_every
        keeps the same mean target lag as the hard copy, but the regression target moves smoothly instead of jumping."""
        pairs = [(self.online, self.target)]
        if hasattr(self, 'mixer_t'):
            pairs.append((self.mixer, self.mixer_t))
        with torch.no_grad():
            for src, dst in pairs:
                d, s = list(dst.parameters()), list(src.parameters())
                torch._foreach_mul_(d, 1.0 - tau)
                torch._foreach_add_(d, s, alpha=tau)

    def set_lr(self, lr):
        for g in self.optim.param_groups:
            g['lr'] = lr


class IQLLearner(_Learner):
    def __init__(self, cfg):
        super().__init__(cfg); self._make_optim()

    def update(self, b):
        g = self.cfg['gamma']
        with autocast():
            q_sa = self._q(self.online, b['obs'], b['act'])
            q2 = self._double_q_next(b['next_obs'])
            y = b['rew'] + g * (1.0 - b['done'])[:, None] * b['next_alive'] * q2
        m = b['alive']
        loss = (F.smooth_l1_loss(q_sa, y, reduction='none') * m).sum() / m.sum().clamp(min=1.0)
        return self._step(loss)


class VDNLearner(_Learner):
    def __init__(self, cfg):
        super().__init__(cfg); self._make_optim()

    def update(self, b):
        g = self.cfg['gamma']
        with autocast():
            q_sa = self._q(self.online, b['obs'], b['act'])
            q2 = self._double_q_next(b['next_obs'])
        q_tot = vdn_mix(q_sa, b['alive'])
        with torch.no_grad():
            y_tot = vdn_mix(b['rew'], b['alive']) + g * (1.0 - b['done']) * vdn_mix(q2, b['next_alive'])
        return self._step(F.smooth_l1_loss(q_tot, y_tot))


class LOMAQLearner(_Learner):
    needs_neighbors = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.mixer = LocalMixer(cfg['lomaq_K']).to(DEVICE)
        self.mixer_t = copy.deepcopy(self.mixer).eval()
        self.extra = [self.mixer]
        self._make_optim()

    def update(self, b):
        g = self.cfg['gamma']
        with autocast():
            u_sa = self._q(self.online, b['obs'], b['act'])
            u2 = self._double_q_next(b['next_obs'])
        f_sa = self.mixer(mixer_inputs(u_sa, b['alive'], b['nb']))
        with torch.no_grad():
            y = b['rew'] + g * (1.0 - b['done'])[:, None] * b['next_alive'] * \
                self.mixer_t(mixer_inputs(u2, b['next_alive'], b['nb2']))
        m = b['alive']
        loss = (F.smooth_l1_loss(f_sa, y, reduction='none') * m).sum() / m.sum().clamp(min=1.0)
        out = self._step(loss)
        self.mixer.project()                              # keep F_i monotonic
        return out

    def sync_target(self):
        super().sync_target(); self.mixer_t.load_state_dict(self.mixer.state_dict())


# ---------------- global-state mixers: QMIX / QTRAN / QPLEX ----------------
# All three use the global map s (45,45,7) at TRAINING time only (centralised training); execution is argmax_a Q_i(o_i, a)
# of the same shared AgentQ as every other learner, so the exported policy has the official local-observation format.
STATE_SHAPE = (45, 45, 7)


class StateEncoder(nn.Module):
    """Global map (B,45,45,7) -> (B,emb). Two strided convolutions: 45 -> 22 -> 10."""

    def __init__(self, emb=64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(7, 16, 3, stride=2), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
                                 nn.Flatten(), nn.Linear(32 * 10 * 10, emb), nn.ReLU())

    def forward(self, s):
        return self.net(s.permute(0, 3, 1, 2).contiguous())


def team_sum(x, alive):
    """Alive-masked sum over agents divided by N (same normalisation as vdn_mix: team reward = mean reward)."""
    return (x * alive).sum(-1) / x.shape[-1]


def safe_q(q):
    """Masked actions carry -1e4; mixers that read the whole Q-vector see them clipped to a sane range."""
    return q.float().clamp(min=-20.0, max=20.0)


class QMixer(nn.Module):
    """QMIX (Rashid et al., ICML 2018): Q_tot = w2(s)^T ELU(W1(s)^T q + b1(s)) + V(s), |W1|,|w2| -> monotonic in q."""

    def __init__(self, n_agents=81, emb=32, s_emb=64, hyper=64):
        super().__init__()
        self.N, self.E = n_agents, emb
        self.enc = StateEncoder(s_emb)
        self.hw1 = nn.Sequential(nn.Linear(s_emb, hyper), nn.ReLU(), nn.Linear(hyper, n_agents * emb))
        self.hb1 = nn.Linear(s_emb, emb)
        self.hw2 = nn.Sequential(nn.Linear(s_emb, hyper), nn.ReLU(), nn.Linear(hyper, emb))
        self.V = nn.Sequential(nn.Linear(s_emb, emb), nn.ReLU(), nn.Linear(emb, 1))

    def forward(self, q, alive, s):
        B = q.shape[0]; e = self.enc(s)
        q = (q * alive / self.N).unsqueeze(1)                                   # (B,1,N); dead agents -> 0
        w1 = self.hw1(e).abs().view(B, self.N, self.E)
        h = F.elu(torch.bmm(q, w1).squeeze(1) + self.hb1(e))                   # (B,E)
        w2 = self.hw2(e).abs()
        return (h * w2).sum(-1) + self.V(e).squeeze(-1)


class QPlexMixer(nn.Module):
    """QPLEX (Wang et al., ICLR 2021), duplex dueling. Transformation Q_i' = w_i(s) Q_i + b_i(s), w_i > 0;
    V_i' = w_i max_a Q_i + b_i, A_i' = w_i (Q_i(u_i) - max_a Q_i) <= 0;  Q_tot = sum_i V_i' + sum_i lambda_i(s,u) A_i',
    lambda_i > 0 (IGM holds: Q_tot is maximised exactly at the individual greedy actions). lambda_i from the state
    embedding, the agent's own action and its (detached) trunk features; shared over agents (permutation invariant)."""

    def __init__(self, n_agents=81, s_emb=64, feat=256, hidden=64, n_act=21):
        super().__init__()
        self.N = n_agents
        self.enc = StateEncoder(s_emb)
        self.hw = nn.Linear(s_emb, n_agents); self.hb = nn.Linear(s_emb, n_agents)
        self.lam = nn.Sequential(nn.Linear(s_emb + feat + n_act, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.n_act = n_act

    def forward(self, q_sa, q_max, alive, s, z, act):
        e = self.enc(s)
        w = self.hw(e).abs() + 1e-3; b = self.hb(e)
        v = w * q_max + b
        adv = w * (q_sa - q_max)
        B, N = q_sa.shape
        x = torch.cat([e.unsqueeze(1).expand(B, N, -1), z.detach().float(), F.one_hot(act, self.n_act).float()], -1)
        lam = F.softplus(self.lam(x).squeeze(-1)) + 1e-3
        return team_sum(v, alive) + team_sum(lam * adv, alive)


class QTranNet(nn.Module):
    """QTRAN-base (Son et al., ICML 2019): joint Q_jt(s,u) and V_jt(s). Joint action enters as the alive-mean of a shared
    embedding of [agent trunk features (detached), one-hot action] (permutation-invariant over the 81 agents)."""

    def __init__(self, s_emb=64, feat=256, hidden=64, n_act=21):
        super().__init__()
        self.enc = StateEncoder(s_emb); self.n_act = n_act
        self.phi = nn.Sequential(nn.Linear(feat + n_act, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.qjt = nn.Sequential(nn.Linear(s_emb + hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.vjt = nn.Sequential(nn.Linear(s_emb, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def q(self, s, z, act, alive):
        e = self.enc(s)
        u = self.phi(torch.cat([z.detach().float(), F.one_hot(act, self.n_act).float()], -1))
        u = (u * alive.unsqueeze(-1)).sum(1) / alive.sum(1, keepdim=True).clamp(min=1.0)
        return self.qjt(torch.cat([e, u], -1)).squeeze(-1)

    def v(self, s):
        return self.vjt(self.enc(s)).squeeze(-1)


class _MixLearner(_Learner):
    needs_state = True

    def _qz(self, net, obs):
        B, N = obs.shape[:2]
        q, z = net.q_feat(obs.flatten(0, 1))
        return q.view(B, N, -1), z.view(B, N, -1)

    def _ind_loss(self, q_sa, q2, b):
        """Optional per-agent IQL TD term (cfg['ind_coef']): direct per-agent credit, see report."""
        y = b['rew'] + self.cfg['gamma'] * (1.0 - b['done'])[:, None] * b['next_alive'] * q2
        m = b['alive']
        return (F.smooth_l1_loss(q_sa, y.detach(), reduction='none') * m).sum() / m.sum().clamp(min=1.0)

    def _finish(self, loss, q_sa, q2, b):
        c = self.cfg.get('ind_coef', 0.0)
        if c:
            loss = loss + c * self._ind_loss(q_sa, q2, b)
        return self._step(loss)


class QMIXLearner(_MixLearner):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.mixer = QMixer().to(DEVICE); self.mixer_t = copy.deepcopy(self.mixer).eval()
        self.extra = [self.mixer]; self._make_optim()

    def update(self, b):
        g = self.cfg['gamma']
        with autocast():
            q_sa = self._q(self.online, b['obs'], b['act'])
            q2 = self._double_q_next(b['next_obs'])
        q_tot = self.mixer(q_sa, b['alive'], b['state'])
        with torch.no_grad():
            y = team_sum(b['rew'], b['alive']) + g * (1.0 - b['done']) * \
                self.mixer_t(q2.float(), b['next_alive'], b['next_state'])
        return self._finish(F.smooth_l1_loss(q_tot, y), q_sa, q2, b)

    def sync_target(self):
        super().sync_target(); self.mixer_t.load_state_dict(self.mixer.state_dict())


class QPLEXLearner(_MixLearner):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.mixer = QPlexMixer().to(DEVICE); self.mixer_t = copy.deepcopy(self.mixer).eval()
        self.extra = [self.mixer]; self._make_optim()

    def update(self, b):
        g = self.cfg['gamma']
        with autocast():
            q, z = self._qz(self.online, b['obs'])
        q = q.float()
        q_sa = q.gather(-1, b['act'].unsqueeze(-1)).squeeze(-1)
        q_tot = self.mixer(q_sa, q.max(-1).values, b['alive'], b['state'], z, b['act'])
        with torch.no_grad():
            with autocast():
                q2o = self._q(self.online, b['next_obs'])
                q2t, z2 = self._qz(self.target, b['next_obs'])
            a2 = q2o.argmax(-1)                                                   # Double-Q: online chooses
            q2t = q2t.float(); q2 = q2t.gather(-1, a2.unsqueeze(-1)).squeeze(-1)
            # at the greedy joint action every A_i' = 0, so Q_tot^-(s', u*) = sum_i V_i'(s') with Q_i(u*) as max
            y = team_sum(b['rew'], b['alive']) + g * (1.0 - b['done']) * \
                self.mixer_t(q2, q2, b['next_alive'], b['next_state'], z2, a2)
        return self._finish(F.smooth_l1_loss(q_tot, y), q_sa, q2, b)

    def sync_target(self):
        super().sync_target(); self.mixer_t.load_state_dict(self.mixer.state_dict())


class QTRANLearner(_MixLearner):
    """L = L_td(Q_jt) + l_opt * L_opt + l_nopt * L_nopt (QTRAN-base). Q_jt is fitted by TD on the team reward; the
    individual Q_i (and V_jt) are fitted only through the two factorisation constraints, Q_jt detached in them."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.mixer = QTranNet().to(DEVICE); self.mixer_t = copy.deepcopy(self.mixer).eval()
        self.extra = [self.mixer]; self._make_optim()

    def update(self, b):
        g = self.cfg['gamma']; al = b['alive']
        with autocast():
            q, z = self._qz(self.online, b['obs'])
        q = q.float()
        q_sa = q.gather(-1, b['act'].unsqueeze(-1)).squeeze(-1)
        a_opt = q.argmax(-1)
        q_opt = q.gather(-1, a_opt.unsqueeze(-1)).squeeze(-1)
        jt_sa = self.mixer.q(b['state'], z, b['act'], al)
        with torch.no_grad():
            with autocast():
                q2o, z2o = self._qz(self.online, b['next_obs'])
                q2t = self._q(self.target, b['next_obs'])
            a2 = q2o.argmax(-1)
            q2 = q2t.float().gather(-1, a2.unsqueeze(-1)).squeeze(-1)                # for the optional IQL term
            y = team_sum(b['rew'], al) + g * (1.0 - b['done']) * \
                self.mixer_t.q(b['next_state'], z2o, a2, b['next_alive'])
        l_td = F.smooth_l1_loss(jt_sa, y)
        v = self.mixer.v(b['state'])
        jt_opt = self.mixer.q(b['state'], z, a_opt, al).detach()
        l_opt = ((team_sum(q_opt, al) - jt_opt + v) ** 2).mean()
        l_nopt = (torch.clamp(team_sum(q_sa, al) - jt_sa.detach() + v, max=0.0) ** 2).mean()
        loss = l_td + self.cfg.get('qtran_opt', 1.0) * l_opt + self.cfg.get('qtran_nopt', 1.0) * l_nopt
        return self._finish(loss, q_sa, q2, b)

    def sync_target(self):
        super().sync_target(); self.mixer_t.load_state_dict(self.mixer.state_dict())


LEARNERS = {'iql': IQLLearner, 'vdn': VDNLearner, 'lomaq': LOMAQLearner,
            'qmix': QMIXLearner, 'qtran': QTRANLearner, 'qplex': QPLEXLearner}


def make_learner(name, cfg):
    return LEARNERS[name](cfg)


# ---------------- QTRAN as in the paper (Son et al., ICML 2019, arXiv:1905.05408) ----------------
class QTranPaperNet(nn.Module):
    """Sec. 3.2: Q_jt and V_jt take the SUM of hidden features of the individual networks (parameters shared at the lower
    layers, so L_td also trains the agent trunk): h_i = [h_Q,i(tau_i, u_i), h_V,i(tau_i)]. No global state.
    Sec. 3.4 (QTRAN-alt): counterfactual joint network, input [h_V,i, sum_{j!=i} h_Q,j] -> Q_jt(tau, ., u_-i) (21 outputs).
    Sums are divided by N=81 (fixed number of slots: a constant rescaling, same normalisation as every other learner).
    Two hidden layers of width 64, ReLU (Appendix, Tables 4-5)."""

    def __init__(self, feat=256, hidden=64, n_act=21):
        super().__init__()
        self.n_act = n_act
        self.hq = nn.Sequential(nn.Linear(feat + n_act, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.hv = nn.Sequential(nn.Linear(feat, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                         nn.Linear(hidden, o))
        self.qjt, self.vjt = mlp(hidden, 1), mlp(hidden, 1)
        self.cf = mlp(2 * hidden, n_act)                                       # QTRAN-alt counterfactual joint net

    def hQ(self, z, act, alive):
        """per-agent h_Q,i (B,N,H), dead agents zeroed."""
        return self.hq(torch.cat([z.float(), F.one_hot(act, self.n_act).float()], -1)) * alive.unsqueeze(-1)

    def hV(self, z, alive):
        return self.hv(z.float()) * alive.unsqueeze(-1)

    def q(self, hq):                       # Q_jt(tau, u)
        return self.qjt(hq.sum(1) / hq.shape[1]).squeeze(-1)

    def v(self, hv):                       # V_jt(tau)
        return self.vjt(hv.sum(1) / hv.shape[1]).squeeze(-1)

    def q_cf(self, hq, hv):                # Q_jt(tau, ., u_-i) for every agent i: (B,N,A)
        N = hq.shape[1]
        others = (hq.sum(1, keepdim=True) - hq) / N
        return self.cf(torch.cat([hv, others], -1))


class QTRANPaperLearner(_Learner):
    """QTRAN-base (Algorithm 1, eq. 6): L = L_td + l_opt L_opt + l_nopt L_nopt, squared losses, Q_jt fixed (Q_hat) in
    L_opt / L_nopt; y = r + g Q_jt(tau', u_bar'; theta^-) with u_bar' = argmax_i Q_i(tau'_i, .; theta^-).
    alt=True -> QTRAN-alt: L_nopt replaced by L_nopt-min = 1/N sum_i (min_{u_i} D(tau, u_i, u_-i))^2,
    D = Q'_jt(tau, u_i, u_-i) - Q_hat_jt(tau, u_i, u_-i) + V_jt, Q'_jt(tau, ., u_-i) = Q_i(.) + sum_{j!=i} Q_j(u_j);
    L_td and L_opt computed for all agents through the counterfactual network (Sec. 3.4)."""
    alt = False

    def __init__(self, cfg):
        super().__init__(cfg)
        self.mixer = QTranPaperNet().to(DEVICE); self.mixer_t = copy.deepcopy(self.mixer).eval()
        self.extra = [self.mixer]; self._make_optim()

    def _qz(self, net, obs):
        B, N = obs.shape[:2]
        q, z = net.q_feat(obs.flatten(0, 1))
        return q.view(B, N, -1).float(), z.view(B, N, -1)

    def update(self, b):
        g, M = self.cfg['gamma'], self.mixer
        al, al2, N = b['alive'], b['next_alive'], b['alive'].shape[1]
        with autocast():
            q, z = self._qz(self.online, b['obs'])
        a_bar = q.argmax(-1)
        q_sa = q.gather(-1, b['act'].unsqueeze(-1)).squeeze(-1)
        q_bar = q.gather(-1, a_bar.unsqueeze(-1)).squeeze(-1)
        hq_u, hq_bar, hv = M.hQ(z, b['act'], al), M.hQ(z, a_bar, al), M.hV(z, al)
        with torch.no_grad():
            with autocast():
                q2t, z2t = self._qz(self.target, b['next_obs'])
            a2 = q2t.argmax(-1)                                             # u_bar' from theta^- (Algorithm 1)
            T = self.mixer_t
            hq2 = T.hQ(z2t, a2, al2)
            nd = g * (1.0 - b['done'])
            r_tot = team_sum(b['rew'], al)
            if self.alt:
                q2cf = T.q_cf(hq2, T.hV(z2t, al2)).gather(-1, a2.unsqueeze(-1)).squeeze(-1)    # (B,N)
                y = r_tot[:, None] + nd[:, None] * q2cf
            else:
                y = r_tot + nd * T.q(hq2)
        if not self.alt:
            l_td = F.mse_loss(M.q(hq_u), y)
            v = M.v(hv)
            l_opt = ((team_sum(q_bar, al) - M.q(hq_bar).detach() + v) ** 2).mean()
            l_n = (torch.clamp(team_sum(q_sa, al) - M.q(hq_u).detach() + v, max=0.0) ** 2).mean()
        else:
            m = al.sum().clamp(min=1.0)
            cf_u = M.q_cf(hq_u, hv)                                           # (B,N,A) given others' taken actions
            cf_bar = M.q_cf(hq_bar, hv)
            l_td = (((cf_u.gather(-1, b['act'].unsqueeze(-1)).squeeze(-1) - y) ** 2) * al).sum() / m
            v = M.v(hv)[:, None]
            s_u, s_bar = team_sum(q_sa, al)[:, None], team_sum(q_bar, al)[:, None]
            opt = (s_bar - cf_bar.gather(-1, a_bar.unsqueeze(-1)).squeeze(-1).detach() + v) ** 2
            l_opt = (opt * al).sum() / m
            qp = (s_u[..., None] - (q_sa * al)[..., None] / N) + (q * al[..., None]) / N   # Q'_jt(tau, ., u_-i)
            D = qp - cf_u.detach() + v[..., None]
            D = D.masked_fill(q < -1e3, float('inf'))                        # invalid actions are not in U_i
            l_n = ((D.min(-1).values ** 2) * al).sum() / m
        loss = l_td + self.cfg.get('qtran_opt', 1.0) * l_opt + self.cfg.get('qtran_nopt', 1.0) * l_n
        return self._step(loss)

    def sync_target(self):
        super().sync_target(); self.mixer_t.load_state_dict(self.mixer.state_dict())


class QTRANAltLearner(QTRANPaperLearner):
    alt = True


LEARNERS.update(qtran_paper=QTRANPaperLearner, qtran_alt=QTRANAltLearner)
