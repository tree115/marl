"""Q-network, observation-based action mask, checkpoint ensemble and TorchScript export.

The exported module maps a LOCAL observation batch (N,13,13,7) to logits (N,21): the official interface.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from battle_zones.env import ATTACK_OFFSETS, MOVE_OFFSETS

from .common import DEVICE, bz

MOVE_CELLS = [(6 + dy, 6 + dx) for dx, dy in MOVE_OFFSETS]      # observation cell targeted by each move
ATTACK_CELLS = [(6 + dy, 6 + dx) for dx, dy in ATTACK_OFFSETS]  # observation cell targeted by each attack


def valid_actions(obs):
    """Action mask from the agent's OWN observation (B,13,13,7) -> bool (B,21).
    Move: target cell holds no wall, team mate or enemy ('stay' always valid). Attack: an enemy is on the cell."""
    occupied = (obs[..., 0] + obs[..., 1] + obs[..., 3]) > 0
    move = torch.stack([torch.ones_like(occupied[:, y, x]) if k == 6 else ~occupied[:, y, x]
                        for k, (y, x) in enumerate(MOVE_CELLS)], -1)
    attack = torch.stack([obs[:, y, x, 3] > 0 for y, x in ATTACK_CELLS], -1)
    return torch.cat([move, attack], -1)


class AgentQ(nn.Module):
    """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values. Dueling head + optional action mask."""

    def __init__(self, hidden=256, mask=True, dueling=True, no_zones=False):
        super().__init__()
        self.mask, self.dueling, self.no_zones = mask, dueling, no_zones
        if no_zones:   # ablation: the network never sees the 2 zone channels [red_zone, green_zone] (mask still works)
            self.register_buffer('chmask', torch.tensor([1., 1., 1., 1., 1., 0., 0.]))
        self.trunk = nn.Sequential(
            nn.Conv2d(7, 32, 3), nn.ReLU(),
            nn.Conv2d(32, 64, 3), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * 9 * 9, hidden), nn.ReLU())
        self.value = nn.Linear(hidden, 1)
        self.adv = nn.Linear(hidden, bz.N_ACTIONS)

    def q_feat(self, obs):
        """(Q-values, trunk features); the features feed the QTRAN / QPLEX mixers during training only."""
        x = obs * self.chmask if self.no_zones else obs
        z = self.trunk(x.permute(0, 3, 1, 2).contiguous())
        a = self.adv(z)
        q = self.value(z) + a - a.mean(-1, keepdim=True) if self.dueling else a
        if self.mask:
            q = q.masked_fill(~valid_actions(obs), -1e4)
        return q, z

    def forward(self, obs):
        return self.q_feat(obs)[0]


class EnsembleQ(nn.Module):
    """Average of the Q-values of several checkpoints (Averaged-DQN, Anschel et al., ICML 2017)."""

    def __init__(self, nets):
        super().__init__()
        self.members = nn.ModuleList(nets)

    def forward(self, obs):
        return torch.stack([m(obs) for m in self.members]).mean(0)


class QToLogits(nn.Module):
    """Greedy Q action -> near-deterministic logits, so the official Categorical wrapper plays the greedy action."""

    def __init__(self, q_network, greedy_logit=25.0, tau=0.0):
        super().__init__(); self.q = q_network; self.greedy_logit = float(greedy_logit); self.tau = float(tau)

    def forward(self, obs):
        q_values = self.q(obs)
        if self.tau > 0:        # Boltzmann policy softmax(Q / tau); masked actions have Q = -1e4 -> probability 0
            return q_values.float() / self.tau
        greedy_action = q_values.argmax(dim=-1)
        return F.one_hot(greedy_action, num_classes=q_values.shape[-1]).float() * self.greedy_logit


def save_policy(model, path, tau=0.0):
    """Export a Q-network (or ensemble) as a TorchScript policy file (N,13,13,7) -> (N,21)."""
    model.eval().cpu()
    wrapper = QToLogits(model, greedy_logit=25.0, tau=tau).eval()
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, torch.zeros(2, 13, 13, 7))
    torch.jit.save(traced, path)
    model.to(DEVICE)
    return path


def load_q_state(path, **kw):
    """Rebuild an AgentQ from a saved state_dict (checkpoints in *_checkpoints/ or *_state.pt)."""
    sd = torch.load(path, map_location=DEVICE)
    kw.setdefault('no_zones', any(k.endswith('chmask') for k in sd))
    if any(k.startswith('members.') for k in sd):
        n = 1 + max(int(k.split('.')[1]) for k in sd if k.startswith('members.'))
        q = EnsembleQ([AgentQ(**kw) for _ in range(n)])
    else:
        q = AgentQ(**kw)
    q.load_state_dict(sd)
    return q.to(DEVICE).eval()
