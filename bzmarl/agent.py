"""Drop-in agent API: one call turns any policy file into an object with .act(obs) -> actions.

    from bzmarl.agent import load_agent
    red = load_agent('policies/final_hard.pt')          # TorchScript file (official format)
    red = load_agent('random') / load_agent('heuristic') # built-in reference opponents
    red = load_agent('teacher')                          # privileged flank bot (reads the global state; evaluate
                                                         # with common.evaluate_with_bots so it gets attached)
    red = load_agent('policies/ppot_s1_hard.pt@1.0')     # same file, re-sampled at execution temperature T (0 = greedy)
    actions = red.act(obs)                               # obs (N,13,13,7) float32 -> (N,) int64

Only the LOCAL observation is used, so the agent can be dropped into any other evaluation harness.
"""
import os

import torch

from .common import DEVICE, RandomPolicy, TemperaturePolicy, load_policy
from .heuristics import HEURISTIC_STYLES, GreedyQPolicy, HeuristicPolicy
from .nets import load_q_state

BUILTIN = ('random', 'teacher', 'phalanx') + tuple(f'heuristic_{s}' for s in HEURISTIC_STYLES) + ('heuristic',)


# Execution temperature already inside the exported hard files (see the notebooks, section "Export"):
# PPO-T samples softmax(z / 0.7); LOMAQ-T samples softmax(U / 0.3). Raw checkpoints (hard_candidates) use 1.0.
T_EXPORT = {'ppot': 0.7, 'lomaqt': 0.3}


def export_temperature(path):
    name = os.path.basename(path)
    if 'step' in name:          # raw checkpoint from hard_candidates/: plain actor logits
        return 1.0
    return next((t for k, t in T_EXPORT.items() if name.startswith(k)), 1.0)


def load_agent(spec, deterministic=False, seed=None):
    """spec: path to a TorchScript .pt policy | 'path.pt@T' (re-sample at temperature T, 0 = greedy) |
    path to a *_state.pt checkpoint | 'random' | 'heuristic[_style]' | 'phalanx' | 'teacher'."""
    if spec == 'teacher':
        from .strong_bot import FocusFireBot
        return FocusFireBot()
    if '@' in spec:
        path, t = spec.rsplit('@', 1)
        return TemperaturePolicy(torch.jit.load(path, map_location=DEVICE), export_temperature(path), float(t))
    if spec == 'random':
        return RandomPolicy(seed=seed)
    if spec == 'phalanx':
        from .heuristics import PhalanxPolicy
        return PhalanxPolicy()
    if spec.startswith('heuristic'):
        style = spec.split('_', 1)[1] if '_' in spec else 'aggressive'
        return HeuristicPolicy(style)
    if not os.path.isfile(spec):
        raise FileNotFoundError(spec)
    if spec.endswith('_state.pt'):
        return GreedyQPolicy(load_q_state(spec))
    # official path: exactly how evaluate() in the notebook loads a policy (Categorical over the logits;
    # our exported logits are one-hot * 25, i.e. greedy)
    return load_policy(spec, deterministic=deterministic)


def parse_named(items):
    """['name=path', 'path', 'random'] -> {name: spec}."""
    out = {}
    for it in items:
        name, spec = it.split('=', 1) if '=' in it else (os.path.splitext(os.path.basename(it))[0], it)
        out[name] = spec
    return out
