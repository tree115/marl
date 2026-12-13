"""Shared utilities: environment import, Policy API, official evaluate() (verbatim from the starter kit), S_B score.

Everything that touches the official protocol lives here so every script uses exactly the same code as the notebook.
"""
import json
import os
import random

import numpy as np
import torch

# Windows: battle_zones compiles its engine with MinGW g++; the DLL needs the MinGW runtime on the search path.
if os.name == 'nt':
    for _d in [os.environ.get('BZ_DLL_DIR', ''), r'C:\msys64\ucrt64\bin', r'C:\msys64\mingw64\bin']:
        if _d and os.path.isdir(_d):
            os.add_dll_directory(_d)

import battle_zones as bz  # noqa: E402

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_AGENTS = 81
OBS_SHAPE = (13, 13, 7)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------- Policy API (verbatim from the starter kit) ----------------
class Policy:
    def act(self, obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RandomPolicy(Policy):
    def __init__(self, n_actions=bz.N_ACTIONS, seed=None):
        self.n, self.rng = n_actions, np.random.default_rng(seed)

    def act(self, obs):
        return self.rng.integers(0, self.n, size=len(obs))


class TorchPolicy(Policy):
    # wraps any module obs (N,13,13,7) -> logits (N,21)
    def __init__(self, module, device=DEVICE, deterministic=False):
        self.m, self.device, self.det = module.to(device).eval(), device, deterministic

    @torch.no_grad()
    def act(self, obs):
        if len(obs) == 0:
            return np.zeros(0, dtype=np.int64)
        logits = self.m(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        a = logits.argmax(-1) if self.det else torch.distributions.Categorical(logits=logits).sample()
        return a.cpu().numpy()


def load_policy(path, **kw) -> TorchPolicy:
    return TorchPolicy(torch.jit.load(path, map_location=DEVICE), **kw)


def team_names(env, team):
    return [a for a in env.possible_agents if a.startswith(team)]


def stack_obs(obs_dict, names, live, shape=OBS_SHAPE):
    # dict -> (N, 13, 13, 7) array + alive mask over a fixed list of agent slots
    x = np.zeros((len(names),) + shape, dtype=np.float32)
    m = np.zeros(len(names), dtype=np.float32)
    for i, n in enumerate(names):
        if n in live:
            x[i] = obs_dict[n]; m[i] = 1.0
    return x, m


# ---------------- Official evaluation - DO NOT MODIFY (verbatim from the starter kit) ----------------
EVAL_SEED = 2026_12_16


def run_episode(env, red_policy, blue_policy, seed, record=False):
    obs, _ = env.reset(seed=seed)
    R, B = team_names(env, "red"), team_names(env, "blue")
    frames = [bz.render_state(env.state(), cell=6)] if record else None
    while env.agents:
        live = set(env.agents)
        xr, mr = stack_obs(obs, R, live); xb, mb = stack_obs(obs, B, live)
        ar, ab = red_policy.act(xr), blue_policy.act(xb)
        actions = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
        actions.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})
        obs, *_ = env.step(actions)
        if record:
            frames.append(bz.render_state(env.state(), cell=6))
    return env.get_stats(), frames


def evaluate(red_policy, blue_policy, setting, n_episodes=20, seed=EVAL_SEED, max_cycles=500):
    env = bz.parallel_env(setting, max_cycles=max_cycles)
    eps = [run_episode(env, red_policy, blue_policy, seed + k)[0] for k in range(n_episodes)]
    n_red, n_blue = eps[0]["n_red"], eps[0]["n_blue"]
    kills = sum(e["red_kills"] for e in eps); deaths = sum(e["red_deaths"] for e in eps)
    return dict(
        setting=setting, episodes=n_episodes,
        win=np.mean([e["winner"] == "red" for e in eps]),
        draw=np.mean([e["winner"] == "draw" for e in eps]),
        loss=np.mean([e["winner"] == "blue" for e in eps]),
        kill_pct=100 * kills / (n_blue * n_episodes),
        death_pct=100 * deaths / (n_red * n_episodes),
        kd_ratio=kills / max(1, deaths),
        mean_len=np.mean([e["frames"] for e in eps]),
    )


def evaluate_with_bots(red_policy, blue_policy, setting, n_episodes=20, seed=EVAL_SEED, max_cycles=500):
    """evaluate() above, unchanged, except that a policy with .attach(env, team, seed) - the privileged teacher bot,
    which reads the global state - is attached to the environment evaluate() plays on. Same seeds, same metrics."""
    env = bz.parallel_env(setting, max_cycles=max_cycles)
    for p, team, s in ((red_policy, 'red', 1), (blue_policy, 'blue', 2)):
        if hasattr(p, 'attach'):
            p.attach(env, team, seed=s)
    eps = [run_episode(env, red_policy, blue_policy, seed + k)[0] for k in range(n_episodes)]
    n_red, n_blue = eps[0]["n_red"], eps[0]["n_blue"]
    kills = sum(e["red_kills"] for e in eps); deaths = sum(e["red_deaths"] for e in eps)
    return dict(
        setting=setting, episodes=n_episodes,
        win=np.mean([e["winner"] == "red" for e in eps]),
        draw=np.mean([e["winner"] == "draw" for e in eps]),
        loss=np.mean([e["winner"] == "blue" for e in eps]),
        kill_pct=100 * kills / (n_blue * n_episodes),
        death_pct=100 * deaths / (n_red * n_episodes),
        kd_ratio=kills / max(1, deaths),
        mean_len=np.mean([e["frames"] for e in eps]),
    )


class TemperaturePolicy(TorchPolicy):
    """Re-sample an exported file at another execution temperature without retraining.

    An exported hard file outputs log_softmax(logits) / T_export, so scaling its output by T_export / T samples
    softmax(logits / T); T = 0 means greedy (argmax)."""
    def __init__(self, module, t_export, t, device=DEVICE):
        super().__init__(module, device=device, deterministic=(t == 0))
        self.scale = 1.0 if t == 0 else t_export / t

    @torch.no_grad()
    def act(self, obs):
        if len(obs) == 0 or self.det:
            return super().act(obs)
        logits = self.m(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        return torch.distributions.Categorical(logits=logits * self.scale).sample().cpu().numpy()


def fmt(r):
    return (f"[{r['setting']}] win {100*r['win']:5.1f}% | draw {100*r['draw']:5.1f}% | "
            f"loss {100*r['loss']:5.1f}% | kill {r['kill_pct']:5.1f}% | death {r['death_pct']:5.1f}% | "
            f"K/D {r['kd_ratio']:.2f} | len {r['mean_len']:.0f}")


# ---------------- Scoring / IO helpers ----------------
def sb_score(rs):
    """Subtask-B per-match score averaged over results: 0.8(W + 0.5D) + 0.2(kill% - death% + 100)/200."""
    if isinstance(rs, dict):
        rs = [rs]
    return float(np.mean([0.8 * (r['win'] + 0.5 * r['draw']) + 0.2 * (r['kill_pct'] - r['death_pct'] + 100) / 200
                          for r in rs]))


def to_jsonable(v):
    if isinstance(v, dict):
        return {k: to_jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(obj), f, indent=2, ensure_ascii=False)
    return path
