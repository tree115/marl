"""Training loop shared by every variant (one config dict switches learner / opponents / selection / ensemble).

    from bzmarl.train import make_config, train_one_setting
    cfg = make_config('final')                      # or 'iql_league', 'vdn_league', ...
    model, history, episodes, info = train_one_setting('hard', seed=456, budget_seconds=35*60, cfg=cfg)

Same signature/behaviour as section 6 of the notebook: training, checkpoints and checkpoint selection all happen
inside `budget_seconds`; nothing here uses EVAL_SEED or a staff baseline.
"""
import copy
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

from .common import DEVICE, bz, seed_everything, stack_obs, team_names
from .imitation import DemoBuffer, margin_loss
from .league import League
from .learners import LEARNERS, STATE_SHAPE, ReplayBuffer, autocast, make_learner, red_neighbors
from .nets import valid_actions
from .selection import make_ensemble, select_checkpoint

# ------------------------------------------------------------------------------------------------------------------
# Configuration. BASE_CFG = the final method; VARIANTS = the ablation steps of the report (overrides of BASE_CFG).
# ------------------------------------------------------------------------------------------------------------------
BASE_CFG = dict(
    learner='lomaq', mask=True, dueling=True,
    max_cycles=500, gamma=0.99, lr=5e-4, batch_size=32, replay_size=10_000, warmup=1_000, train_every=4,
    target_every=200, max_grad_norm=10.0, epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_steps=15_000,
    reward_args=dict(step_reward=0., dead_penalty=-1., attack_penalty=-0.02), approach_coef=0.05, no_zones=False,
    act_tau=0.0, soft_target=False,   # act_tau>0: Boltzmann play/selection/export; soft_target: expected-SARSA target under it
    opponents='league', heuristic_styles=('aggressive',), pfsp=True,
    league_warmup_min=2.0, snapshot_every=2000, pool_size=8, p_latest=0.35, p_random=0.05, pfsp_ema=0.1,
    select=True, ensemble=True, ensemble_k=3,
    hard_checkpoints=(0.25, 0.5, 0.75), select_reserve_s=270,
    easy_checkpoints=(1 / 3, 2 / 3), easy_select_reserve_s=150, easy_val_episodes=8,
    val_seed=1_000, val_episodes=16, fixed_weight=0.7, select_styles=('aggressive',),
    lomaq_K=8, n_envs=4, log_every_eps=5,
    # stability options (off by default = behaviour of every earlier run):
    pool_mode='recent',     # 'reservoir': uniform sample of ALL past snapshots (fictitious play), see League
    tau=0.0,                # >0: Polyak target update every step instead of the hard copy every target_every
    lr_final_frac=1.0,      # <1: lr decays linearly in wall-clock time to lr*lr_final_frac at train_end
    ema_decay=0.0,          # >0: checkpoints/export use an EMA of the online weights (weight averaging)
    p_bot=0.0,              # >0: after warm-up, this fraction of episodes is played against the global-state bot
    bot_noise0=0.8, bot_step=0.05,   # bot curriculum: start mostly random, staircase to the 50%-win point
    select_bot=False,       # True: the full-strength bot is a fixed judge in checkpoint selection
    # imitation of the bot by the local Q-network (bzmarl/imitation.py), inside the time budget of each setting:
    imitate=False, bc_seconds=dict(easy=150, hard=240), bc_episodes=120, bc_epochs=4,
    dagger_rounds=2, dagger_episodes=30, dagger_epochs=2,
    dqfd_lambda=0.0, dqfd_every=4, dqfd_batch=256,   # >0: DQfD margin term on the imitation data during Q-learning
    dqfd_anneal=0.0,        # >0: lambda decays linearly to 0 at this fraction of the training time (Kickstarting)
    dqfd_lambda_floor=0.0,  # with dqfd_anneal: lambda never goes below floor * dqfd_lambda
    qfilter=False, qfilter_slack=0.0,   # imitate only where the target net does not prefer another action (Nair 2018)
    online_dagger=False, dagger_keep=0.25, demo_cap=400_000,  # bot labels the states the learner visits during RL
)

VARIANTS = {
    # name: (overrides, one-line description). Order = the order in which the report introduces them.
    'starter_vdn':  (dict(learner='vdn', mask=False, opponents='random', select=False, ensemble=False,
                          approach_coef=0.0), 'VDN as in the starter kit: no mask, trains against random only'),
    'iql_nomask':   (dict(learner='iql', mask=False, pfsp=False, ensemble=False),
                     'IQL + league, without the action mask'),
    'iql_league':   (dict(learner='iql', pfsp=False, ensemble=False),
                     'IQL + action mask + fixed-probability league + checkpoint selection'),
    'vdn_league':   (dict(learner='vdn', pfsp=False, ensemble=False),
                     'same as iql_league, learner swapped for VDN'),
    'lomaq_league': (dict(learner='lomaq', pfsp=False, ensemble=False),
                     'same as iql_league, learner swapped for LOMAQ (local mixer)'),
    'lomaq_pfsp':   (dict(learner='lomaq', pfsp=True, ensemble=True),
                     'LOMAQ + PFSP opponent sampling + top-3 checkpoint ensemble'),
    'lomaq_4heur':  (dict(heuristic_styles=('aggressive', 'kite', 'healer', 'defensive'),
                          select_styles=('aggressive', 'kite', 'healer', 'defensive')),
                     'final + 4 scripted styles in league and selection'),
    'lomaq_2heur':  (dict(heuristic_styles=('aggressive', 'kite'), fixed_weight=0.4),
                     'final + 2 scripted styles, selection 0.4 heuristic / 0.6 peer'),
    'final':        (dict(), 'LOMAQ + mask + PFSP league + always-ensemble + 4 parallel envs (submitted notebook)'),
    # Global-state mixers, same pipeline as lomaq_pfsp (mask + PFSP league + selection + top-3 ensemble), learner swapped
    'qmix_pfsp':    (dict(learner='qmix'), 'QMIX (hypernetwork monotonic mixer on the global state), learner swapped'),
    'qtran_pfsp':   (dict(learner='qtran'), 'QTRAN-base (joint Q_jt + factorisation constraints), learner swapped'),
    'qplex_pfsp':   (dict(learner='qplex'), 'QPLEX (duplex dueling, positive attention weights), learner swapped'),
    'vdn_pfsp':     (dict(learner='vdn'), 'VDN, same pipeline (reference for the mixers)'),
    'qtranp_pfsp':  (dict(learner='qtran_paper'), 'QTRAN-base as in the paper: shared lower layers, summed hidden features'),
    'iql_pfsp':     (dict(learner='iql'), 'IQL with the exact final pipeline (mask + PFSP + ensemble + 4 envs), no mixer'),
    'qtranalt_pfsp': (dict(learner='qtran_alt'), 'QTRAN-alt as in the paper: counterfactual joint network, L_nopt-min'),
    'qmix_aux':     (dict(learner='qmix', ind_coef=1.0), 'QMIX + per-agent IQL TD term (ind_coef=1)'),
    'qtran_aux':    (dict(learner='qtran', ind_coef=1.0), 'QTRAN + per-agent IQL TD term (ind_coef=1)'),
    'qplex_aux':    (dict(learner='qplex', ind_coef=1.0), 'QPLEX + per-agent IQL TD term (ind_coef=1)'),
    # Fictitious-play pool: the old pool kept the last 8 snapshots taken every 2000 steps = only the last ~16k
    # steps (~2 min) of play, i.e. near-pure self-play, which cycles and forgets in non-transitive games.
    'lomaq_fsp_pool': (dict(snapshot_every=15_000, pool_size=16, pool_mode='reservoir'),
                       'final + reservoir pool over the whole run (fictitious play), snapshot every 15k steps'),
    'lomaq_fsp':    (dict(snapshot_every=15_000, pool_size=16, pool_mode='reservoir',
                          tau=0.005, lr_final_frac=0.1, ema_decay=0.9995),
                     'lomaq_fsp_pool + Polyak target (tau=1/200) + linear lr decay to 10% + EMA weights'),
    # Global-state focus-fire bot (Lanchester: concentrate fire, wide line wrapping the flanks). It beats every model
    # we trained (pfsp_s3 99%, v13 ~95%, 50 games/side), i.e. it exposes a weakness self-play did not fix.
    # Teacher-student: the local Q-net first imitates the bot (demos + DAgger, DQfD margin loss, ~4 min of the hard
    # budget), then the usual PFSP Q-learning starts from it (low initial epsilon: the policy is already good).
    'lomaq_dqfd':   (dict(imitate=True, dqfd_lambda=0.1, epsilon_start=0.2, epsilon_decay_steps=5_000, select_bot=True),
                     'final + bot imitation (demos + 2 DAgger rounds) + DQfD margin term (lambda 0.1) during Q-learning'),
    # DQfD paper weight (Hester et al. 2018: lambda_2 = 1.0); lambda 0.1 let RL drift into a style pfsp_s3 counters
    # (v13 0.906 but pfsp_s3 0.170) while the imitation-only student is balanced (0.861 / 0.767). The post-imitation
    # network is also a selection candidate, so selection can fall back to it if Q-learning makes things worse.
    'lomaq_dqfd1':  (dict(imitate=True, dqfd_lambda=1.0, epsilon_start=0.2, epsilon_decay_steps=5_000, select_bot=True,
                          ckpt_after_pretrain=True),
                     'final + bot imitation (demos + 2 DAgger rounds) + DQfD margin term lambda 1.0 + post-imitation '
                     'checkpoint as selection candidate'),
    # Online DAgger: during Q-learning the bot (attached to red in every env worker) labels the states the LEARNER
    # visits against its real league opponents; a random 25% of them join a FIFO demonstration buffer that feeds the
    # DQfD term. DAgger's guarantee (Ross et al. 2011) needs labels on the learner's own state distribution, which
    # moves while RL changes the policy; the pre-training rounds only cover the start of the run.
    'lomaq_dqfd_dag': (dict(imitate=True, dqfd_lambda=1.0, epsilon_start=0.2, epsilon_decay_steps=5_000,
                            select_bot=True, ckpt_after_pretrain=True, online_dagger=True),
                       'lomaq_dqfd1 + online DAgger: bot labels on the learner states during Q-learning'),
    # Same config, new teacher (strong_bot.py rule 'flank'): never steps into contact except at cells adjacent to
    # <= 1 enemy (corners/flanks). The engine resolves attacks before moves and red moves first, so the old bot (and
    # its student) lost as red (bot vs bot 8/92); the flank bot is side-symmetric (50/50) and beats v13/dag1 100%.
    'lomaq_dag_flank': (dict(imitate=True, dqfd_lambda=1.0, epsilon_start=0.2, epsilon_decay_steps=5_000,
                            select_bot=True, ckpt_after_pretrain=True, online_dagger=True),
                       'lomaq_dqfd_dag with the side-symmetric flank-entry teacher bot'),
    # Student beyond the teacher. The teacher is a fixed heuristic, so imitation caps the student at the teacher's
    # level (flank1 vs bot ~0.22). Kickstarting (Schmitt et al. 2018): the imitation weight decays to 0 so the last
    # part of the run is pure Q-learning, free to improve on the teacher; the 'imitation' checkpoint and the bot judge
    # in the selection guard against drifting off (lambda 0.1 lost to pfsp_s3). Q-filter (Nair et al., ICRA 2018):
    # the margin term is applied only on states where the target network's value of the teacher action is within
    # `qfilter_slack` of its best action, i.e. RL may overrule the teacher where its own estimate is clearly better.
    'lomaq_flank_ks': (dict(imitate=True, dqfd_lambda=1.0, dqfd_anneal=0.6, epsilon_start=0.2, epsilon_decay_steps=5_000,
                            select_bot=True, ckpt_after_pretrain=True, online_dagger=True),
                       'lomaq_dag_flank + Kickstarting: imitation weight 1 -> 0 at 60% of the training time'),
    'lomaq_flank_qf': (dict(imitate=True, dqfd_lambda=1.0, qfilter=True, qfilter_slack=0.8, epsilon_start=0.2,
                            epsilon_decay_steps=5_000, select_bot=True, ckpt_after_pretrain=True, online_dagger=True),
                       'lomaq_dag_flank + Q-filter on the imitation term'),
    # Best response to the teacher (AlphaStar-style exploiter games). Imitation alone plateaus: on its own states the
    # student agrees with the bot 93-94% yet wins 16-24% (the missing 6% is centralised target assignment it cannot
    # see). Now that it wins some games, 30% of the games are played against the bot itself so Q-learning can find
    # what beats this fixed, deterministic rule; the noise staircase keeps those games near 50% (Levitt 1971).
    'lomaq_flank_bot': (dict(imitate=True, dqfd_lambda=1.0, epsilon_start=0.2, epsilon_decay_steps=5_000,
                             select_bot=True, ckpt_after_pretrain=True, online_dagger=True, p_bot=0.3, bot_noise0=0.3),
                        'lomaq_dag_flank + 30% of the games vs the flank bot (noise staircase from 0.3)'),
    # Stronger RL on top of lomaq_flank_bot (two single-change ablations).
    # (1) half of the games vs the bot: more best-response signal against the teacher.
    'lomaq_flank_bot50': (dict(imitate=True, dqfd_lambda=1.0, epsilon_start=0.2, epsilon_decay_steps=5_000,
                               select_bot=True, ckpt_after_pretrain=True, online_dagger=True, p_bot=0.5, bot_noise0=0.3),
                          'lomaq_flank_bot with 50% of the games vs the bot'),
    # (2) soft Kickstarting: lambda 1 -> 0.3 over 60% of the time, then kept at 0.3. lomaq_flank_ks showed that a small
    # lambda gave the best checkpoint (0.856 at 15 min) while lambda = 0 collapsed (0.036), so the floor keeps the anchor.
    'lomaq_flank_bot_ks': (dict(imitate=True, dqfd_lambda=1.0, dqfd_anneal=0.6, dqfd_lambda_floor=0.3,
                                epsilon_start=0.2, epsilon_decay_steps=5_000, select_bot=True, ckpt_after_pretrain=True,
                                online_dagger=True, p_bot=0.3, bot_noise0=0.3),
                           'lomaq_flank_bot + imitation weight 1 -> 0.3 (floor) over 60% of the training time'),
    # Ablations requested by the brief, each a single change to the submitted lomaq_flank_bot.
    # V33 (policy-based) beats the teacher with a stochastic policy and a teacher weight annealed to ~0.05.
    # (a) value-based analogue of a learned stochastic policy: play / explore / select / export softmax(Q/0.3), and
    # bootstrap on the value of that Boltzmann policy (expected SARSA, van Seijen 2009) instead of max_a Q.
    'lomaq_flank_bot_ks_soft': (dict(imitate=True, dqfd_lambda=1.0, dqfd_anneal=0.6, dqfd_lambda_floor=0.3,
                                     epsilon_start=0.2, epsilon_decay_steps=5_000, select_bot=True, ckpt_after_pretrain=True,
                                     online_dagger=True, p_bot=0.3, bot_noise0=0.3, act_tau=0.3, soft_target=True),
                                'lomaq_flank_bot_ks + Boltzmann tau=0.3 (play, selection, export) + expected-SARSA target'),
    # (b) teacher weight floor 0.3 -> 0.05, as in V33 (greedy, to isolate the anchor effect).
    'lomaq_flank_bot_ks_f05': (dict(imitate=True, dqfd_lambda=1.0, dqfd_anneal=0.6, dqfd_lambda_floor=0.05,
                                    epsilon_start=0.2, epsilon_decay_steps=5_000, select_bot=True, ckpt_after_pretrain=True,
                                    online_dagger=True, p_bot=0.3, bot_noise0=0.3),
                               'lomaq_flank_bot_ks with imitation-weight floor 0.05 instead of 0.3'),
    'lomaq_flank_bot_nozone': (dict(imitate=True, dqfd_lambda=1.0, epsilon_start=0.2, epsilon_decay_steps=5_000,
                                    select_bot=True, ckpt_after_pretrain=True, online_dagger=True, p_bot=0.3,
                                    bot_noise0=0.3, no_zones=True),
                               'lomaq_flank_bot, the network never sees the 2 zone channels'),
    'lomaq_flank_bot_noshape': (dict(imitate=True, dqfd_lambda=1.0, epsilon_start=0.2, epsilon_decay_steps=5_000,
                                     select_bot=True, ckpt_after_pretrain=True, online_dagger=True, p_bot=0.3,
                                     bot_noise0=0.3, approach_coef=0.0),
                                'lomaq_flank_bot without the potential-based approach shaping'),
    'lomaq_bcinit': (dict(imitate=True, dqfd_lambda=0.0, epsilon_start=0.2, epsilon_decay_steps=5_000, select_bot=True),
                     'final + bot imitation (demos + 2 DAgger rounds) as initialisation, then plain Q-learning'),
    'lomaq_bot':    (dict(p_bot=0.25, select_bot=True),
                     'final + global-state bot in 25% of league games (noise staircase) + bot as selection judge'),
}


def make_config(variant='final', smoke=False, **overrides):
    cfg = copy.deepcopy(BASE_CFG)
    cfg.update(copy.deepcopy(VARIANTS[variant][0]))
    cfg.update(overrides)
    if smoke:
        cfg.update(replay_size=600, warmup=100, epsilon_decay_steps=500, league_warmup_min=0.02,
                   snapshot_every=100, select_reserve_s=10, val_episodes=1,
                   easy_select_reserve_s=10, easy_val_episodes=1, n_envs=min(cfg['n_envs'], 2),
                   bc_seconds=dict(easy=8, hard=8), bc_episodes=2, bc_epochs=1, dagger_episodes=2, dagger_epochs=1)
    cfg['variant'] = variant
    return cfg


# ------------------------------------------------------------------------------------------------------------------
# Environment workers (one process per environment; CPU only)
# ------------------------------------------------------------------------------------------------------------------
def _u8(a):
    return np.rint(a * 100.0).astype(np.uint8)


def _env_worker(conn, setting, seed, cfg):
    """Protocol: receive (red actions, blue actions); send (transition, episode stats or None, next state).
    The environment resets itself at the end of an episode."""
    env = bz.parallel_env(setting, max_cycles=cfg['max_cycles'], seed=seed, **cfg['reward_args'])
    R, B = team_names(env, 'red'), team_names(env, 'blue')
    K = cfg['lomaq_K'] if cfg['learner'] == 'lomaq' else 0
    S = LEARNERS[cfg['learner']].needs_state          # global map, training-time only (CTDE)
    gstate = lambda: env.state().astype(np.uint8) if S else None   # binary map, exact in uint8

    def state(obs):
        live = set(env.agents)
        x, m = stack_obs(obs, R, live); xb, mb = stack_obs(obs, B, live)
        return x, m, xb, mb, (red_neighbors(env, R, K) if K else None), gstate()

    bot = teacher = None
    if cfg.get('online_dagger'):
        from .strong_bot import FocusFireBot
        teacher = FocusFireBot().attach(env, 'red', seed=seed + 1)
    x, m, xb, mb, nb, gs = state(env.reset(seed=seed)[0])
    conn.send((_u8(x), m, _u8(xb), mb, nb, gs))
    while True:
        cmd = conn.recv()
        if cmd is None:
            break
        act, ab = cmd
        lab = teacher.act(x).astype(np.int8) if teacher is not None else None   # before the step: same state as x
        if isinstance(ab, tuple):                     # ('bot', noise): the global-state bot plays blue
            if bot is None:
                from .strong_bot import FocusFireBot
                bot = FocusFireBot().attach(env, 'blue', seed=seed)
            bot.noise = ab[1]
            ab = bot.act(xb)
        actions = {n: int(a) for n, a, on in zip(R, act, m) if on}
        actions.update({n: int(a) for n, a, on in zip(B, ab, mb) if on})
        nxt, rewards, terms, truncs, _ = env.step(actions)
        nb2 = red_neighbors(env, R, K) if K else None
        gs2 = gstate()
        r = np.array([rewards.get(n, 0.) for n in R], np.float32) * m
        m2 = np.array([float(n in nxt and not terms.get(n, False)) for n in R], np.float32) * m
        x2 = np.zeros_like(x)
        for i, n in enumerate(R):
            if m2[i]:
                x2[i] = nxt[n]
        if cfg['approach_coef']:   # potential-based shaping, phi = number of visible enemies (Ng et al., 1999)
            r = r + cfg['approach_coef'] * (cfg['gamma'] * x2[..., 3].sum((1, 2)) - x[..., 3].sum((1, 2))) * m
        finished = not env.agents
        truncated = finished and any(truncs.values())          # time limit: bootstrap, not terminal
        stats = env.get_stats() if finished else None
        tr = (_u8(x2), r, m2, float(finished and not truncated), nb2, gs2, lab)
        if finished:
            nxt, _ = env.reset()
        x, m, xb, mb, nb, gs = state(nxt)
        conn.send((tr, stats, (_u8(x), m, _u8(xb), mb, nb, gs)))
    env.close()


@torch.no_grad()
def act_epsilon_greedy(qnet, xt, eps, mask=True, tau=0.0):
    """Greedy (or Boltzmann softmax(Q/tau) if tau>0) with probability 1-eps, else a uniformly random VALID action."""
    with autocast():
        q = qnet(xt)
    a = torch.distributions.Categorical(logits=q.float() / tau).sample() if tau > 0 else q.argmax(-1)
    explore = torch.rand(len(xt), device=DEVICE) < eps
    if bool(explore.any()):
        scores = torch.rand(len(xt), bz.N_ACTIONS, device=DEVICE)
        if mask:
            scores = scores.masked_fill(~valid_actions(xt), -1.0)
        a = torch.where(explore, scores.argmax(-1), a)
    return a.cpu().numpy()


# ------------------------------------------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------------------------------------------
def train_one_setting(setting, seed, budget_seconds, cfg=None, out_dir=None, verbose=True):
    """Returns (model, history, episodes, info). `model` is the exported network (AgentQ or EnsembleQ)."""
    cfg = cfg or make_config('final')
    seed_everything(seed)
    from . import heuristics; heuristics.ACT_TAU = cfg.get('act_tau', 0.0)
    learner = make_learner(cfg['learner'], cfg)
    online = learner.online
    K = cfg['lomaq_K'] if learner.needs_neighbors else 0
    N = 81
    buffer = ReplayBuffer(cfg['replay_size'], N, K, STATE_SHAPE if learner.needs_state else None)
    league = League(cfg, seed)
    hard = setting == 'hard'
    select = cfg['select']
    start = time.monotonic(); deadline = start + budget_seconds
    reserve = (cfg['select_reserve_s'] if hard else cfg['easy_select_reserve_s']) if select else 0
    train_end = deadline - reserve - 1.0
    marks = [start + f * (train_end - start) for f in cfg['hard_checkpoints' if hard else 'easy_checkpoints']] \
        if select else []
    demo, ckpts, dag_rng = None, {}, np.random.default_rng(seed + 31)
    if cfg['imitate']:                     # inside the budget: the clock started above
        from .imitation import pretrain
        demo = DemoBuffer(*pretrain(online, setting, seed, cfg, start + cfg['bc_seconds'][setting], verbose),
                          cap=cfg['demo_cap'])
        learner.sync_target()
        if select and cfg.get('ckpt_after_pretrain'):
            ckpts['imitation'] = copy.deepcopy(online).eval()
    n_env = cfg['n_envs']
    ctx = mp.get_context('fork' if sys.platform.startswith('linux') else 'spawn')
    pipes, procs = [], []
    for i in range(n_env):
        a, b = ctx.Pipe()
        p = ctx.Process(target=_env_worker, args=(b, setting, seed + 7919 * i, cfg), daemon=True)
        p.start(); pipes.append(a); procs.append(p)
    state = [c.recv() for c in pipes]
    opp = [('random', league.random)] * n_env
    history, episodes, losses = [], [], []
    env_steps = updates = 0; ep_ret = [0.0] * n_env
    lam, n_imit, n_kept = cfg['dqfd_lambda'], 0, 0
    # EMA of the online weights (Polyak-Ruppert averaging; Nikishin et al. 2018 for DQN). Acting/exploration and
    # league snapshots use the online net; checkpoints, selection and export use the average.
    ema = copy.deepcopy(online).eval() if cfg['ema_decay'] > 0 else None
    ema_p, on_p = (list(ema.parameters()), list(online.parameters())) if ema is not None else (None, None)
    export_net = lambda: ema if ema is not None else online
    tag = cfg['learner'].upper()
    try:
        while time.monotonic() < train_end:
            eps = cfg['epsilon_end'] + (cfg['epsilon_start'] - cfg['epsilon_end']) * \
                max(0., 1. - env_steps / cfg['epsilon_decay_steps'])
            X = torch.as_tensor(np.stack([s[0] for s in state]), device=DEVICE).float().div_(100.0)
            acts = act_epsilon_greedy(online, X.flatten(0, 1), eps, cfg['mask'], cfg['act_tau']).reshape(n_env, N)
            for i, c in enumerate(pipes):
                c.send((acts[i], opp[i][1].act(state[i][2].astype(np.float32) / 100.0)))
            due = (env_steps // cfg['train_every'] - updates) if buffer.size >= cfg['warmup'] else 0
            if due > 0 and cfg['lr_final_frac'] < 1.0:   # linear decay in wall-clock progress (budget is time)
                frac = min(1.0, (time.monotonic() - start) / max(1e-6, train_end - start))
                learner.set_lr(cfg['lr'] * (1.0 - (1.0 - cfg['lr_final_frac']) * frac))
            for _ in range(max(0, due)):
                losses.append(learner.update(buffer.sample(cfg['batch_size'])))
                updates += 1
                if cfg['tau'] > 0:
                    learner.soft_update(cfg['tau'])
                elif updates % cfg['target_every'] == 0:
                    learner.sync_target()
                lam = cfg['dqfd_lambda']
                if cfg['dqfd_anneal'] > 0:
                    prog = (time.monotonic() - start) / max(1e-6, train_end - start)
                    lam *= max(cfg['dqfd_lambda_floor'], 1.0 - prog / cfg['dqfd_anneal'])
                if demo is not None and lam > 0 and updates % cfg['dqfd_every'] == 0:
                    dx, da = demo.sample(cfg['dqfd_batch'])
                    with autocast():
                        q = online(dx)
                        if cfg['qfilter']:
                            with torch.no_grad():
                                qt = learner.target(dx).float()
                                keep = qt.gather(1, da[:, None]).squeeze(1) >= qt.max(1).values - cfg['qfilter_slack']
                            q, da = q[keep], da[keep]
                        jl = lam * margin_loss(q, da) if len(da) else None
                    if jl is not None:
                        learner._step(jl)
                        n_imit += 1; n_kept += len(da)
                if ema is not None:
                    with torch.no_grad():
                        torch._foreach_mul_(ema_p, cfg['ema_decay'])
                        torch._foreach_add_(ema_p, on_p, alpha=1.0 - cfg['ema_decay'])
            for i, c in enumerate(pipes):
                (x2, r, m2, done, nb2, gs2, lab), stats, new = c.recv()
                x, m, _, _, nb, gs = state[i]
                if lab is not None and demo is not None and lam > 0:
                    k = np.flatnonzero((m > 0) & (dag_rng.random(len(m)) < cfg['dagger_keep']))
                    if len(k):
                        demo.add(x[k], lab[k])
                buffer.add(x, acts[i], r, m, x2, m2, done, nb, nb2, gs, gs2)
                env_steps += 1; ep_ret[i] += float(r.sum())
                if stats is not None:
                    stats.update(ret=ep_ret[i], opp=opp[i][0], minutes=(time.monotonic() - start) / 60, env=i)
                    episodes.append(stats); ep_ret[i] = 0.0
                    league.update(opp[i][0], 1.0 if stats['winner'] == 'red' else
                                  (0.5 if stats['winner'] == 'draw' else 0.0))
                    opp[i] = league.sample(online, (time.monotonic() - start) / 60)
                    if len(episodes) % cfg['log_every_eps'] == 0:
                        recent = episodes[-cfg['log_every_eps']:]
                        h = dict(env_steps=env_steps, minutes=(time.monotonic() - start) / 60,
                                 episodes=len(episodes), epsilon=eps, updates=updates,
                                 loss=float(np.mean(losses[-200:])) if losses else float('nan'),
                                 win=float(np.mean([e['winner'] == 'red' for e in recent])),
                                 death_pct=float(np.mean([100 * e['red_deaths'] / e['n_red'] for e in recent])),
                                 kill_pct=float(np.mean([100 * e['red_kills'] / e['n_blue'] for e in recent])),
                                 bot_noise=league.bot_noise, demo_size=len(demo) if demo is not None else 0,
                                 dqfd_lambda=lam, qfilter_keep=n_kept / max(1, n_imit * cfg['dqfd_batch']))
                        history.append(h)
                        if verbose:
                            print(f"[{tag} {setting}] {h['minutes']:5.1f} min | steps={env_steps} eps={eps:.3f} "
                                  f"updates={updates} win={h['win']:.2f} kill={h['kill_pct']:.1f}% "
                                  f"death={h['death_pct']:.1f}% loss={h['loss']:.4f}"
                                  + (f" bot_noise={league.bot_noise:.2f}" if league.p_bot else ''), flush=True)
                if env_steps % cfg['snapshot_every'] == 0:
                    league.add_snapshot(online)
                state[i] = new
            if marks and time.monotonic() >= marks[0]:
                marks.pop(0); ckpts[f'{(time.monotonic() - start) / 60:.1f}min'] = copy.deepcopy(export_net()).eval()
    finally:
        for c in pipes:
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in procs:
            p.join(timeout=10)
    if verbose:
        print(f'{tag} {setting}: {time.monotonic() - start:.1f} s, steps {env_steps}, updates {updates}, '
              f'episodes {len(episodes)}')
    model, info = export_net(), dict(selected='final', variant=cfg.get('variant'))
    if select:
        ckpts[f'{(time.monotonic() - start) / 60:.1f}min(final)'] = export_net().eval()
        scfg = cfg if hard else dict(cfg, val_episodes=cfg['easy_val_episodes'])
        best, table = select_checkpoint(ckpts, setting, deadline - 1.0, scfg)
        model, info = ckpts[best], dict(selected=best, table=table, variant=cfg.get('variant'))
        if cfg['ensemble']:
            ens, members = make_ensemble(ckpts, table, cfg['ensemble_k'])
            if ens is not None:
                model, info['selected'], info['members'] = ens, 'ensemble', members
        if out_dir:
            ck_dir = os.path.join(out_dir, f'{setting}_checkpoints')
            os.makedirs(ck_dir, exist_ok=True)
            for k, q in ckpts.items():
                torch.save(q.state_dict(), os.path.join(ck_dir, k.replace('(final)', '_final') + '_state.pt'))
        if verbose:
            print(f'{setting} selected: {info["selected"]} {info.get("members", "")}')
    info.update(train_seconds=time.monotonic() - start, env_steps=env_steps, updates=updates)
    return model.eval(), history, episodes, info
