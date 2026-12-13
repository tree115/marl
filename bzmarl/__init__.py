"""bzmarl - value-based MARL for MAgent2 Battle-Zones (Subtask A), as reusable modules.

Modules
  common      official evaluate() (verbatim), Policy API, S_B score
  nets        AgentQ (dueling + action mask), EnsembleQ, TorchScript export
  heuristics  scripted opponents, greedy wrapper for Q-networks
  learners    IQL / VDN / LOMAQ behind one interface (make_learner)
  league      training opponents (random / fixed league / PFSP)
  selection   checkpoint selection on validation seeds + ensemble
  train       training loop + VARIANTS (the ablation steps of the report)
  agent       load_agent(): any policy file -> object with .act(obs)
"""
__version__ = '1.0.0'
