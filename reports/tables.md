# Report tables, rebuilt from results/ by scripts/make_tables.py

Head-to-head rows available: 136 matches in results/eval/eval_rows.jsonl.

## tab:subA: Subtask A (official evaluate()), mean ± std over the 3 runs

| Family | Row | Opponent | Win % | Draw % | Kill % | Death % | K/D |
|---|---|---|---|---|---|---|---|
| LOMAQ-T | easy→easy | random | 100.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | ∞ |
| LOMAQ-T | easy→easy | base | 100.0 ± 0.0 | 0.0 ± 0.0 | 99.9 ± 0.2 | 70.1 ± 6.5 | 1.43 ± 0.13 |
| LOMAQ-T | hard→hard | random | 100.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | ∞ |
| LOMAQ-T | hard→hard | base | 99.3 ± 1.2 | 0.0 ± 0.0 | 99.9 ± 0.1 | 69.0 ± 0.9 | 1.45 ± 0.02 |
| LOMAQ-T | easy→hard | random | 100.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | ∞ |
| LOMAQ-T | easy→hard | base | 78.7 ± 16.7 | 0.7 ± 1.2 | 92.6 ± 5.2 | 79.1 ± 5.7 | 1.18 ± 0.15 |
| PPO-T | easy→easy | random | 100.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | ∞ |
| PPO-T | easy→easy | base | 100.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 63.0 ± 4.6 | 1.59 ± 0.12 |
| PPO-T | hard→hard | random | 100.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | ∞ |
| PPO-T | hard→hard | base | 100.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 47.6 ± 6.3 | 2.12 ± 0.28 |
| PPO-T | easy→hard | random | 100.0 ± 0.0 | 0.0 ± 0.0 | 99.9 ± 0.1 | 0.0 ± 0.0 | ∞ |
| PPO-T | easy→hard | base | 100.0 ± 0.0 | 0.0 ± 0.0 | 99.3 ± 0.5 | 65.9 ± 4.8 | 1.51 ± 0.11 |

## tab:fair: the two families under the shared protocol (mean ± std over the 3 runs)

| Metric | LOMAQ-T | PPO-T |
|---|---|---|
| Easy env steps in 13 min (k) | 36.8 ± 1.5 | 47.9 ± 1.0 |
| Hard env steps in 42 min (k) | 126.8 ± 5.8 | 212.5 ± 0.9 |
| Win vs base hard→hard (%) | 99.3 ± 1.2 | 100.0 ± 0.0 |
| S vs base hard→hard | 0.926 ± 0.010 | 0.952 ± 0.006 |
| Win vs base easy→hard (%) | 78.7 ± 16.7 | 100.0 ± 0.0 |
| S vs base easy→hard | 0.745 ± 0.140 | 0.933 ± 0.005 |
| S vs teacher bot | 0.603 ± 0.035 | 0.917 ± 0.002 |
| S vs MAPPO-RL | 0.787 ± 0.156 | 0.868 ± 0.049 |
| S vs LOMAQ-PFSP | 0.278 ± 0.147 | 0.914 ± 0.090 |
| S vs LOMAQ-Bot | 0.740 ± 0.073 | 0.910 ± 0.015 |
| S vs base (h2h run) | 0.933 ± 0.003 | 0.950 ± 0.006 |
| S vs the other family (red) | 0.089 ± 0.017 | 0.896 ± 0.046 |
| Mean head-to-head S (5 opponents + other family) | 0.572 ± 0.065 | 0.909 ± 0.010 |

Per-run mean head-to-head S (to pick the strongest run of each family): lomaqt_s1: 0.572, lomaqt_s2: 0.506, lomaqt_s3: 0.636, ppot_s1: 0.899, ppot_s2: 0.911, ppot_s3: 0.918

## tab:abl and tab:easy: ablations on the submitted notebooks, seed (321, 457)

| Variant | Family | hard→hard win % | hard→hard S | easy→hard win % | easy→easy win % | hard steps |
|---|---|---|---|---|---|---|
| Submitted (full) | LOMAQ-T | 100 | 0.93 | 60 | 100 | 131840 |
| Submitted (full) | PPO-T | 100 | 0.95 | 100 | 100 | 213020 |
| No online labels | LOMAQ-T | 0 | 0.00 | 0 | 0 | 158546 |
| No online labels | PPO-T | 98 | 0.90 | 56 | 100 | 213020 |
| No RL (BC + DAgger only) | LOMAQ-T | 2 | 0.09 | 0 | 0 | 32 |
| No RL (BC + DAgger only) | PPO-T | 88 | 0.83 | 88 | 95 | 32 |
| No teacher (pure RL) | LOMAQ-T | 0 | 0.00 | 0 | 0 | 156588 |
| No teacher (pure RL) | PPO-T | 100 | 0.97 | 66 | 100 | 213020 |

PPO-T variants against the head-to-head panel (S, red, 50 games): base alone no longer separates them.

| Variant | base | MAPPO-RL | LOMAQ-PFSP | LOMAQ-Bot | teacher | LOMAQ-T s1 | PPO-T s1 (full) | mean |
|---|---|---|---|---|---|---|---|---|
| full | 0.943 | 0.890 | 0.810 | 0.916 | 0.920 | 0.912 | - | 0.899 |
| no_online | 0.856 | 0.831 | 0.045 | 0.500 | 0.183 | 0.535 | 0.073 | 0.432 |
| no_rl | 0.788 | 0.088 | 0.321 | 0.059 | 0.063 | 0.054 | 0.054 | 0.204 |
| no_teacher | 0.968 | 0.598 | 0.852 | 0.246 | 0.518 | 0.606 | 0.094 | 0.555 |

tab:easy reads the easy→easy and easy→hard columns: the easy model of "No teacher" is the pure-RL easy model (13 min), the one of "Submitted" is the teacher easy model.

## tab:temp: execution temperature, seed-(321, 457) hard files, no retraining

Mean S over base, MAPPO-RL, teacher bot and the other family (each 50 games, red).

| Execution | LOMAQ-T | PPO-T |
|---|---|---|
| greedy | 0.529 | 0.931 |
| T = 0.3 | 0.625 | 0.920 |
| T = 0.5 | 0.302 | 0.900 |
| T = 0.7 | 0.098 | 0.926 |
| T = 1.0 | 0.052 | 0.893 |
| T = 1.5 | 0.038 | 0.720 |

## F6 equal-step check: PPO-T checkpoint at 147,456 hard steps vs LOMAQ-T final (120-132k steps)

| Opponent | PPO-T @147k (S, mean ± std) | PPO-T submitted | LOMAQ-T submitted |
|---|---|---|---|
| base | 0.948 ± 0.015 | 0.950 ± 0.006 | 0.933 ± 0.003 |
| mappo_rl | 0.869 ± 0.046 | 0.868 ± 0.049 | 0.787 ± 0.156 |
| lomaq_pfsp | 0.852 ± 0.204 | 0.914 ± 0.090 | 0.278 ± 0.147 |
| lomaq_bot | 0.909 ± 0.021 | 0.910 ± 0.015 | 0.740 ± 0.073 |
| teacher | 0.900 ± 0.032 | 0.917 ± 0.002 | 0.603 ± 0.035 |
| PPO-T @147k (red) vs LOMAQ-T | 0.898 ± 0.017 | | |
| LOMAQ-T (red) vs PPO-T @147k | | | 0.109 ± 0.036 |

