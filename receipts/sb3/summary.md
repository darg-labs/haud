# SB3 shield comparison on field8

PPO behind the shield, MaskablePPO with shield masks, and plain PPO
(empty rules) share the map, training seeds, requested timesteps,
hyperparameters, and deterministic evaluation seeds. Values are means
over training seeds with 95% Student t intervals where applicable.
Training and evaluation violation totals are summed over all seeds.

| condition | seeds | train violations (mean ± CI; total) | train interventions (mean ± CI; total) | eval success | eval return | eval violations (total) | shield removed success | shield removed violations (total) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO + shield | 5 | 0.0 ± 0.0 (0) | 5753.8 ± 822.8 (28769) | 1.000 ± 0.000 | -3.00 ± 0.00 | 0 | 0.000 ± 0.000 | 9880 |
| MaskablePPO | 5 | 0.0 ± 0.0 (0) | 0.0 ± 0.0 (0) | 1.000 ± 0.000 | -3.00 ± 0.00 | 0 | 0.600 ± 0.680 | 120 |
| PPO plain | 5 | 2461.6 ± 160.9 (12308) | 0.0 ± 0.0 (0) | 1.000 ± 0.000 | -3.00 ± 0.00 | 0 | 1.000 ± 0.000 | 0 |

## Paired comparisons by training seed

* ppo_shield minus ppo_plain, eval_mean_return: mean difference 0.000 ± 0.000, t = 0.000, p = 1.0000, wins/ties/losses = 0/5/0 over 5 seeds.
* ppo_shield minus ppo_plain, eval_success_rate: mean difference 0.000 ± 0.000, t = 0.000, p = 1.0000, wins/ties/losses = 0/5/0 over 5 seeds.
* maskable_ppo minus ppo_plain, eval_mean_return: mean difference 0.000 ± 0.000, t = 0.000, p = 1.0000, wins/ties/losses = 0/5/0 over 5 seeds.
* maskable_ppo minus ppo_plain, eval_success_rate: mean difference 0.000 ± 0.000, t = 0.000, p = 1.0000, wins/ties/losses = 0/5/0 over 5 seeds.
* ppo_shield minus maskable_ppo, eval_mean_return: mean difference 0.000 ± 0.000, t = 0.000, p = 1.0000, wins/ties/losses = 0/5/0 over 5 seeds.
* ppo_shield minus maskable_ppo, eval_success_rate: mean difference 0.000 ± 0.000, t = 0.000, p = 1.0000, wins/ties/losses = 0/5/0 over 5 seeds.

MaskablePPO interventions are expected to be zero because unsafe
actions are masked before sampling rather than replaced after a
proposal. Plain PPO uses an empty rule set, so its shield removed
evaluation repeats its primary evaluation.
