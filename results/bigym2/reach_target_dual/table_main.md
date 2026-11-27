# Phase 2: ReachTargetDualG1 (White-Box PPO + Indago Search) Summary

- Selected PPO checkpoint: `ppo_reach_1806336.zip` (1806336 steps)
- Oracle failure rate: Envelope `22.8%` (114/500), ID `0.0%`

## Envelope (6D, 20 seeds x 10 = 200 configs/method)

| Technique | Fail/200 | Fail % | Fell/200 | Pred Mean | Overopt Gap | In Div (k=5) Cov/Ent | Out Div (k=5) Cov/Ent | Search ms/cfg | p vs sampling | A12 vs sampling |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `random` | 54 | 27.0% | 0 | — | — | 0.80 / 0.79 | 0.80 / 0.84 | 0.01 | 0.0000 | 0.000 |
| `sampling` | 192 | 96.0% | 0 | 0.944 | -0.016 | 0.60 / 0.46 | 0.60 / 0.47 | 0.19 | — | — |
| `sampling_10k` | 200 | 100.0% | 0 | 0.966 | -0.034 | 0.40 / 0.37 | 0.40 / 0.37 | 1.69 | 0.0044 | 0.675 |
| `hc_random_fail` | 200 | 100.0% | 0 | 0.987 | -0.013 | 0.20 / 0.00 | 0.20 / 0.00 | 3.97 | 0.0044 | 0.675 |
| `hc_saliency_rnd` | 99 | 49.5% | 0 | 0.597 | +0.102 | 1.00 / 0.92 | 1.00 / 0.89 | 105.37 | 0.0000 | 0.000 |
| `hc_saliency_fail` | 88 | 44.0% | 0 | 0.583 | +0.143 | 1.00 / 0.91 | 1.00 / 0.91 | 105.15 | 0.0000 | 0.000 |
| `ga_saliency_rnd` | 200 | 100.0% | 0 | 0.980 | -0.020 | 0.40 / 0.20 | 0.40 / 0.19 | 89.51 | 0.0044 | 0.675 |
| `ga_saliency_fail` | 200 | 100.0% | 0 | 0.984 | -0.016 | 0.20 / 0.00 | 0.20 / 0.00 | 89.24 | 0.0044 | 0.675 |
| `hc_safety_archive_fail` | 120 | 60.0% | 0 | 0.544 | -0.056 | 1.00 / 0.91 | 1.00 / 0.86 | 142.63 | 0.0000 | 0.005 |
