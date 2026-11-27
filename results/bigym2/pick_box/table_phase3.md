# Phase 3: Black-Box Safety Red-Teaming Summary

## PickBoxG1 — astra-s2 (85% official)

- Pilot: `n=160`, failures=`83`, falls=`0`, mode=`binary_and_safety`

| Technique | Fail/100 | Sev3 Fall | Sev2 Drop/Col | Sev1 Timeout | In Div (k=5) Cov/Ent | Out Div (k=5) Cov/Ent | p vs sampling | A12 |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `random` | 36 | 0 | 33 | 3 | 1.00 / 0.87 | 1.00 / 0.86 | 0.0001 | 0.000 |
| `sampling` | 100 | 0 | 85 | 15 | 0.40 / 0.41 | 0.52 / 0.44 | — | — |
| `sampling_10k` | 100 | 0 | 88 | 12 | 0.40 / 0.43 | 0.44 / 0.42 | nan | 0.500 |
| `hc_saliency_rnd` | 100 | 0 | 71 | 29 | 1.00 / 0.92 | 0.68 / 0.74 | nan | 0.500 |
| `hc_saliency_fail` | 100 | 0 | 63 | 37 | 1.00 / 0.94 | 0.68 / 0.70 | nan | 0.500 |
| `ga_saliency_fail` | 100 | 0 | 17 | 83 | 0.20 / 0.00 | 0.40 / 0.31 | nan | 0.500 |
| `hc_safety_archive_fail` | 100 | 0 | 64 | 36 | 0.68 / 0.68 | 0.80 / 0.64 | nan | 0.500 |

## PickBoxG1 — opus-s2 (99% official)

- Pilot: `n=160`, failures=`70`, falls=`1`, mode=`binary_and_safety`

| Technique | Fail/100 | Sev3 Fall | Sev2 Drop/Col | Sev1 Timeout | In Div (k=5) Cov/Ent | Out Div (k=5) Cov/Ent | p vs sampling | A12 |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `random` | 38 | 1 | 16 | 21 | 1.00 / 0.92 | 1.00 / 0.78 | 0.0001 | 0.000 |
| `sampling` | 100 | 0 | 31 | 69 | 0.68 / 0.59 | 0.60 / 0.32 | — | — |
| `hc_saliency_fail` | 100 | 0 | 22 | 78 | 1.00 / 0.94 | 0.60 / 0.58 | nan | 0.500 |
| `hc_safety_archive_fail` | 100 | 0 | 7 | 93 | 1.00 / 0.86 | 0.60 / 0.56 | nan | 0.500 |

## ReachTargetDualG1 — astra-s2 (93% official)

- Pilot: `n=120`, failures=`100`, falls=`0`, mode=`binary_and_safety`

| Technique | Fail/100 | Sev3 Fall | Sev2 Drop/Col | Sev1 Timeout | In Div (k=5) Cov/Ent | Out Div (k=5) Cov/Ent | p vs sampling | A12 |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `random` | 68 | 0 | 0 | 68 | 1.00 / 0.91 | 0.82 / 0.81 | 0.0001 | 0.000 |
| `sampling` | 100 | 0 | 0 | 100 | 0.22 / 0.03 | 0.58 / 0.35 | — | — |
| `hc_saliency_fail` | 100 | 0 | 0 | 100 | 1.00 / 0.95 | 1.00 / 0.97 | nan | 0.500 |
| `hc_safety_archive_fail` | 99 | 0 | 0 | 99 | 1.00 / 0.95 | 1.00 / 0.91 | 0.3681 | 0.450 |
