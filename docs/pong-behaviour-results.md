# Cross-target Pong study: audited results

Prepared by **陈博文 2260031814**. 2026-12-06.

### 6.1 Complete-match outcomes

All 4,500 planned learned-policy games naturally completed. There were zero timeouts, zero ambiguous scoring events and zero left-side serve penalties. Right-side serve penalties (`serve_penalties_right`, incurred by the frozen right-side target policy `first_0`) vary by target and arm: 151–248 per 300 games on target 1 (0.50–0.83/game), 1,892–2,169 on target 2 (6.31–7.23/game), and 1,620–1,762 on target 3 (5.40–5.87/game), with target 2's highest-win-rate `random` arm recording the fewest right-side penalties (1,892 vs. 2,072–2,169). Under PettingZoo `pong_v3` / Multi-Agent ALE `Pong.cpp` (verified in upstream `miae01_dqn/pong_arena.py`), a serve timeout issues a one-sided `-1` reward to the serving player and `0` to the opponent without changing either scoreboard score (`RAM[13]` / `RAM[14]`). Across all 4,500 games, scoreboard totals equal ordinary-point totals (149,841), so the 21-point match outcomes and reported win rates already depend solely on ordinary points—neither absolute win rates nor relative arm contrasts are inflated by right-side serve penalties. Consistent with this, `mean_ordinary_point_difference` is strongly positive across all 15 learned-policy cells (+6.81 to +9.00 ordinary points/game; unchanged student +6.71, +6.95 and +7.87). Each cell below aggregates three method seeds on the same 100 families; brackets are 95% crossed-bootstrap intervals. All nine main-arm win-rate lower bounds exceed 50%, meeting the predefined criterion for beating each fixed target.

| Training / comparison | Target 1 | Target 2 | Target 3 |
|---|---:|---:|---:|
| Ordinary | 87.3% [81.3, 92.7] | 88.0% [81.0, 94.0] | 96.7% [93.3, 99.0] |
| Random-assisted | 87.7% [81.3, 93.3] | 96.0% [91.0, 99.7] | 97.0% [93.0, 100.0] |
| Indago-assisted | 90.7% [85.3, 95.3] | 88.7% [83.0, 93.7] | 97.7% [94.0, 100.0] |
| Ordinary, random-matched cost | 87.3% [77.7, 96.0] | 86.3% [79.0, 93.0] | 94.7% [89.7, 98.3] |
| Ordinary, Indago-matched cost | 89.3% [83.3, 94.3] | 87.7% [81.3, 93.3] | 96.0% [91.3, 99.0] |

The unchanged student wins 88/100 games against each target on these same families. The rule teacher wins 80/100, 94/100 and 91/100 against targets 1, 2 and 3 respectively. Thus a successful challenger already transfers across the targets before the new search or adaptation. For target 3, ordinary, random-assisted and Indago-assisted learning improve on the unchanged student's win rate by 8.7, 9.0 and 9.7 percentage points, with supplementary paired intervals [1.7, 16.0], [2.0, 16.3] and [3.0, 17.0]. This supports adaptation on that target, rather than an exclusive benefit of Indago.

![Figure 4. Complete-match win rates across fixed targets. Error bars resample method seeds and common opening families. The dashed line marks the unchanged student's 88% rate.](https://github.com/benyinshisan/MIAE01E1-1/raw/ab0e2259fab8fcbbcbf13a950d186ac43cf461a3/docs/report-figures/cross-target-wins.png)

### 6.2 Equal-total-cost comparison

The following differences are percentage points. Ordinary controls receive the same actual frame budget as the corresponding assisted training plus full standalone search. Boundary overshoot is at most three frames.

| Assisted minus equal-cost ordinary | Target 1 | Target 2 | Target 3 |
|---|---:|---:|---:|
| Random-assisted | +0.3 [-10.0, 11.0] | +9.7 [3.0, 16.7] | +2.3 [-2.3, 7.0] |
| Indago-assisted | +1.3 [-6.7, 9.3] | +1.0 [-7.7, 9.7] | +1.7 [-3.0, 7.7] |

No Indago-assisted contrast against equal-cost ordinary learning excludes zero. Random assistance on target 2 gives +9.7 points [3.0, 16.7], an exploratory target-specific result. These intervals are unadjusted for the set of comparisons, and only three method seeds were run. The experiment establishes executable winning policies across the fixed targets, while an overall efficiency advantage for the Indago-style method is not established.

### 6.3 Local discovery and search concentration

Each cell below includes 192 matched confirmations (three method seeds × 64 families). Beneficial means the intervention changes a loss to a win; harmful means the reverse. These are local next-point effects, not match wins.

| Target | Random beneficial / harmful | Sampling beneficial / harmful | HC beneficial / harmful |
|---|---:|---:|---:|
| 1 | 37 / 22 | 48 / 30 | 48 / 30 |
| 2 | 28 / 30 | 27 / 43 | 27 / 43 |
| 3 | 33 / 22 | 30 / 28 | 30 / 28 |

Sampling and HC select exactly the same macro in 574/576 paired candidate decisions, and their aggregate beneficial/harmful counts coincide. The space has only 31 parameterized legal macros (27 distinct action sequences, due to 4 cross-kind overlaps between `alternating` and `blocked`), so Sampling evaluates the entire space. HC therefore has little opportunity to improve the surrogate optimum. Guided selections use only 1-5 distinct macros per run, compared with 25-28 for random selection. This concentration and the weak gain on targets 2 and 3 motivate diversity-aware or uncertainty-aware discovery in a larger action space. They do not establish that such an extension would improve performance.

At the common actual-frame cutoff within each run, beneficial discoveries total random/guided 37/48 for target 1, 28/26 for target 2, and 32/30 for target 3. Full per-run costs, query counts, Brier diagnostics, high-prediction errors and cumulative discovery curves are archived. The physical search costs 2,319,652 frames; actual training costs 29,013,570, learned-policy evaluation 47,390,644, reference-policy evaluation 6,397,233, and sealed-opening preparation 4,800. The formal study and reference evaluations together use 85,125,899 actual frames. The seed-1 pilot, causal study and legacy single-player study are separate budget lines.

![Figure 5. Cumulative beneficial discoveries against actual standalone search cost. Each thin line is a method seed; shared cold-start and fork preparation are charged before confirmation.](https://github.com/benyinshisan/MIAE01E1-1/raw/ab0e2259fab8fcbbcbf13a950d186ac43cf461a3/docs/report-figures/search-cost-curves.png)

The option learner's recorded training scores appear in the evidence figures. They sample every tenth training episode with exploration enabled, including a budget-ended episode when present; they are descriptive training records, not a checkpoint-selection criterion.

### 6.4 Legacy single-player opening search

Using the original 2.5M laptop checkpoint with epsilon zero, a separate bounded study collects 100 unique development openings and a 200-opening holdout pool. All prefixes preserve score 0:0. Random and surrogate ranking each choose 64 cases before their outcomes are evaluated. The development set has no negative full-game score (range +2 to +21), and both selected sets contain zero negative scores. Five representative replays match exactly. The study consumes 2,053,772 frames including preparation and replays. With one-class development labels and no failed holdout cases, failure-ranking value and cross-seed failure transfer remain untested in this legacy protocol. The complete negative result is archived under Issue #25 rather than replaced by dual-player point-loss labels.


The archived Parking per-seed counts were separately checked by `scripts/audit_parking_summary.py`: all six aggregate totals, means and sample standard deviations match. This arithmetic check does not re-execute the original Parking environment or its clustering inputs.
