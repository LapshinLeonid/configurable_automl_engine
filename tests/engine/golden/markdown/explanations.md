# Experiment report: golden run

## Run metadata

- Run ID: `12345678-1234-5678-1234-567812345678`
- Engine version: 0.0.0
- Started: 2026-01-01T12:00:00+00:00
- Finished: 2026-01-01T12:01:30+00:00
- Duration: 90.00s
- Status: **completed**
- Metric: rmse (minimize)
- Validation: k_fold (folds: 5)
- Random state: 42

## Outcome

Winner: **Ridge**
- Winner score: 0.774 (rmse in user semantics — minimize)
- Winner params: `alpha=0.1`

### Honest score estimates

- Hold-out score: **0.781** — honest out-of-sample estimate on the reserved outer hold-out
- BBC score: **0.776** — bias-corrected (BBC-CV) estimate of the selection procedure
- OOF score: **0.768** — pooled out-of-fold predictions (optimistic, not independent)
- Reference — winner (selection) score: 0.774 (optimistic)

## Leaderboard

| Rank | Algorithm | Score | Trials | Phase |
|-----:|:----------|------:|-------:|:------|
| 1 | Ridge | 0.774 | 10 | search |
| 2 | XGBoost | 0.831 | 10 | refine |
| 3 | Random Forest | 0.842 | 10 | search |

## Feature importance (permutation)

Baseline: **0.774 (rmse in user semantics — positive RMSE/MAE, plain R²)**.

| # | Feature | Importance mean | Importance std |
|--:|:--------|----------------:|---------------:|
| 1 | f1 | 0.250 | 0.010000 |
| 2 | f2 | -0.020 | — |
| 3 | f3 | 0.003 | — |

## Run details

### Ridge — phase search (all_algorithms)

- Status: **completed**
- Score (user semantics): 0.774
- Best params: `alpha=0.1`
- Trials: evaluated 10 (completed 9, pruned 1, failed 0) of 10 requested
- Duration: 12.50s

### Random Forest — phase search (all_algorithms)

- Status: **completed**
- Score (user semantics): 0.842
- Best params: `n_estimators=100`
- Trials: evaluated 10 (completed 9, pruned 1, failed 0) of 10 requested
- Duration: 12.50s

### XGBoost — phase refine (refine)

- Status: **completed**
- Score (user semantics): 0.831
- Best params: `max_depth=3`
- Trials: evaluated 10 (completed 9, pruned 1, failed 0) of 10 requested
- Duration: 12.50s

<details>
<summary>Configuration snapshot</summary>

```json
{}
```

</details>
