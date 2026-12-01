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
- Winner score: 0.774 ± 0.007 (rmse in user semantics — minimize; median of 3 repeats)
- Winner params: `alpha=0.1`

### Honest score estimates (median of 3 repeats)

- Hold-out score: **0.781** — honest out-of-sample estimate on the reserved outer hold-out
- BBC score: **0.776** — bias-corrected (BBC-CV) estimate of the selection procedure
- OOF score: **0.768 ± 0.010** — pooled out-of-fold predictions (optimistic, not independent)
- Reference — winner (selection) score: 0.774 ± 0.007 (optimistic)

## Leaderboard

| Rank | Algorithm | Score | Trials | Phase |
|-----:|:----------|------:|-------:|:------|
| 1 | Ridge | 0.774 | 10 | search |
| 2 | XGBoost | 0.831 | 10 | refine |
| 3 | Random Forest | 0.842 | 10 | search |

## Sanity Gate

Circuit values are aggregated over the repeated splits: the diversity/unique ratios and the generalization gap are medians of the per-repeat values. A spread is shown when the audit recorded one.
The winner's `RMSE_oof` is aggregated over the repeats; its spread is shown where recorded.

### Phase gate

- Pool: Ridge
- Winner RMSE_oof: **0.080 ± 0.010**
- Fallback used: no
- Overhead: 0.50s

| Candidate | Valid | Diversity ratio | Unique ratio | Dead features | Generalization gap | Reasons |
|:----------|:------|----------------:|------------:|--------------:|-------------------:|:--------|
| Ridge | yes | 0.900 ± 0.020 | 0.950 ± 0.000 | 0 | 2.500 ± 0.400 | — |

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
{
  "general": {
    "split_aggregation": "median"
  }
}
```

</details>
