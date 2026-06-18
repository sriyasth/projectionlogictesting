# Projection Analysis — Upgrade Spec

## Context

This is an upgrade to an existing projection research script (`projection_analysis.ipynb` /
`projection_analysis.py`) built for a LaunchDarkly billing internship project. The original
script compared four projection heuristics on a single 14-day window (7 days training, 7 days
validation) using one CSV. This upgrade expands the analysis to be comprehensive enough to
justify a production method choice.

The original script already implements:
- Linear regression (OLS)
- Weighted moving average — linear weights
- Weighted moving average — exponential weights
- Prior-month-informed

---

## What To Add (from research review)

1. **Naive run-rate baseline** — add as a fifth method
2. **Multi-checkpoint evaluation** — simulate being at day 7, 14, 21 of a 30-day period
3. **Account shape segmentation** — break down results by stable / spiky / step-change / low-usage
4. **Multiple billing periods** — test across 5 periods not just one
5. **Edge case analysis** — explicit section on how each method behaves on flagged edge case accounts
6. **MVP thresholds** — add a section that states concrete pass/fail criteria
7. **Implementation notes** — short section on how the chosen method plugs into DB → API → chart

---

## Input Files

Place all CSVs in the `data/` folder.

### `data/multi_checkpoint.csv`
Full 30-day periods for checkpoint evaluation (day 7 / 14 / 21 simulation).
```
recorded_date   DATE
account_id      STRING
daily_sc        FLOAT
period          STRING    — jun_2024 | aug_2024 | oct_2024 | feb_2025 | may_2025
```

### `data/multi_period.csv`
Current + prior month data for all 5 periods. Used for prior-month heuristic and
standard training/validation split.
```
recorded_date   DATE
account_id      STRING
daily_sc        FLOAT
period          STRING    — jun_2024 | aug_2024 | oct_2024 | feb_2025 | may_2025
role            STRING    — current | prior_month
```

### `data/account_shapes.csv`
Account shape labels per period. Join to other results on (account_id, period).
```
account_id          STRING
period              STRING
mean_daily          FLOAT
stddev_daily        FLOAT
cv                  FLOAT     — coefficient of variation
max_day_delta_ratio FLOAT
days_present        INT
account_shape       STRING    — stable | spiky | step_change | low_usage
```

### `data/edge_cases.csv`
Accounts flagged with specific edge case types per period.
```
account_id      STRING
period          STRING
days_with_data  INT
total_sc        FLOAT
avg_daily_sc    FLOAT
max_daily_sc    FLOAT
edge_case_type  STRING    — zero_usage | insufficient_data | near_zero | new_account_no_prior
```

---

## Method Definitions

### Existing (keep exactly as-is)
1. `linear_regression` — OLS on cumulative totals vs. day index
2. `wma_linear` — weighted moving average, linear weights, window=5
3. `wma_exp` — weighted moving average, exponential weights, window=5
4. `prior_month` — scale prior period final total by current/prior cumulative ratio at day d

### New: Naive Run-Rate
- `naive_run_rate`: `projected_total = (current_cumulative / elapsed_days) * period_length`
- Simplest possible baseline — straight-line extrapolation from average daily rate so far
- Same edge case rules as other methods: return `None` if elapsed days < `MIN_DATA_POINTS`
- This is the benchmark every other method should beat; if it doesn't, that's a finding

---

## Shared Rules (unchanged)
- `MIN_DATA_POINTS = 3` — return `None` if elapsed days < 3
- Projections clamped to `>= current_cumulative`
- Skip accounts where `sum(training_daily) == 0`

---

## Analysis Sections To Build

### 1. Multi-Period Baseline (existing logic, now looped across 5 periods)

For each of the 5 periods in `multi_period.csv`:
- Training = days 1–7 of current month (`role == 'current'`, day of month <= 7)
- Validation = days 8–14 (`role == 'current'`, day of month 8–14)
- Actual total = sum of days 1–14

Run all 5 methods, compute per-account metrics, aggregate by method.

Output: `outputs/account_method_metrics.csv`, `outputs/method_summary_by_period.csv`

### 2. Multi-Checkpoint Evaluation

Using `multi_checkpoint.csv` (full 30-day periods), for each period and each account:

Simulate three forecast points:
- **Day 7**: train on days 1–7, predict day 30 total
- **Day 14**: train on days 1–14, predict day 30 total
- **Day 21**: train on days 1–21, predict day 30 total

Actual = full 30-day cumulative total for that account/period.

For each checkpoint, compute per-method mean absolute % error across all accounts.

Key question to answer: **at what checkpoint does each method first reach < 20% mean
absolute error?** (Use 20% as the initial threshold — flag it as TBD pending Data Insights
sign-off.)

Output: `outputs/checkpoint_summary.csv`
```
period | checkpoint_day | method | mean_abs_pct_error | median_abs_pct_error | n_accounts
```

Chart: `charts/checkpoint_convergence.html`
- Line chart, x-axis = checkpoint day (7 / 14 / 21), y-axis = mean absolute % error
- One line per method, all periods overlaid or use a period dropdown
- Draw a horizontal dashed reference line at 20% error threshold
- Title: "Projection Accuracy by Forecast Checkpoint"

### 3. Account Shape Breakdown

Join `account_method_metrics` to `account_shapes.csv` on (account_id, period).

For each combination of (method, account_shape), compute:
- mean_abs_pct_error
- median_abs_pct_error
- n_accounts

Key questions:
- Which method wins for stable accounts?
- Which method wins for spiky accounts?
- Does any method consistently fail on step_change accounts?
- Is prior_month unreliable for any shape category?

Output: `outputs/method_summary_by_shape.csv`
```
method | account_shape | mean_abs_pct_error | median_abs_pct_error | n_accounts
```

Chart: `charts/shape_heatmap.html`
- Heatmap: rows = methods, columns = account shapes, values = mean absolute % error
- Lower = better, use a green-to-red color scale
- Title: "Mean Absolute % Error by Method and Account Shape"

### 4. Edge Case Behavior

Using `edge_cases.csv`, for each edge_case_type:
- Pull those account_ids from the metrics results
- Show how each method performed (or returned None) on them
- Summarize: what % of each edge case type produced a valid projection per method?

Output: `outputs/edge_case_summary.csv`
```
edge_case_type | method | n_accounts | n_valid_projections | pct_valid | mean_abs_pct_error
```

No chart needed — print as a formatted table in the notebook.

### 5. Method Summary + MVP Thresholds (markdown cell)

After all analysis cells, add a markdown cell with this structure:

```
## Recommendation

**Winning method overall:** [fill in]
**Winning method for stable accounts:** [fill in]
**Winning method for spiky accounts:** [fill in]

## MVP Thresholds (to confirm with Data Insights)

| Criteria | Proposed value | Status |
|---|---|---|
| Max acceptable mean abs % error by day 7 | 20% | TBD |
| Max acceptable mean abs % error by day 14 | 10% | TBD |
| Minimum data points before showing projection | 3 | TBD |
| Show confidence bands? | No for MVP | TBD |
| Projection shown for near_zero accounts? | No | TBD |

## Edge Case Behavior Summary

| Edge case | Behavior |
|---|---|
| insufficient_data (< 3 days) | No projection shown |
| zero_usage | No projection shown |
| near_zero (< 0.5 SC) | No projection shown |
| new_account_no_prior | prior_month returns None, others proceed |
| Negative projection after regression | Clamped to current cumulative |

## Implementation Notes

- Chosen method: [fill in]
- Input: daily cumulative SC from service_connections_daily, aggregated in Go query layer
- Output: ProjectedTotal (float) + ProjectedLine ([]float64, length = period_length)
- Backend: drop into usagedata/projection/ in gonfalon, call from service_connections_get.go
- Feature flag: endpoint returns normal response with no projection field when flag is off
- Frontend: ProjectedLine feeds directly into ECharts as a second series on the existing chart,
  rendered as a dashed line from day 1 through end of period
- No projection field in API response when method returns ErrInsufficientData
```

### 6. Updated Aggregate Charts (replace existing)

`charts/aggregate_error_bar.html`
- Same structure as before but now grouped by period as well
- Add a "across all periods" summary bar group as the first group
- Annotate winning method

`charts/error_distribution.html`
- Same violin/histogram but now faceted by period (use dropdown or subplots)

`charts/worst_accounts.html`, `charts/best_accounts.html`, `charts/random_sample.html`
- Same as before, now pick samples from across all periods not just one

---

## Updated Output Files

```
outputs/
├── account_method_metrics.csv      — per account, per method, per period
├── daily_predictions.csv           — per account, per method, per period, per day
├── method_summary_by_period.csv    — aggregate per method per period
├── method_summary_by_shape.csv     — aggregate per method per account shape
├── checkpoint_summary.csv          — accuracy at day 7 / 14 / 21 per method per period
└── edge_case_summary.csv           — edge case behavior per method

charts/
├── aggregate_error_bar.html
├── error_distribution.html
├── checkpoint_convergence.html     — NEW
├── shape_heatmap.html              — NEW
├── worst_accounts.html
├── best_accounts.html
└── random_sample.html
```

---

## Notes

- All charts: Plotly, saved as standalone HTML, also displayed inline in notebook
- Period order for display: jun_2024 → aug_2024 → oct_2024 → feb_2025 → may_2025
- `naive_run_rate` should always be included in every chart as the baseline reference
- The 20% / 10% error thresholds are proposals — flag them clearly as TBD in all outputs
- Feb 2025 is a 28-day period — `period_length` should be inferred from actual data
  per period rather than hardcoded to 30
- Do not regenerate 4,500 individual account charts — worst/best/random samples only
