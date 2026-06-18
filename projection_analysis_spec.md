# Projection Analysis — Claude Code Spec

## Context

This is a research spike for a billing feature at LaunchDarkly. The goal is to compare three
projection heuristics against historical service-connection usage data to determine which
method most accurately predicts end-of-billing-period totals.

The input is a single CSV exported from Snowflake. The output is a set of metrics CSVs and
interactive Plotly charts to share with the team.

---

## Input Data

**File:** `data/projection_data.csv`

**Schema:**
```
recorded_date   DATE        e.g. 2024-06-01
account_id      STRING      e.g. 6539094276b58812a2003c00
daily_sc        FLOAT       daily service connections (connection_minutes / 43800)
window_type     STRING      one of: training | validation | prior_month
```

**Windows:**
- `training` — 2024-06-01 to 2024-06-07 (7 days, used to fit projections)
- `validation` — 2024-06-08 to 2024-06-14 (7 days, compare projected vs. actual)
- `prior_month` — 2024-05-01 to 2024-05-31 (30 days, shape reference for prior-month heuristic)

**Scale:** ~4,500 accounts × 7 days per window = ~94,500 rows total

---

## Project Structure

```
projection-research/
├── data/
│   └── projection_data.csv        # input — user provides this
├── outputs/
│   ├── account_method_metrics.csv
│   ├── daily_predictions.csv
│   └── method_summary.csv
├── charts/                        # generated Plotly HTML charts
│   ├── aggregate_error_bar.html
│   ├── error_distribution.html
│   ├── worst_accounts.html
│   ├── best_accounts.html
│   └── random_sample.html
├── projection_analysis.ipynb      # primary deliverable
├── projection_analysis.py         # standalone script version of the same logic
└── requirements.txt
```

---

## Requirements

```
pandas
numpy
scikit-learn
plotly
jupyter
```

---

## Projection Methods

All methods take as input the `training` daily increments for one account and project the
cumulative total at the end of a `PERIOD_LENGTH = 14` day period (training + validation combined).

Actual total for error calculation = sum of training + sum of validation for that account.

### Shared rules
- Projections clamped to `>= current cumulative` (never project below what's already accumulated)
- If elapsed days < `MIN_DATA_POINTS = 3`: return `None` (no projection)
- Projected line length = `PERIOD_LENGTH` days (for chart rendering)

### 1. Linear Regression
- Fit OLS on cumulative SC totals (y) vs. day index (x) over the training window
- Extrapolate fitted line to day `PERIOD_LENGTH - 1`
- Use `sklearn.linear_model.LinearRegression`
- Tunable: `lookback` window (default: all elapsed days)

### 2. Weighted Moving Average — linear weights
- Compute weighted average of last `window=5` daily increments, weights = `[1, 2, 3, 4, 5]`
- Project remaining days at that weighted rate
- `projected_total = current_cumulative + weighted_daily_rate * remaining_days`

### 3. Weighted Moving Average — exponential weights
- Same as above but weights = `[1, 2, 4, 8, 16]` (2^i)
- Stronger recency bias

### 4. Prior-Month-Informed
- Compute scaling factor `s = current_cumulative(day_d) / prior_cumulative(day_d)`
- Project: `s * prior_period_final_total`
- Return `None` if no prior month data for this account, or if `prior_cumulative(day_d) == 0`

---

## Pipeline

```python
# Pseudocode — implement this end to end

df = pd.read_csv('data/projection_data.csv', parse_dates=['recorded_date'])

# Split by window
train = df[df['window_type'] == 'training']
val   = df[df['window_type'] == 'validation']
prior = df[df['window_type'] == 'prior_month']

# Build per-account daily series (sorted by date)
# For each account in train:
#   training_daily   = list of daily_sc values, sorted by recorded_date
#   validation_daily = same for validation
#   prior_daily      = same for prior_month (full 30 days)

# Run all 4 methods for each account
# Collect results into:
#   account_method_metrics  (one row per account per method)
#   daily_predictions       (one row per account per method per day)
```

---

## Output Tables

### `account_method_metrics.csv`
| column | type | notes |
|---|---|---|
| account_id | string | |
| method | string | linear_regression / wma_linear / wma_exp / prior_month |
| actual_total | float | sum of training + validation daily_sc |
| projected_total | float | None if insufficient data |
| pct_error | float | (projected - actual) / actual * 100 |
| abs_pct_error | float | abs(pct_error) |

### `daily_predictions.csv`
| column | type | notes |
|---|---|---|
| account_id | string | |
| day_index | int | 1-indexed day within the period |
| method | string | |
| actual_cumulative | float | actual running cumulative SC |
| projected_cumulative | float | projected running cumulative SC |

### `method_summary.csv`
| column | type | notes |
|---|---|---|
| method | string | |
| mean_abs_pct_error | float | |
| median_abs_pct_error | float | |
| mean_pct_error | float | signed, shows bias direction |
| median_pct_error | float | |
| n_accounts | int | accounts with valid projection |
| n_skipped | int | accounts where method returned None |
| wins_by_account | int | accounts where this method had lowest abs error |

---

## Charts

All charts use Plotly and are saved as standalone HTML files in `charts/`. Do not generate
static PNGs. Interactive HTML is preferred so the team can explore them in a browser.

### 1. `aggregate_error_bar.html`
- Grouped bar chart: methods on x-axis, mean and median absolute % error as two bar groups
- Annotate the winning method
- Title: "Projection Method Comparison — Mean & Median Absolute % Error"

### 2. `error_distribution.html`
- Overlapping histogram or violin plot of per-account `pct_error` for each method
- Shows bias (over/under projection) and spread
- Title: "Per-Account % Error Distribution by Method"

### 3. `worst_accounts.html`
- Line chart for the 20 accounts with highest abs_pct_error (averaged across methods)
- Each account gets its own subplot or use a dropdown selector
- Shows actual cumulative line + all 4 projected lines
- Mark the training/validation boundary with a vertical dashed line at day 7
- Title: "Worst 20 Accounts — Actual vs. Projected"

### 4. `best_accounts.html`
- Same as above but for the 20 accounts with lowest abs_pct_error
- Title: "Best 20 Accounts — Actual vs. Projected"

### 5. `random_sample.html`
- Same structure, 20 randomly sampled accounts (seed=42 for reproducibility)
- Title: "Random Sample — Actual vs. Projected"

---

## Notebook Structure (`projection_analysis.ipynb`)

Cells in order:

1. **Setup** — imports, constants (`PERIOD_LENGTH`, `MIN_DATA_POINTS`, `TRAINING_DAYS`)
2. **Load & validate data** — read CSV, print shape, assert no nulls in key columns, print date ranges per window_type
3. **Build per-account series** — group by account_id, sort by date, build dict of lists
4. **Implement projection functions** — one function per method, unit-testable
5. **Run projections** — loop over all accounts, collect results
6. **Build output tables** — assemble the three CSVs, save to `outputs/`
7. **Method summary** — print `method_summary.csv` as a formatted table inline
8. **Charts** — generate and save all 5 Plotly charts, display inline in notebook
9. **Conclusion cell** — markdown cell with a template to fill in:
   - Winning method by mean abs error
   - Winning method by median abs error
   - Notable edge cases observed
   - Recommended method and rationale

---

## Edge Cases to Handle

- Account exists in training but not validation — skip (can't compute actual total)
- Account exists in validation but not training — skip (nothing to project from)
- Account exists in training but not prior_month — prior_month method returns None, others proceed
- `sum(training_daily) == 0` — skip entirely (zero usage, no projection per spec)
- Projected value after clamp is exactly equal to current cumulative — valid, include in results
- Prior month has fewer than 14 days of data — use whatever is available, note in summary

---

## Notes

- Billing period = 14 days for this research (training 7 + validation 7). Real billing periods
  are 28–31 days; the research window is shorter but the heuristics are identical.
- 1 service connection = 43,800 connection-minutes/month. daily_sc values are already converted.
- This is read-only research. No write-back to Snowflake or any system.
- The chosen method will be ported to Go (`projection.go` already exists as a reference).
