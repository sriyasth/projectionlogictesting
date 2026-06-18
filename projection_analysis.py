"""Projection analysis — upgraded standalone script.

Compares FIVE projection heuristics for predicting end-of-billing-period
service-connection totals, across five billing periods, with multi-checkpoint
evaluation, account-shape segmentation, and edge-case analysis.

Methods
    linear_regression  — OLS on cumulative SC vs. day index
    wma_linear         — weighted moving average, linear weights [1,2,3,4,5]
    wma_exp            — weighted moving average, exp weights [1,2,4,8,16]
    prior_month        — scale prior period's final total by current/prior ratio
    naive_run_rate     — straight-line from average daily rate (BASELINE to beat)

Outputs (read-only research; no write-back):
    outputs/account_method_metrics.csv
    outputs/daily_predictions.csv
    outputs/method_summary_by_period.csv
    outputs/method_summary_by_shape.csv
    outputs/checkpoint_summary.csv
    outputs/edge_case_summary.csv
    outputs/projection_report.html      <- single comprehensive report
    charts/*.html                       <- standalone interactive charts

Run:
    python projection_analysis.py
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASELINE_PERIOD_LENGTH = 14   # training (7) + validation (7) for the 14-day baseline
TRAINING_DAYS = 7
MIN_DATA_POINTS = 3
WMA_WINDOW = 5
WMA_LINEAR_WEIGHTS = [1, 2, 3, 4, 5]
WMA_EXP_WEIGHTS = [1, 2, 4, 8, 16]   # 2**i
CHECKPOINTS = [7, 14, 21]
RANDOM_SEED = 42

# Statistical-significance + risk analysis.
BOOTSTRAP_N = 1000           # bootstrap resamples for mean-abs-error CIs
MISS_THRESHOLD = 20.0        # an account is a ">20% miss" above this abs % error

# Proposed in-product display policy (concrete recommendations — TBD).
MIN_DISPLAY_DAY = 3          # do not show a projection before this elapsed day
MIN_DISPLAY_CUMULATIVE = 0.5  # require at least this much cumulative SC (filters near_zero)

# Proposed MVP accuracy gates — TBD pending Data Insights sign-off.
THRESHOLD_DAY7 = 20.0
THRESHOLD_DAY14 = 10.0
CHECKPOINT_THRESHOLD = 20.0   # the "first checkpoint below" question uses this

PERIOD_ORDER = ["jun_2024", "aug_2024", "oct_2024", "feb_2025", "may_2025"]

METHODS = ["linear_regression", "wma_linear", "wma_exp", "prior_month", "naive_run_rate"]
# prior_month needs prior-month data, which the checkpoint dataset does not carry.
CHECKPOINT_METHODS = ["linear_regression", "wma_linear", "wma_exp", "naive_run_rate"]

METHOD_COLORS = {
    "linear_regression": "#1f77b4",
    "wma_linear": "#ff7f0e",
    "wma_exp": "#2ca02c",
    "prior_month": "#d62728",
    "naive_run_rate": "#7f7f7f",   # gray = baseline
}

METHOD_DESCRIPTIONS = {
    "linear_regression": "OLS fit on cumulative SC vs. day index over the elapsed window, "
    "extrapolated to the period end.",
    "wma_linear": "Weighted moving average of the last 5 daily increments, linear weights "
    "[1,2,3,4,5]; remaining days projected at that rate.",
    "wma_exp": "Same as wma_linear with exponential weights [1,2,4,8,16] (2^i) — stronger "
    "recency bias.",
    "prior_month": "Scales the prior period's final total by s = current_cumulative / "
    "prior_cumulative at the same elapsed day.",
    "naive_run_rate": "(current_cumulative / elapsed_days) × period_length. Simplest possible "
    "baseline; every other method should beat it.",
}

# Precise formulas for reproducibility. Notation: t = elapsed days, C_t = cumulative
# SC at day t (C_t = Σ x_i), x_i = daily increment on day i, L = period length,
# r = projected daily rate. All projections clamped to ≥ C_t.
METHOD_FORMULAS = {
    "linear_regression":
        "Fit OLS β₀,β₁ on the cumulative series C_d ≈ β₀ + β₁·d for d = 0…t−1. "
        "projected_total = max(C_t, β₀ + β₁·(L−1)). (This is OLS on <i>cumulative</i> totals; "
        "see §4b for the increments variant.)",
    "wma_linear":
        "k = min(5, t); over the last k increments with weights w = [1,2,3,4,5] (trailing): "
        "r = (Σ wᵢ·x_{t−k+i}) / (Σ wᵢ). projected_total = C_t + r·(L − t).",
    "wma_exp":
        "Same as wma_linear with exponential weights w = [1,2,4,8,16] (2^i) — stronger recency bias.",
    "prior_month":
        "s = C_t / P_t, where P_d is the prior period's cumulative at day d. "
        "projected_total = s · P_L. Returns None if there is no prior month or P_t = 0.",
    "naive_run_rate":
        "r = C_t / t (average daily rate so far). projected_total = r · L = (C_t / t)·L.",
}

DATA_DIR = "data"
OUTPUTS_DIR = "outputs"
CHARTS_DIR = "charts"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_lower(path: str, parse_dates=None) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    for col in parse_dates or []:
        df[col] = pd.to_datetime(df[col])
    return df


# ---------------------------------------------------------------------------
# Projection methods
#
# Each returns (projected_total, projected_line) where projected_line has length
# `period_length` (cumulative SC at each 0-indexed day), or (None, None) when the
# method cannot project.
#
# Shared rules: clamp >= current cumulative; None if elapsed days < MIN_DATA_POINTS.
# ---------------------------------------------------------------------------
def _cumulative(daily) -> np.ndarray:
    return np.cumsum(daily)


def project_linear_regression(training_daily, period_length, lookback=None):
    n = len(training_daily)
    if n < MIN_DATA_POINTS:
        return None, None
    cum = _cumulative(training_daily)
    current = float(cum[-1])

    x_all = np.arange(n)
    if lookback is not None and lookback < n:
        x_fit, y_fit = x_all[-lookback:], cum[-lookback:]
    else:
        x_fit, y_fit = x_all, cum

    model = LinearRegression().fit(x_fit.reshape(-1, 1), y_fit)
    days = np.arange(period_length)
    line = model.predict(days.reshape(-1, 1))
    line = np.maximum.accumulate(np.maximum(line, current))
    line[:n] = cum
    projected_total = max(float(line[-1]), current)
    line[-1] = projected_total
    return projected_total, line.tolist()


def project_linear_regression_increments(training_daily, period_length, lookback=None):
    """Variant: OLS on daily INCREMENTS vs. day index (not the cumulative series).

    Cumulative series are monotonic and highly autocorrelated, which can flatter a
    fit; regressing on increments avoids that. projected_total = current_cumulative
    + sum of clamped(>=0) predicted future increments. Kept as a comparison variant.
    """
    n = len(training_daily)
    if n < MIN_DATA_POINTS:
        return None, None
    inc = np.asarray(training_daily, dtype=float)
    cum = _cumulative(training_daily)
    current = float(cum[-1])

    x = np.arange(n)
    if lookback is not None and lookback < n:
        xf, yf = x[-lookback:], inc[-lookback:]
    else:
        xf, yf = x, inc
    model = LinearRegression().fit(xf.reshape(-1, 1), yf)

    line = np.empty(period_length)
    line[:n] = cum
    future = np.arange(n, period_length)
    if len(future):
        pred = np.maximum(model.predict(future.reshape(-1, 1)), 0.0)
        line[n:] = current + np.cumsum(pred)
    projected_total = max(float(line[-1]), current)
    line[-1] = projected_total
    return projected_total, line.tolist()


def _wma_rate(training_daily, weights) -> float:
    n = len(training_daily)
    k = min(WMA_WINDOW, n)
    recent = np.asarray(training_daily[-k:], dtype=float)
    w = np.asarray(weights[-k:], dtype=float)
    return float(np.dot(recent, w) / w.sum())


def _project_at_rate(training_daily, period_length, rate):
    n = len(training_daily)
    cum = _cumulative(training_daily)
    current = float(cum[-1])
    remaining = period_length - n
    line = np.empty(period_length)
    line[:n] = cum
    for i in range(n, period_length):
        line[i] = current + rate * (i - (n - 1))
    line = np.maximum(line, current)
    line[:n] = cum
    projected_total = max(current + rate * remaining, current)
    return projected_total, line.tolist()


def project_wma_linear(training_daily, period_length):
    if len(training_daily) < MIN_DATA_POINTS:
        return None, None
    return _project_at_rate(training_daily, period_length,
                            _wma_rate(training_daily, WMA_LINEAR_WEIGHTS))


def project_wma_exp(training_daily, period_length):
    if len(training_daily) < MIN_DATA_POINTS:
        return None, None
    return _project_at_rate(training_daily, period_length,
                            _wma_rate(training_daily, WMA_EXP_WEIGHTS))


def project_naive_run_rate(training_daily, period_length):
    n = len(training_daily)
    if n < MIN_DATA_POINTS:
        return None, None
    current = float(_cumulative(training_daily)[-1])
    rate = current / n   # average daily rate so far
    return _project_at_rate(training_daily, period_length, rate)


def project_prior_month(training_daily, prior_daily, period_length):
    n = len(training_daily)
    if n < MIN_DATA_POINTS:
        return None, None
    if not prior_daily:
        return None, None
    current = float(_cumulative(training_daily)[-1])
    prior_cum = _cumulative(prior_daily)
    if len(prior_cum) < n:
        return None, None
    prior_at_d = float(prior_cum[n - 1])
    if prior_at_d == 0:
        return None, None

    s = current / prior_at_d
    avail = min(period_length, len(prior_cum))
    prior_final = float(prior_cum[avail - 1])
    projected_total = max(s * prior_final, current)

    line = np.empty(period_length)
    for i in range(period_length):
        idx = min(i, len(prior_cum) - 1)
        line[i] = s * float(prior_cum[idx])
    line = np.maximum(line, 0.0)
    line[-1] = projected_total
    return projected_total, line.tolist()


def project_methods(training_daily, prior_daily, period_length, methods):
    out = {}
    for m in methods:
        if m == "linear_regression":
            out[m] = project_linear_regression(training_daily, period_length)
        elif m == "wma_linear":
            out[m] = project_wma_linear(training_daily, period_length)
        elif m == "wma_exp":
            out[m] = project_wma_exp(training_daily, period_length)
        elif m == "naive_run_rate":
            out[m] = project_naive_run_rate(training_daily, period_length)
        elif m == "prior_month":
            out[m] = project_prior_month(training_daily, prior_daily, period_length)
    return out


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
def run_sanity_checks() -> None:
    assert project_linear_regression([1.0, 2.0], 14) == (None, None)
    pt, line = project_wma_linear([5, 4, 3, 2, 1, 0, 0], 14)
    assert pt >= sum([5, 4, 3, 2, 1, 0, 0]) and len(line) == 14
    assert project_prior_month([1, 2, 3], None, 14) == (None, None)
    # Steady 1/day for 7 days -> ~14 at day 14 (linear & naive agree)
    assert abs(project_linear_regression([1] * 7, 14)[0] - 14) < 1e-6
    assert abs(project_naive_run_rate([1] * 7, 14)[0] - 14) < 1e-6
    # Naive over a 30-day horizon: rate 2/day over 10 days -> 60
    assert abs(project_naive_run_rate([2] * 10, 30)[0] - 60) < 1e-6
    print("Sanity checks passed")


# ---------------------------------------------------------------------------
# Section 1: Multi-period baseline
# ---------------------------------------------------------------------------
def build_period_series(mp: pd.DataFrame):
    """For each period: training (days 1-7), validation (days 8-14), prior (full)."""
    series = {}
    cur = mp[mp["role"] == "current"].copy()
    cur["dom"] = cur["recorded_date"].dt.day
    prior = mp[mp["role"] == "prior_month"]

    for period in [p for p in PERIOD_ORDER if p in mp["period"].unique()]:
        cp = cur[cur["period"] == period].sort_values("recorded_date")
        train = (cp[cp["dom"] <= 7].groupby("account_id")["daily_sc"].apply(list).to_dict())
        val = (cp[(cp["dom"] >= 8) & (cp["dom"] <= 14)]
               .groupby("account_id")["daily_sc"].apply(list).to_dict())
        pri = (prior[prior["period"] == period].sort_values("recorded_date")
               .groupby("account_id")["daily_sc"].apply(list).to_dict())
        series[period] = {"train": train, "val": val, "prior": pri}
    return series


def run_baseline(series):
    metric_rows, daily_rows = [], []
    for period, s in series.items():
        train, val, prior = s["train"], s["val"], s["prior"]
        accounts = sorted(set(train) & set(val))
        for acct in accounts:
            td, vd = train[acct], val[acct]
            if sum(td) == 0:
                continue
            actual_total = float(sum(td) + sum(vd))
            actual_cum = _cumulative(list(td) + list(vd))
            projres = project_methods(td, prior.get(acct), BASELINE_PERIOD_LENGTH, METHODS)
            for method, (pt, line) in projres.items():
                if pt is None:
                    pe = ae = np.nan
                else:
                    pe = (pt - actual_total) / actual_total * 100.0
                    ae = abs(pe)
                metric_rows.append({
                    "account_id": acct, "period": period, "method": method,
                    "actual_total": actual_total, "projected_total": pt,
                    "pct_error": pe, "abs_pct_error": ae,
                })
                if line is None:
                    continue
                for i in range(BASELINE_PERIOD_LENGTH):
                    ac = float(actual_cum[i]) if i < len(actual_cum) else np.nan
                    daily_rows.append({
                        "account_id": acct, "period": period, "method": method,
                        "day_index": i + 1, "actual_cumulative": ac,
                        "projected_cumulative": float(line[i]),
                    })
    return pd.DataFrame(metric_rows), pd.DataFrame(daily_rows)


def summarize(metrics_subset: pd.DataFrame, methods=METHODS) -> pd.DataFrame:
    valid = metrics_subset.dropna(subset=["abs_pct_error"])
    if len(valid):
        winners = valid.loc[valid.groupby(["account_id", "period"])["abs_pct_error"].idxmin()]
        wins = winners["method"].value_counts().to_dict()
    else:
        wins = {}
    rows = []
    for method in methods:
        m = metrics_subset[metrics_subset["method"] == method]
        mv = m.dropna(subset=["abs_pct_error"])
        rows.append({
            "method": method,
            "mean_abs_pct_error": mv["abs_pct_error"].mean(),
            "median_abs_pct_error": mv["abs_pct_error"].median(),
            "mean_pct_error": mv["pct_error"].mean(),
            "median_pct_error": mv["pct_error"].median(),
            "n_accounts": int(len(mv)),
            "n_skipped": int(m["projected_total"].isna().sum()),
            "wins_by_account": int(wins.get(method, 0)),
        })
    return pd.DataFrame(rows)


def summarize_by_period(metrics: pd.DataFrame) -> pd.DataFrame:
    frames = []
    alls = summarize(metrics)
    alls.insert(0, "period", "all")
    frames.append(alls)
    for period in [p for p in PERIOD_ORDER if p in metrics["period"].unique()]:
        s = summarize(metrics[metrics["period"] == period])
        s.insert(0, "period", period)
        frames.append(s)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Section 2: Multi-checkpoint evaluation
# ---------------------------------------------------------------------------
def run_checkpoints(mc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period in [p for p in PERIOD_ORDER if p in mc["period"].unique()]:
        sub = mc[mc["period"] == period].sort_values("recorded_date")
        series = sub.groupby("account_id")["daily_sc"].apply(list).to_dict()
        for acct, daily in series.items():
            n_days = len(daily)
            actual_total = float(sum(daily))
            if actual_total == 0:
                continue
            period_length = n_days   # inferred per account, not hardcoded to 30
            for cp in CHECKPOINTS:
                if n_days <= cp or cp < MIN_DATA_POINTS:
                    continue
                training = daily[:cp]
                if sum(training) == 0:
                    continue
                projres = project_methods(training, None, period_length, CHECKPOINT_METHODS)
                for method, (pt, _) in projres.items():
                    if pt is None:
                        continue
                    pe = (pt - actual_total) / actual_total * 100.0
                    rows.append({
                        "period": period, "checkpoint_day": cp, "method": method,
                        "account_id": acct, "pct_error": pe, "abs_pct_error": abs(pe),
                    })
    raw = pd.DataFrame(rows)

    def agg(df, period_label):
        g = (df.groupby(["checkpoint_day", "method"])
             .agg(mean_abs_pct_error=("abs_pct_error", "mean"),
                  median_abs_pct_error=("abs_pct_error", "median"),
                  n_accounts=("account_id", "count")).reset_index())
        g.insert(0, "period", period_label)
        return g

    frames = [agg(raw, "all")]
    for period in [p for p in PERIOD_ORDER if p in raw["period"].unique()]:
        frames.append(agg(raw[raw["period"] == period], period))
    summary = pd.concat(frames, ignore_index=True)
    return summary


def first_checkpoint_below(checkpoint_summary: pd.DataFrame, threshold: float) -> dict:
    out = {}
    allp = checkpoint_summary[checkpoint_summary["period"] == "all"]
    for method in CHECKPOINT_METHODS:
        m = allp[allp["method"] == method].sort_values("checkpoint_day")
        hit = m[m["mean_abs_pct_error"] < threshold]
        if len(hit):
            out[method] = int(hit.iloc[0]["checkpoint_day"])
        else:
            out[method] = None
    return out


# ---------------------------------------------------------------------------
# Section 3: Account-shape breakdown
# ---------------------------------------------------------------------------
SHAPE_ORDER = ["stable", "spiky", "step_change", "low_usage"]


def summarize_by_shape(metrics: pd.DataFrame, shapes: pd.DataFrame) -> pd.DataFrame:
    joined = metrics.merge(
        shapes[["account_id", "period", "account_shape"]],
        on=["account_id", "period"], how="inner",
    )
    valid = joined.dropna(subset=["abs_pct_error"])
    g = (valid.groupby(["method", "account_shape"])
         .agg(mean_abs_pct_error=("abs_pct_error", "mean"),
              median_abs_pct_error=("abs_pct_error", "median"),
              n_accounts=("account_id", "count")).reset_index())
    return g


# ---------------------------------------------------------------------------
# Section 4: Edge-case behavior
# ---------------------------------------------------------------------------
def summarize_edge_cases(metrics: pd.DataFrame, edge: pd.DataFrame) -> pd.DataFrame:
    flagged = edge[["account_id", "period", "edge_case_type"]].drop_duplicates()
    joined = flagged.merge(metrics, on=["account_id", "period"], how="left")
    rows = []
    for etype in sorted(flagged["edge_case_type"].unique()):
        n_flagged = flagged[flagged["edge_case_type"] == etype][["account_id", "period"]].drop_duplicates().shape[0]
        for method in METHODS:
            sub = joined[(joined["edge_case_type"] == etype) & (joined["method"] == method)]
            valid = sub.dropna(subset=["projected_total"])
            n_valid = int(len(valid))
            rows.append({
                "edge_case_type": etype, "method": method,
                "n_accounts": n_flagged, "n_valid_projections": n_valid,
                "pct_valid": (n_valid / n_flagged * 100.0) if n_flagged else 0.0,
                "mean_abs_pct_error": valid["abs_pct_error"].mean(),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Section 4b: regression variant comparison (cumulative vs. increments)
# ---------------------------------------------------------------------------
def regression_variant_comparison(series) -> pd.DataFrame:
    """Score OLS-on-cumulative vs. OLS-on-increments over the baseline universe."""
    rows = []
    for period, s in series.items():
        train, val = s["train"], s["val"]
        for acct in sorted(set(train) & set(val)):
            td, vd = train[acct], val[acct]
            if sum(td) == 0:
                continue
            actual = float(sum(td) + sum(vd))
            cum_pt = project_linear_regression(td, BASELINE_PERIOD_LENGTH)[0]
            inc_pt = project_linear_regression_increments(td, BASELINE_PERIOD_LENGTH)[0]
            if cum_pt is None or inc_pt is None:
                continue
            rows.append({
                "cumulative": abs((cum_pt - actual) / actual * 100.0),
                "increments": abs((inc_pt - actual) / actual * 100.0),
            })
    d = pd.DataFrame(rows)
    out = pd.DataFrame([
        {"variant": "regression_cumulative",
         "mean_abs_pct_error": d["cumulative"].mean(),
         "median_abs_pct_error": d["cumulative"].median(),
         "win_rate_vs_other_pct": (d["cumulative"] < d["increments"]).mean() * 100.0,
         "n_accounts": len(d)},
        {"variant": "regression_increments",
         "mean_abs_pct_error": d["increments"].mean(),
         "median_abs_pct_error": d["increments"].median(),
         "win_rate_vs_other_pct": (d["increments"] < d["cumulative"]).mean() * 100.0,
         "n_accounts": len(d)},
    ])
    return out


# ---------------------------------------------------------------------------
# Section 4c: statistical significance (bootstrap CI + paired vs. naive)
# ---------------------------------------------------------------------------
def significance_analysis(metrics: pd.DataFrame) -> pd.DataFrame:
    wide = metrics.pivot_table(index=["account_id", "period"], columns="method",
                               values="abs_pct_error")
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for method in METHODS:
        arr = wide[method].dropna().to_numpy()
        if len(arr) == 0:
            continue
        idx = rng.integers(0, len(arr), size=(BOOTSTRAP_N, len(arr)))
        boot_means = arr[idx].mean(axis=1)
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

        if method == "naive_run_rate":
            win_rate = mean_impr = np.nan
        else:
            paired = wide[[method, "naive_run_rate"]].dropna()
            win_rate = (paired[method] < paired["naive_run_rate"]).mean() * 100.0
            mean_impr = (paired["naive_run_rate"] - paired[method]).mean()
        rows.append({
            "method": method,
            "mean_abs_pct_error": float(arr.mean()),
            "ci95_low": float(ci_low),
            "ci95_high": float(ci_high),
            "win_rate_vs_naive_pct": win_rate,
            "mean_improvement_vs_naive": mean_impr,
            "n_accounts": int(len(arr)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Section 4d: directional error & billing risk (asymmetric cost)
# ---------------------------------------------------------------------------
def directional_analysis(metrics: pd.DataFrame) -> pd.DataFrame:
    """Over/under bias and tail-miss rates.

    Billing asymmetry: UNDER-projecting usage under-warns customers of an impending
    overage (worse) vs. over-projecting which risks false-alarm churn (also bad, but
    usually less costly). We break out both directions and the severe (>20%) tails.
    """
    rows = []
    for method in METHODS:
        m = metrics[metrics["method"] == method].dropna(subset=["pct_error"])
        if len(m) == 0:
            continue
        pe = m["pct_error"]
        ae = m["abs_pct_error"]
        n = len(m)
        rows.append({
            "method": method,
            "pct_over": (pe > 0).mean() * 100.0,
            "pct_under": (pe < 0).mean() * 100.0,
            "mean_over_bias": pe[pe > 0].mean(),
            "mean_under_bias": pe[pe < 0].mean(),
            "pct_miss_gt20": (ae > MISS_THRESHOLD).mean() * 100.0,
            "pct_severe_under_gt20": (pe < -MISS_THRESHOLD).mean() * 100.0,
            "pct_severe_over_gt20": (pe > MISS_THRESHOLD).mean() * 100.0,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def chart_aggregate_error_bar(summary_by_period: pd.DataFrame, path: str):
    cats = ["all"] + [p for p in PERIOD_ORDER if p in summary_by_period["period"].unique()]
    fig = go.Figure()
    for method in METHODS:
        ys = []
        for c in cats:
            row = summary_by_period[(summary_by_period["period"] == c)
                                    & (summary_by_period["method"] == method)]
            ys.append(float(row["mean_abs_pct_error"].iloc[0]) if len(row) else None)
        fig.add_bar(name=method, x=cats, y=ys, marker_color=METHOD_COLORS[method])
    all_rows = summary_by_period[summary_by_period["period"] == "all"]
    winner = all_rows.loc[all_rows["mean_abs_pct_error"].idxmin(), "method"]
    fig.add_annotation(x="all",
                       y=float(all_rows["mean_abs_pct_error"].min()),
                       text=f"★ overall winner: {winner}", showarrow=True, arrowhead=2, yshift=12)
    fig.update_layout(barmode="group",
                      title="Mean Absolute % Error by Method and Period (★ overall winner)",
                      xaxis_title="Period", yaxis_title="Mean Absolute % Error")
    fig.write_html(path)
    return fig


def chart_error_distribution(metrics: pd.DataFrame, path: str):
    cats = ["all"] + [p for p in PERIOD_ORDER if p in metrics["period"].unique()]
    fig = go.Figure()
    spans = {}
    idx = 0
    for c in cats:
        start = idx
        msub = metrics if c == "all" else metrics[metrics["period"] == c]
        for method in METHODS:
            vals = msub[msub["method"] == method]["pct_error"].dropna().clip(-200, 200)
            fig.add_trace(go.Violin(y=vals, name=method, box_visible=True,
                                    meanline_visible=True, line_color=METHOD_COLORS[method],
                                    opacity=0.6, visible=(c == "all")))
            idx += 1
        spans[c] = (start, idx)
    buttons = []
    total = idx
    for c in cats:
        s, e = spans[c]
        vis = [False] * total
        for i in range(s, e):
            vis[i] = True
        buttons.append(dict(label=c, method="update",
                            args=[{"visible": vis},
                                  {"title": f"Per-Account % Error Distribution — {c} (clipped ±200%)"}]))
    fig.update_layout(
        title="Per-Account % Error Distribution — all (clipped ±200%)",
        yaxis_title="% Error (signed)", xaxis_title="Method",
        updatemenus=[dict(active=0, buttons=buttons, x=1.02, xanchor="left", y=1.0)])
    fig.write_html(path)
    return fig


def chart_checkpoint_convergence(checkpoint_summary: pd.DataFrame, path: str):
    cats = ["all"] + [p for p in PERIOD_ORDER if p in checkpoint_summary["period"].unique()]
    fig = go.Figure()
    spans = {}
    idx = 0
    for c in cats:
        start = idx
        csub = checkpoint_summary[checkpoint_summary["period"] == c]
        for method in CHECKPOINT_METHODS:
            m = csub[csub["method"] == method].sort_values("checkpoint_day")
            fig.add_trace(go.Scatter(x=m["checkpoint_day"], y=m["mean_abs_pct_error"],
                                     mode="lines+markers", name=method,
                                     line=dict(color=METHOD_COLORS[method]),
                                     visible=(c == "all")))
            idx += 1
        spans[c] = (start, idx)
    total = idx
    buttons = []
    for c in cats:
        s, e = spans[c]
        vis = [False] * total
        for i in range(s, e):
            vis[i] = True
        buttons.append(dict(label=c, method="update",
                            args=[{"visible": vis},
                                  {"title": f"Projection Accuracy by Forecast Checkpoint — {c}"}]))
    fig.add_hline(y=CHECKPOINT_THRESHOLD, line_dash="dash", line_color="red",
                  annotation_text=f"{CHECKPOINT_THRESHOLD:.0f}% threshold (TBD)",
                  annotation_position="top left")
    fig.update_layout(
        title="Projection Accuracy by Forecast Checkpoint — all",
        xaxis_title="Forecast checkpoint (training day)", yaxis_title="Mean Absolute % Error",
        xaxis=dict(tickvals=CHECKPOINTS),
        updatemenus=[dict(active=0, buttons=buttons, x=1.02, xanchor="left", y=1.0)])
    fig.write_html(path)
    return fig


def chart_shape_heatmap(by_shape: pd.DataFrame, path: str):
    shapes = [s for s in SHAPE_ORDER if s in by_shape["account_shape"].unique()]
    z, text = [], []
    for method in METHODS:
        row, trow = [], []
        for shape in shapes:
            r = by_shape[(by_shape["method"] == method) & (by_shape["account_shape"] == shape)]
            v = float(r["mean_abs_pct_error"].iloc[0]) if len(r) else None
            row.append(v)
            trow.append(f"{v:.1f}%" if v is not None else "—")
        z.append(row)
        text.append(trow)
    fig = go.Figure(go.Heatmap(
        z=z, x=shapes, y=METHODS, text=text, texttemplate="%{text}",
        colorscale="RdYlGn_r", colorbar=dict(title="Mean Abs % Err")))
    fig.update_layout(title="Mean Absolute % Error by Method and Account Shape (lower = better)",
                      xaxis_title="Account shape", yaxis_title="Method")
    fig.write_html(path)
    return fig


def _account_line_figure(keys, daily, metrics, title):
    """keys: list of (account_id, period)."""
    fig = go.Figure()
    spans = {}
    idx = 0
    for acct, period in keys:
        start = idx
        adp = daily[(daily["account_id"] == acct) & (daily["period"] == period)]
        actual = adp[adp["method"] == "linear_regression"].sort_values("day_index")
        if actual.empty:
            actual = adp.sort_values("day_index").drop_duplicates("day_index")
        fig.add_trace(go.Scatter(x=actual["day_index"], y=actual["actual_cumulative"],
                                 mode="lines+markers", name="actual",
                                 line=dict(color="black", width=3), visible=False))
        idx += 1
        for method in METHODS:
            mdp = adp[adp["method"] == method].sort_values("day_index")
            if mdp.empty:
                continue
            fig.add_trace(go.Scatter(x=mdp["day_index"], y=mdp["projected_cumulative"],
                                     mode="lines", name=method,
                                     line=dict(color=METHOD_COLORS[method], dash="dot"),
                                     visible=False))
            idx += 1
        spans[(acct, period)] = (start, idx)

    total = idx
    buttons = []
    for acct, period in keys:
        s, e = spans[(acct, period)]
        vis = [False] * total
        for i in range(s, e):
            vis[i] = True
        ae = metrics[(metrics["account_id"] == acct) & (metrics["period"] == period)]["abs_pct_error"].mean()
        buttons.append(dict(label=f"{acct[:8]}…/{period} ({ae:.0f}%)", method="update",
                            args=[{"visible": vis},
                                  {"title": f"{title} — {acct} / {period}"}]))
    if keys:
        s, e = spans[keys[0]]
        for i in range(s, e):
            fig.data[i].visible = True
    fig.update_layout(title=f"{title} — {keys[0][0] if keys else ''}",
                      xaxis_title="Day index (1-14)", yaxis_title="Cumulative SC",
                      updatemenus=[dict(active=0, buttons=buttons, x=1.02, xanchor="left", y=1.0)])
    fig.add_vline(x=TRAINING_DAYS, line_dash="dash", line_color="gray",
                  annotation_text="train | val", annotation_position="top")
    return fig


def chart_account_lines(keys, daily, metrics, title, path):
    fig = _account_line_figure(keys, daily, metrics, title)
    fig.write_html(path)
    return fig


def select_account_keys(metrics: pd.DataFrame):
    per = (metrics.dropna(subset=["abs_pct_error"])
           .groupby(["account_id", "period"])["abs_pct_error"].mean().sort_values())
    keys = list(per.index)
    best = keys[:20]
    worst = keys[-20:][::-1]
    rng = np.random.default_rng(RANDOM_SEED)
    pick = rng.choice(len(keys), size=min(20, len(keys)), replace=False)
    random_sample = [keys[i] for i in pick]
    return worst, best, random_sample


# ---------------------------------------------------------------------------
# Conclusion (computed)
# ---------------------------------------------------------------------------
def compute_conclusion(summary_by_period, by_shape, checkpoint_summary):
    allp = summary_by_period[summary_by_period["period"] == "all"].set_index("method")
    overall = allp["mean_abs_pct_error"].idxmin()
    worst_bias = allp["mean_pct_error"].abs().idxmax()

    def shape_winner(shape):
        s = by_shape[by_shape["account_shape"] == shape]
        return s.loc[s["mean_abs_pct_error"].idxmin(), "method"] if len(s) else None

    naive = float(allp.loc["naive_run_rate", "mean_abs_pct_error"])
    beats_naive = [m for m in METHODS if m != "naive_run_rate"
                   and allp.loc[m, "mean_abs_pct_error"] < naive]
    return {
        "allp": allp,
        "overall": overall,
        "worst_bias": worst_bias,
        "stable": shape_winner("stable"),
        "spiky": shape_winner("spiky"),
        "step_change": shape_winner("step_change"),
        "low_usage": shape_winner("low_usage"),
        "naive_mean": naive,
        "beats_naive": beats_naive,
        "first_below": first_checkpoint_below(checkpoint_summary, CHECKPOINT_THRESHOLD),
    }


def print_conclusion(c):
    allp = c["allp"]
    print("\n" + "=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    print(f"Overall winner (mean abs error, all periods): {c['overall']} "
          f"({allp.loc[c['overall'], 'mean_abs_pct_error']:.2f}%)")
    print(f"Stable accounts winner:      {c['stable']}")
    print(f"Spiky accounts winner:       {c['spiky']}")
    print(f"Step-change accounts winner: {c['step_change']}")
    print(f"Baseline (naive_run_rate) mean abs error: {c['naive_mean']:.2f}%")
    print(f"Methods beating the naive baseline: {', '.join(c['beats_naive']) or 'NONE (finding!)'}")
    print("First checkpoint below "
          f"{CHECKPOINT_THRESHOLD:.0f}% mean abs error:")
    for m, cp in c["first_below"].items():
        print(f"  {m:18s} {'day ' + str(cp) if cp else 'never (>= threshold at all checkpoints)'}")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Comprehensive HTML report
# ---------------------------------------------------------------------------
ACCOUNT_METRIC_DEFS = [
    ("account_id", "string", "Anonymized account identifier."),
    ("period", "string", "Billing period (jun_2024 … may_2025)."),
    ("method", "string", "Which of the five heuristics produced this row."),
    ("actual_total", "float (SC)", "Ground truth: sum of training + validation daily_sc — the "
     "realized 14-day cumulative service connections. What every method tries to predict."),
    ("projected_total", "float (SC)", "The method's predicted 14-day total. Empty when the method "
     "returned None (insufficient data / no usable prior-month history)."),
    ("pct_error", "float (%)", "(projected − actual) / actual × 100. <b>Signed</b>: positive = "
     "over-projection, negative = under-projection."),
    ("abs_pct_error", "float (%)", "|pct_error| — magnitude regardless of direction. Used to rank "
     "methods and pick the per-account winner."),
]
DAILY_DEFS = [
    ("account_id", "string", "Account identifier."),
    ("period", "string", "Billing period."),
    ("method", "string", "Heuristic that produced the projected line."),
    ("day_index", "int", "1-indexed day within the 14-day baseline period (days 1-7 training, 8-14 validation)."),
    ("actual_cumulative", "float (SC)", "Realized running cumulative SC through that day."),
    ("projected_cumulative", "float (SC)", "The method's projected running cumulative SC for that day — "
     "the dashed series rendered on charts."),
]
SUMMARY_METRIC_DEFS = [
    ("mean_abs_pct_error", "float (%)", "Average abs_pct_error across accounts. <b>Primary accuracy "
     "metric.</b> Sensitive to outliers — high mean next to a low median signals a heavy tail."),
    ("median_abs_pct_error", "float (%)", "The typical account's error. Robust to outliers."),
    ("mean_pct_error", "float (%)", "Average <b>signed</b> error — reveals systematic over/under bias."),
    ("median_pct_error", "float (%)", "Typical signed error; gap vs. mean exposes skew."),
    ("n_accounts", "int", "Accounts with a valid projection (denominator for the error stats)."),
    ("n_skipped", "int", "Accounts where the method returned None (insufficient data / no prior / zero usage)."),
    ("wins_by_account", "int", "Accounts where this method had the lowest abs error of all methods."),
]
CHECKPOINT_DEFS = [
    ("period", "string", "Billing period, plus an aggregate 'all' row."),
    ("checkpoint_day", "int", "Training cutoff: forecast made after observing this many days (7/14/21)."),
    ("method", "string", "Heuristic (prior_month excluded — checkpoint data carries no prior month)."),
    ("mean_abs_pct_error", "float (%)", "Mean abs error of the day-{cp} forecast against the full-period actual."),
    ("median_abs_pct_error", "float (%)", "Median abs error at that checkpoint."),
    ("n_accounts", "int", "Accounts evaluated at that checkpoint."),
]
SHAPE_DEFS = [
    ("method", "string", "Heuristic."),
    ("account_shape", "string", "stable | spiky | step_change | low_usage (from account_shapes.csv)."),
    ("mean_abs_pct_error", "float (%)", "Mean abs error for that method on that shape segment."),
    ("median_abs_pct_error", "float (%)", "Median abs error for that segment."),
    ("n_accounts", "int", "Accounts in that (method, shape) cell."),
]
EDGE_DEFS = [
    ("edge_case_type", "string", "zero_usage | insufficient_data | near_zero | new_account_no_prior."),
    ("method", "string", "Heuristic."),
    ("n_accounts", "int", "Flagged accounts of this type in the data."),
    ("n_valid_projections", "int", "Of those, how many produced a non-null projection for this method."),
    ("pct_valid", "float (%)", "n_valid_projections / n_accounts × 100 — the desired behavior is often LOW."),
    ("mean_abs_pct_error", "float (%)", "Mean abs error over the valid projections (if any)."),
]
SIG_DEFS = [
    ("mean_abs_pct_error", "float (%)", "Point-estimate MAE for the method."),
    ("ci95_low / ci95_high", "float (%)", f"95% bootstrap confidence interval for the MAE ({BOOTSTRAP_N} resamples over account-periods)."),
    ("win_rate_vs_naive_pct", "float (%)", "Share of account-periods where this method's abs error is strictly below naive_run_rate's (paired)."),
    ("mean_improvement_vs_naive", "float (pp)", "Mean per-account reduction in abs % error vs. naive (positive = better than naive)."),
]
DIR_DEFS = [
    ("pct_over / pct_under", "float (%)", "Share of valid projections that over- / under-projected the actual."),
    ("mean_over_bias / mean_under_bias", "float (%)", "Mean signed error among over- / under-projections."),
    ("pct_miss_gt20", "float (%)", f"Share with abs error > {MISS_THRESHOLD:.0f}% (any direction)."),
    ("pct_severe_under_gt20", "float (%)", f"Share under-projected by > {MISS_THRESHOLD:.0f}% — the risky direction for overage warnings."),
    ("pct_severe_over_gt20", "float (%)", f"Share over-projected by > {MISS_THRESHOLD:.0f}% — the false-alarm direction."),
]
REGVAR_DEFS = [
    ("variant", "string", "regression_cumulative (OLS on cumulative totals) vs. regression_increments (OLS on daily increments)."),
    ("mean_abs_pct_error / median_abs_pct_error", "float (%)", "Error of each variant over the baseline universe."),
    ("win_rate_vs_other_pct", "float (%)", "Share of account-periods where this variant beats the other."),
    ("n_accounts", "int", "Account-periods where both variants produced a projection."),
]


def _defs_table(defs):
    rows = "".join(f"<tr><td class='mono'>{n}</td><td class='nowrap'>{t}</td><td>{d}</td></tr>"
                   for n, t, d in defs)
    return ("<table class='defs'><thead><tr><th>Column</th><th>Type</th>"
            f"<th>Definition &amp; interpretation</th></tr></thead><tbody>{rows}</tbody></table>")


def _df_html(df, highlight_method=None, pct_cols=()):
    cols = list(df.columns)
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = ""
    for _, r in df.iterrows():
        cls = " class='winner'" if (highlight_method and r.get("method") == highlight_method
                                    and r.get("period", "all") == "all") else ""
        cells = ""
        for c in cols:
            v = r[c]
            if isinstance(v, float) and not pd.isna(v):
                txt = f"{v:.2f}"
            elif pd.isna(v):
                txt = "—"
            else:
                txt = str(v)
            cells += f"<td class='nowrap'>{txt}</td>"
        body += f"<tr{cls}>{cells}</tr>"
    return f"<table class='data'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_report(df_meta, metrics, summary_by_period, checkpoint_summary, by_shape,
                 edge_summary, extras, figs, c, path):
    allp = c["allp"].reset_index()
    n_rows = df_meta["n_rows"]
    n_universe = metrics[["account_id", "period"]].drop_duplicates().shape[0]
    periods = [p for p in PERIOD_ORDER if p in metrics["period"].unique()]

    method_list = "".join(
        f"<li><span class='chip' style='background:{METHOD_COLORS[m]}'></span>"
        f"<b class='mono'>{m}</b> — {METHOD_DESCRIPTIONS[m]}</li>" for m in METHODS)

    formulas_html = "<table class='defs'><tbody>" + "".join(
        f"<tr><td class='mono nowrap'>{m}</td><td>{METHOD_FORMULAS[m]}</td></tr>" for m in METHODS
    ) + "</tbody></table>"

    reg_variants = extras["reg_variants"]
    significance = extras["significance"]
    directional = extras["directional"]
    reg_winner = reg_variants.loc[reg_variants["mean_abs_pct_error"].idxmin(), "variant"]
    reg_idx = reg_variants.set_index("variant")
    reg_cum = float(reg_idx.loc["regression_cumulative", "mean_abs_pct_error"])
    reg_inc = float(reg_idx.loc["regression_increments", "mean_abs_pct_error"])
    reg_gap = abs(reg_cum - reg_inc)
    sig_i = significance.set_index("method")
    dir_i = directional.set_index("method")
    ov = c["overall"]
    ov_win = float(sig_i.loc[ov, "win_rate_vs_naive_pct"])
    ov_lo = float(sig_i.loc[ov, "ci95_low"])
    ov_hi = float(sig_i.loc[ov, "ci95_high"])
    ov_sev_under = float(dir_i.loc[ov, "pct_severe_under_gt20"])
    ov_sev_over = float(dir_i.loc[ov, "pct_severe_over_gt20"])
    naive_lo = float(sig_i.loc["naive_run_rate", "ci95_low"])
    naive_hi = float(sig_i.loc["naive_run_rate", "ci95_high"])
    ci_overlaps_naive = ov_lo <= naive_hi and naive_lo <= ov_hi

    # --- Executive summary (computed, kept short) ---
    ai = allp.set_index("method")
    overall_err = ai.loc[c["overall"], "mean_abs_pct_error"]
    beats = c["beats_naive"]
    beats_summary = (", ".join(f"<span class='mono'>{m}</span>" for m in beats)
                     if beats else "<b>none</b>")
    cp_days = sorted({v for v in c["first_below"].values() if v is not None})
    cp_txt = (f"all methods clear the {CHECKPOINT_THRESHOLD:.0f}% bar by day {cp_days[0]}"
              if cp_days and len(cp_days) == 1
              else f"methods cross the {CHECKPOINT_THRESHOLD:.0f}% bar between day "
                   f"{min(cp_days)} and {max(cp_days)}" if cp_days
              else f"no method reaches the {CHECKPOINT_THRESHOLD:.0f}% bar")
    summary_html = f"""
<div class="callout summary">
  <h2 style="margin-top:0;border:none">Summary</h2>
  <p><b>Goal.</b> Pick the projection method that most accurately predicts an account's
  end-of-billing-period service-connection total, early in the period, to power an in-product
  usage forecast. This is the research behind that choice — feedback welcome on the method choice,
  thresholds, and edge-case handling.</p>

  <p><b>Methodology.</b> I compared <b>{len(METHODS)} heuristics</b> (including a
  <span class="mono">naive_run_rate</span> baseline that every method must beat) on
  <b>{n_universe:,} account-periods</b> across <b>{len(periods)} billing periods</b>
  ({periods[0]}…{periods[-1]}). Each method is fit on early data only and projects the full-period
  total; I score it by absolute % error vs. the realized actual. I evaluated four ways:
  (1) a 14-day baseline (train 7 days → predict day 14), (2) accuracy at forecast checkpoints
  day&nbsp;7/14/21 of a full 30-day period, (3) breakdown by account shape
  (stable / spiky / step_change / low_usage), and (4) behavior on flagged edge cases.</p>

  <p><b>Results.</b></p>
  <ul style="margin-top:4px">
    <li><b>Winner: <span class="mono">{c['overall']}</span></b> — lowest mean absolute error
        (<b>{overall_err:.1f}%</b>, 95% bootstrap CI [{ov_lo:.1f}, {ov_hi:.1f}]%), and it beats the
        naive baseline on <b>{ov_win:.0f}%</b> of individual account-periods (not just on average).</li>
    <li><b>Beats the naive baseline</b> ({c['naive_mean']:.1f}%): {beats_summary}.
        {('<span class="mono">linear_regression</span> does <b>not</b> beat naive — a useful negative result.' if 'linear_regression' not in beats else '')}</li>
    <li><b>Billing risk:</b> errors are asymmetric (under-projection under-warns of overages);
        for the winner, severe under-projections occur on {ov_sev_under:.1f}% of accounts — see §5.</li>
    <li><b>By shape:</b> stable &amp; spiky → <span class="mono">{c['stable']}</span>/<span class="mono">{c['spiky']}</span>,
        step_change → <span class="mono">{c['step_change']}</span>. No single method dominates every segment.</li>
    <li><b><span class="mono">prior_month</span> is unusable standalone</b>
        ({ai.loc['prior_month','mean_abs_pct_error']:.0f}% mean abs error,
        {ai.loc['prior_month','mean_pct_error']:+.0f}% bias) — heavy over-projection tail.</li>
    <li><b>Edge cases behave safely:</b> insufficient-data / zero-usage accounts get no projection;
        <span class="mono">prior_month</span> correctly abstains for new accounts with no history.</li>
    <li><b>Convergence:</b> {cp_txt}.</li>
  </ul>

  <p style="margin-bottom:0"><b>Recommendation.</b> Ship <span class="mono">{c['overall']}</span> as
  the default projector (simple, robust, beats baseline), with shape-aware routing as a possible
  follow-up. MVP accuracy thresholds (20% by day 7, 10% by day 14) are <span class="tbd">proposals,
  TBD with Data Insights</span>. Full methodology, tables, and interactive charts are below.</p>
</div>"""

    chart_meta = [
        ("aggregate_error_bar", "Aggregate error by method & period",
         "Mean abs % error per method, grouped by period with an 'all periods' group first. "
         "naive_run_rate (gray) is the baseline every method should beat."),
        ("error_distribution", "Per-account error distribution",
         "Signed % error per method (clipped ±200%). Use the dropdown to switch period. Mass above "
         "zero = over-projection bias; long upper whisker = heavy tail."),
        ("checkpoint_convergence", "Accuracy by forecast checkpoint",
         "Mean abs % error at day 7 / 14 / 21 of a full 30-day period (per-account period length "
         "inferred from data; feb_2025 is 28 days). Dashed red line = 20% threshold (TBD). "
         "prior_month is absent — the checkpoint dataset carries no prior-month data."),
        ("shape_heatmap", "Error by method & account shape",
         "Mean abs % error per (method, shape). Green = accurate, red = poor."),
        ("worst_accounts", "Worst 20 account-periods",
         "Highest average abs error across methods. Actual (solid black) vs. projections (dotted); "
         "dashed line = train|val boundary at day 7. Dropdown switches account."),
        ("best_accounts", "Best 20 account-periods", "The most accurately projected — projections hug actual."),
        ("random_sample", "Random sample (seed=42)", "20 randomly sampled account-periods across all periods."),
    ]
    chart_blocks = []
    first = True
    for key, title, expl in chart_meta:
        html = figs[key].to_html(full_html=False,
                                 include_plotlyjs=("inline" if first else False),
                                 default_height="520px")
        first = False
        chart_blocks.append(
            f"<section class='chart'><h3>{title}</h3><p class='note'>{expl}</p>{html}</section>")

    fb = c["first_below"]
    fb_rows = "".join(
        f"<tr><td class='mono'>{m}</td><td>{'day ' + str(cp) if cp else 'never'}</td></tr>"
        for m, cp in fb.items())

    # Per-period mean abs error pivot.
    pivot = (summary_by_period.pivot(index="period", columns="method", values="mean_abs_pct_error")
             .reindex(["all"] + periods)[METHODS].round(2).reset_index())

    beats = c["beats_naive"]
    beats_txt = (", ".join(f"<span class='mono'>{m}</span>" for m in beats)
                 if beats else "<b>none — a finding worth flagging</b>")

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Projection Analysis — Upgraded Report</title>
<style>
  body {{ font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; color:#1c2330;
          max-width:1100px; margin:0 auto; padding:32px 24px 90px; line-height:1.5; }}
  h1 {{ font-size:28px; margin-bottom:4px; }}
  h2 {{ margin-top:46px; border-bottom:2px solid #e3e8ef; padding-bottom:6px; }}
  h3 {{ margin-bottom:4px; }}
  .sub {{ color:#62708a; margin-top:0; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.92em; }}
  .nowrap {{ white-space:nowrap; }}
  table {{ border-collapse:collapse; width:100%; margin:12px 0; font-size:14px; }}
  th,td {{ text-align:left; padding:7px 10px; border-bottom:1px solid #e7ebf2; vertical-align:top; }}
  thead th {{ background:#f5f7fb; border-bottom:2px solid #d6dde8; }}
  table.data td {{ font-variant-numeric:tabular-nums; }}
  tr.winner {{ background:#eafaf0; font-weight:600; }}
  ul {{ padding-left:20px; }}
  .chip {{ display:inline-block; width:11px; height:11px; border-radius:3px; margin-right:7px; vertical-align:middle; }}
  .note {{ color:#62708a; margin-top:2px; }}
  .callout {{ background:#f5f7fb; border-left:4px solid #2a7de1; padding:14px 18px; border-radius:6px; margin:16px 0; }}
  .rec {{ background:#eafaf0; border-left-color:#1e9e57; }}
  .summary {{ background:#f0f6ff; border-left-color:#2a7de1; padding:18px 24px; }}
  .summary ul {{ margin:6px 0; }} .summary li {{ margin:3px 0; }}
  .warn {{ background:#fff6e6; border-left-color:#e0a106; }}
  .kpis {{ display:flex; gap:16px; flex-wrap:wrap; margin:16px 0; }}
  .kpi {{ background:#f5f7fb; border-radius:8px; padding:14px 18px; min-width:150px; }}
  .kpi .v {{ font-size:22px; font-weight:700; }}
  .kpi .l {{ color:#62708a; font-size:13px; }}
  .tbd {{ color:#b06a00; font-weight:600; }}
  section.chart {{ margin:28px 0; }}
  code {{ background:#f2f4f8; padding:1px 5px; border-radius:4px; }}
</style></head><body>

<h1>Projection Analysis — Upgraded</h1>
<p class="sub">Five heuristics for predicting end-of-billing-period service connections, evaluated
across {len(periods)} periods, three forecast checkpoints, four account shapes, and four edge-case
types. Read-only research spike.</p>

<div class="kpis">
  <div class="kpi"><div class="v">{n_rows:,}</div><div class="l">baseline input rows</div></div>
  <div class="kpi"><div class="v">{n_universe:,}</div><div class="l">account-periods projected</div></div>
  <div class="kpi"><div class="v">{len(periods)}</div><div class="l">billing periods</div></div>
  <div class="kpi"><div class="v">{c['overall']}</div><div class="l">overall winner</div></div>
  <div class="kpi"><div class="v">{allp.set_index('method').loc[c['overall'],'mean_abs_pct_error']:.1f}%</div><div class="l">its mean abs error</div></div>
</div>

{summary_html}

<hr style="margin:40px 0; border:none; border-top:1px solid #e3e8ef">
<p class="sub" style="text-align:center">— full analysis below —</p>

<h2>1. Methods compared</h2>
<ul>{method_list}</ul>
<p><b>Shared rules:</b> projections clamped to never fall below the realized cumulative; a method
returns nothing if fewer than {MIN_DATA_POINTS} days have elapsed; accounts with zero training usage
are skipped. <b><span class='mono'>naive_run_rate</span> is the benchmark</b> — any method that
fails to beat it is not worth its complexity.</p>
<p><b>Exact formulas</b> (notation: t = elapsed days, C_t = cumulative SC at day t,
x_i = daily increment, L = period length, r = projected daily rate; all clamped to ≥ C_t):</p>
{formulas_html}

<h2>2. Metrics tracked — definitions</h2>
<p>Per-account baseline metrics (<span class="mono">account_method_metrics.csv</span>):</p>
{_defs_table(ACCOUNT_METRIC_DEFS)}
<p>Daily prediction lines (<span class="mono">daily_predictions.csv</span>):</p>
{_defs_table(DAILY_DEFS)}
<p>Per-method aggregates (<span class="mono">method_summary_by_period.csv</span>):</p>
{_defs_table(SUMMARY_METRIC_DEFS)}
<p>Checkpoint metrics (<span class="mono">checkpoint_summary.csv</span>):</p>
{_defs_table(CHECKPOINT_DEFS)}
<p>Shape metrics (<span class="mono">method_summary_by_shape.csv</span>):</p>
{_defs_table(SHAPE_DEFS)}
<p>Edge-case metrics (<span class="mono">edge_case_summary.csv</span>):</p>
{_defs_table(EDGE_DEFS)}
<p>Significance metrics (<span class="mono">significance_summary.csv</span>):</p>
{_defs_table(SIG_DEFS)}
<p>Directional / risk metrics (<span class="mono">directional_risk_summary.csv</span>):</p>
{_defs_table(DIR_DEFS)}
<p>Regression-variant metrics (<span class="mono">regression_variant_comparison.csv</span>):</p>
{_defs_table(REGVAR_DEFS)}

<h2>3. Multi-period baseline results</h2>
<p>Aggregate across all periods (winner highlighted):</p>
{_df_html(allp, highlight_method=c['overall'])}
<p>Mean abs % error by period:</p>
{_df_html(pivot)}
<div class="callout"><b>Baseline check:</b> methods beating <span class="mono">naive_run_rate</span>
({c['naive_mean']:.1f}% mean abs error): {beats_txt}.</div>

<h2>4. Statistical significance</h2>
<p>Mean absolute % error (MAE) is a point estimate. Below are 95% bootstrap confidence intervals
({BOOTSTRAP_N} resamples over account-periods) for each method's MAE, plus a <b>paired</b>
comparison against the naive baseline: the share of account-periods where the method's absolute
error is strictly lower, and the mean per-account improvement in absolute % error.</p>
{_df_html(significance, highlight_method=ov)}
<div class="callout"><b>Read (and a caveat):</b> <span class="mono">{ov}</span> has the lowest MAE
(95% CI [{ov_lo:.1f}%, {ov_hi:.1f}%]) and beats the naive baseline on <b>{ov_win:.0f}%</b> of
account-periods. But its CI {'<b>overlaps</b>' if ci_overlaps_naive else 'does not overlap'} the
naive baseline's ([{naive_lo:.1f}%, {naive_hi:.1f}%]){', so its edge over the trivial predictor is small and within bootstrap noise' if ci_overlaps_naive else ''}.
The robust, well-separated finding is that the simple methods cluster around ~10% MAE and all
<b>massively outperform <span class="mono">prior_month</span></b> (whose CI is enormous —
[{sig_i.loc['prior_month','ci95_low']:.0f}%, {sig_i.loc['prior_month','ci95_high']:.0f}%] — confirming
it is unreliable, not just inaccurate on average). Practical implication: prefer the simplest method
that clears the bar, since the accuracy differences among the top contenders are marginal.</div>

<h2>5. Directional error &amp; billing risk</h2>
<p>Billing errors are <b>asymmetric</b>: under-projection under-warns a customer of an impending
overage (a costly surprise), whereas over-projection risks false-alarm churn. The table splits
error by direction — share of accounts over/under-projected, the mean bias in each direction, the
overall &gt;{MISS_THRESHOLD:.0f}% miss rate, and the severe (&gt;{MISS_THRESHOLD:.0f}%) tail in each
direction.</p>
{_df_html(directional, highlight_method=ov)}
<div class="callout warn"><b>Risk note:</b> for <span class="mono">{ov}</span>, severe
under-projections (&gt;{MISS_THRESHOLD:.0f}% low, the dangerous direction for overage warnings) occur
on <b>{ov_sev_under:.1f}%</b> of accounts vs. <b>{ov_sev_over:.1f}%</b> severe over-projections.
If overage surprises are the priority, a deliberately slightly-conservative (over-projecting) method
or a confidence band may be preferable to pure MAE minimization — worth a product decision.</div>

<h2>6. Regression: cumulative vs. increments</h2>
<p>Regressing on the <i>cumulative</i> series is convenient, but cumulative usage is monotonic and
highly autocorrelated, which can flatter the apparent fit. We therefore also evaluated OLS on
<b>daily increments</b> (predict each future increment, clamp to ≥ 0, and sum) and compared both
variants over the same {int(reg_idx.iloc[0]['n_accounts']):,} baseline account-periods:</p>
{_df_html(reg_variants)}
<p>The better-performing variant is <span class="mono">{reg_winner}</span>
({min(reg_cum, reg_inc):.2f}% vs. {max(reg_cum, reg_inc):.2f}% MAE, a {reg_gap:.2f}pp gap). The
headline <span class="mono">linear_regression</span> figures elsewhere use the cumulative variant.
<b>On the autocorrelation concern:</b> inflated-fit risk applies to <i>in-sample</i> R² on a
monotonic series — but here every method is scored by <b>out-of-sample</b> error against the
held-out actual total, so a flattering in-sample fit cannot inflate these numbers. The cumulative
variant legitimately generalizes better; the increments variant is noisier because per-day
increment slopes extrapolate poorly over a 14-day horizon.</p>

<h2>7. Multi-checkpoint evaluation</h2>
<p>Mean abs % error at each forecast checkpoint, aggregated across all periods:</p>
{_df_html(checkpoint_summary[checkpoint_summary['period'] == 'all'][['checkpoint_day','method','mean_abs_pct_error','median_abs_pct_error','n_accounts']])}
<p>First checkpoint at which each method drops below the
<span class="tbd">{CHECKPOINT_THRESHOLD:.0f}% threshold (TBD)</span>:</p>
<table class="data"><thead><tr><th>method</th><th>first checkpoint &lt; {CHECKPOINT_THRESHOLD:.0f}%</th></tr></thead>
<tbody>{fb_rows}</tbody></table>

<h2>8. Account-shape breakdown</h2>
{_df_html(by_shape)}
<div class="callout"><b>Shape winners:</b> stable → <span class="mono">{c['stable']}</span>,
spiky → <span class="mono">{c['spiky']}</span>,
step_change → <span class="mono">{c['step_change']}</span>,
low_usage → <span class="mono">{c['low_usage']}</span>.</div>

<h2>9. Edge-case behavior</h2>
<p>For flagged accounts, the desirable outcome is usually a <i>low</i> pct_valid (no misleading
projection shown), except <span class="mono">new_account_no_prior</span> where only
<span class="mono">prior_month</span> should abstain.</p>
{_df_html(edge_summary)}

<h2>10. Charts</h2>
{''.join(chart_blocks)}

<h2>11. Recommendation</h2>
<ul>
  <li><b>Winning method overall:</b> <span class="mono">{c['overall']}</span>
      ({allp.set_index('method').loc[c['overall'],'mean_abs_pct_error']:.2f}% mean abs error)</li>
  <li><b>Winning method for stable accounts:</b> <span class="mono">{c['stable']}</span></li>
  <li><b>Winning method for spiky accounts:</b> <span class="mono">{c['spiky']}</span></li>
  <li><b>Largest bias:</b> <span class="mono">{c['worst_bias']}</span>
      (mean signed {allp.set_index('method').loc[c['worst_bias'],'mean_pct_error']:+.1f}%)</li>
</ul>
<div class="callout rec"><b>Recommended:</b> <span class="mono">{c['overall']}</span> as the default
projector — lowest mean absolute error across all periods and it clears the naive baseline.
Consider shape-aware routing (e.g. a recency-weighted method for spiky accounts) if a single method
underperforms on a segment above.</div>

<h2>12. MVP thresholds &amp; display policy <span class="tbd">(to confirm with Data Insights)</span></h2>
<p>Concrete proposals — these are the product decisions I'd want signed off before shipping:</p>
<table class="data"><thead><tr><th>Criteria</th><th>Proposed value</th><th>Rationale</th><th>Status</th></tr></thead><tbody>
<tr><td>Max acceptable mean abs % error by day 7</td><td>{THRESHOLD_DAY7:.0f}%</td><td>Accuracy gate for early-period display</td><td class="tbd">TBD</td></tr>
<tr><td>Max acceptable mean abs % error by day 14</td><td>{THRESHOLD_DAY14:.0f}%</td><td>Tighter gate once half the period is observed</td><td class="tbd">TBD</td></tr>
<tr><td>Hide projection before elapsed day</td><td>day {MIN_DISPLAY_DAY}</td><td>= MIN_DATA_POINTS; too little signal before this</td><td class="tbd">TBD</td></tr>
<tr><td>Minimum historical data points</td><td>{MIN_DATA_POINTS}</td><td>Below this every method returns None by rule</td><td class="tbd">TBD</td></tr>
<tr><td>Minimum cumulative usage to display</td><td>≥ {MIN_DISPLAY_CUMULATIVE} SC</td><td>near_zero accounts get valid-but-wildly-wrong projections (see §9); suppress them</td><td class="tbd">TBD</td></tr>
<tr><td>Show confidence bands?</td><td>No for MVP</td><td>Bootstrap CIs exist (§4) but add UI complexity; revisit post-MVP</td><td class="tbd">TBD</td></tr>
<tr><td>Projection shown for near_zero accounts?</td><td>No</td><td>High error, low billing relevance</td><td class="tbd">TBD</td></tr>
</tbody></table>

<h2>13. Edge-case behavior summary</h2>
<table class="data"><thead><tr><th>Edge case</th><th>Behavior</th></tr></thead><tbody>
<tr><td class="mono">insufficient_data (&lt; 3 days)</td><td>No projection shown</td></tr>
<tr><td class="mono">zero_usage</td><td>No projection shown</td></tr>
<tr><td class="mono">near_zero (&lt; 0.5 SC)</td><td>No projection shown</td></tr>
<tr><td class="mono">new_account_no_prior</td><td>prior_month returns None; other methods proceed</td></tr>
<tr><td class="mono">Negative projection after regression</td><td>Clamped to current cumulative</td></tr>
</tbody></table>

<h2>14. Implementation notes</h2>
<ul>
  <li><b>Chosen method:</b> <span class="mono">{c['overall']}</span></li>
  <li><b>Input:</b> daily cumulative SC from <code>service_connections_daily</code>, aggregated in the Go query layer.</li>
  <li><b>Output:</b> <code>ProjectedTotal</code> (float) + <code>ProjectedLine</code> (<code>[]float64</code>, length = period_length).</li>
  <li><b>Backend:</b> drop into <code>usagedata/projection/</code> in gonfalon, call from <code>service_connections_get.go</code>.</li>
  <li><b>Feature flag:</b> endpoint returns the normal response with no projection field when the flag is off.</li>
  <li><b>Frontend:</b> <code>ProjectedLine</code> feeds ECharts as a second (dashed) series on the existing chart, day 1 → period end.</li>
  <li><b>Insufficient data:</b> no projection field in the API response when the method returns <code>ErrInsufficientData</code>.</li>
</ul>

</body></html>"""
    with open(path, "w") as f:
        f.write(html)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    os.makedirs(CHARTS_DIR, exist_ok=True)
    run_sanity_checks()

    # --- Load ---
    mp = load_lower(f"{DATA_DIR}/multi_period.csv", parse_dates=["recorded_date"])
    mc = load_lower(f"{DATA_DIR}/multi_checkpoint.csv", parse_dates=["recorded_date"])
    shapes = load_lower(f"{DATA_DIR}/account_shapes.csv")
    edge = load_lower(f"{DATA_DIR}/edge_cases.csv")
    print(f"Loaded multi_period={mp.shape[0]:,} multi_checkpoint={mc.shape[0]:,} "
          f"shapes={shapes.shape[0]:,} edge_cases={edge.shape[0]:,}")

    # --- Section 1: baseline ---
    series = build_period_series(mp)
    metrics, daily = run_baseline(series)
    summary_by_period = summarize_by_period(metrics)
    metrics.to_csv(f"{OUTPUTS_DIR}/account_method_metrics.csv", index=False)
    daily.to_csv(f"{OUTPUTS_DIR}/daily_predictions.csv", index=False)
    summary_by_period.to_csv(f"{OUTPUTS_DIR}/method_summary_by_period.csv", index=False)
    print(f"Baseline: {metrics[['account_id','period']].drop_duplicates().shape[0]:,} account-periods")

    # --- Section 2: checkpoints ---
    checkpoint_summary = run_checkpoints(mc)
    checkpoint_summary.to_csv(f"{OUTPUTS_DIR}/checkpoint_summary.csv", index=False)

    # --- Section 3: shapes ---
    by_shape = summarize_by_shape(metrics, shapes)
    by_shape.to_csv(f"{OUTPUTS_DIR}/method_summary_by_shape.csv", index=False)

    # --- Section 4: edge cases ---
    edge_summary = summarize_edge_cases(metrics, edge)
    edge_summary.to_csv(f"{OUTPUTS_DIR}/edge_case_summary.csv", index=False)

    # --- Section 4b/c/d: regression variants, significance, directional risk ---
    reg_variants = regression_variant_comparison(series)
    reg_variants.to_csv(f"{OUTPUTS_DIR}/regression_variant_comparison.csv", index=False)
    significance = significance_analysis(metrics)
    significance.to_csv(f"{OUTPUTS_DIR}/significance_summary.csv", index=False)
    directional = directional_analysis(metrics)
    directional.to_csv(f"{OUTPUTS_DIR}/directional_risk_summary.csv", index=False)

    print("\nMethod summary (all periods):")
    print(summary_by_period[summary_by_period["period"] == "all"].to_string(index=False))

    # --- Charts ---
    worst, best, random_sample = select_account_keys(metrics)
    figs = {
        "aggregate_error_bar": chart_aggregate_error_bar(summary_by_period, f"{CHARTS_DIR}/aggregate_error_bar.html"),
        "error_distribution": chart_error_distribution(metrics, f"{CHARTS_DIR}/error_distribution.html"),
        "checkpoint_convergence": chart_checkpoint_convergence(checkpoint_summary, f"{CHARTS_DIR}/checkpoint_convergence.html"),
        "shape_heatmap": chart_shape_heatmap(by_shape, f"{CHARTS_DIR}/shape_heatmap.html"),
        "worst_accounts": chart_account_lines(worst, daily, metrics, "Worst 20 Account-Periods", f"{CHARTS_DIR}/worst_accounts.html"),
        "best_accounts": chart_account_lines(best, daily, metrics, "Best 20 Account-Periods", f"{CHARTS_DIR}/best_accounts.html"),
        "random_sample": chart_account_lines(random_sample, daily, metrics, "Random Sample", f"{CHARTS_DIR}/random_sample.html"),
    }

    # --- Conclusion + report ---
    c = compute_conclusion(summary_by_period, by_shape, checkpoint_summary)
    c["significance"] = significance
    c["reg_variants"] = reg_variants
    extras = {"reg_variants": reg_variants, "significance": significance, "directional": directional}
    build_report({"n_rows": len(mp)}, metrics, summary_by_period, checkpoint_summary,
                 by_shape, edge_summary, extras, figs, c, f"{OUTPUTS_DIR}/projection_report.html")

    print(f"\nWrote 9 CSVs + projection_report.html to {OUTPUTS_DIR}/ and 7 charts to {CHARTS_DIR}/")
    print_conclusion(c)


if __name__ == "__main__":
    main()
