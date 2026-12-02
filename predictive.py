"""Predictive models: (1) next-month spend forecast vs budget, (2) next-month waste-risk watch list.

Both models are trained on an employee-month panel built from `usage_events` (features of month t, target in t+1).
Screens only call the cached functions at the bottom (`spend_forecast`, `waste_risk`) and draw the result.

Splits (always by time, never random). Months are labelled by the TARGET month (t+1):
  train target months 2026-01 .. 2026-08   (features from 2025-12 .. 2026-07)
  test  target months 2026-09 .. 2026-11   (features from 2026-08 .. 2026-10)
  final refit on all months, then predict 2026-12 from the 2026-11 features.
Anything learned from data (scalers, medians, the top-quartile cutoff, the decision threshold) is fitted on the
training part only.

--------------------------------------------------------------------------------------------------------------
1. Regression: spend forecast vs budget (next 3 months)
--------------------------------------------------------------------------------------------------------------
Target      employee token spend (cost_usd) h = 1, 2, 3 months after t (one model per horizon, direct forecasting,
            no recursion); employee predictions are summed to team level and, for the dashboard, to department x region.
            Forecast months: 2026-12, 2027-01, 2027-02, from the 2026-11 features. Budgets are flat per team, so the
            November budget is carried forward.
Features    (month t and earlier) log spend in t and t-1, requests, active days, share of agent runs, share of
            frontier-model requests, share of library-template requests, success rate, avg retries, months since the
            employee's adoption date, "after shared-library launch" flag (target month >= 2026-07), plus seniority,
            tech savviness, months in position / company, AI training, weekly hours, program (role) dummies.
            No plain time trend: company spend ramps up Dec-Jun and is flat afterwards, a trend learned on the ramp
            would over-forecast the flat test months.
Models      Ridge vs GradientBoostingRegressor (Huber loss, robust to runaway-agent spikes). Both predict the log
            change log1p(spend_t+1) - log1p(spend_t) and are back-transformed with a smearing factor fitted on the
            training residuals. The model with the lower team-level test MAE is kept
            (the choice is recorded in `Forecast.model_name`; with the shipped data see README for the scores).
Baseline    naive "same as this month" (README lists the scores). Dashboard error cards: MAPE and bias only.
Ramp-up     an employee's first active month as a target is kept: dropping those rows was tried and made the test
            scores worse (MAE 278 vs 269), and they are needed to forecast new adopters.
Interval    10th-90th percentile of relative test errors per horizon, at the level drawn (department x region).

--------------------------------------------------------------------------------------------------------------
2. Classification: who is likely to waste spend next month
--------------------------------------------------------------------------------------------------------------
Unit        employee-month with requests in t and t+1.
Label       1 if the avoidable-spend share in t+1 (excess cost of oversized models + runaway-agent cost + cost of
            retried attempts, capped at the request cost, divided by spend) is in the top quartile; the cutoff is the
            75th percentile over training target months only.
Features    same behaviour + profile features as the regression, plus the current avoidable share and the employee's
            segment (from `segments.py`; segments are fitted on the full period, a mild look-ahead that is accepted
            because they describe the employee's profile).
Not used    request-level `required_tier`/`model_tier` (they define `is_oversized`: leakage), `churned_next_2m`
            (26 positive rows).
Models      Logistic regression (standardised features, balanced class weights) vs RandomForestClassifier
            (balanced); the one with the higher test ROC AUC is kept.
Baseline    "stays in the top quartile": current share >= the same training cutoff.
Threshold   chosen on training data to maximise F1 (out-of-bag probabilities for the forest).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, f1_score, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_layer import load
from segments import SEGMENTS, employee_segments

SEED = 0
MODEL_VERSION = "2026-12-3m"    # part of the cache key: bump when a model or its result type changes
TRAIN_TARGETS = ("2026-01", "2026-08")      # inclusive, target month t+1
TEST_TARGETS = ("2026-09", "2026-11")
FORECAST_TARGET = "2026-12"
LIBRARY_LAUNCH = "2026-07"
TOP_QUARTILE = 0.75
SENIORITY_RANK = {"junior": 1, "mid": 2, "senior": 3, "manager": 4}

BEHAVIOUR = ["log_spend", "log_spend_prev", "log_requests", "active_days", "share_agent", "share_frontier",
             "share_library", "success_rate", "avg_retries", "months_since_adoption"]
PROFILE = ["seniority_rank", "tech_savviness", "months_in_position", "months_in_company", "received_ai_training",
           "weekly_work_hours", "hours_dev"]
LABELS = {
    "log_spend": "Spend this month", "log_spend_prev": "Spend last month", "log_requests": "AI requests",
    "active_days": "Active days", "share_agent": "Share of agent runs", "share_frontier": "Share of frontier model",
    "share_library": "Share of library templates", "success_rate": "Success rate", "avg_retries": "Avg retries",
    "months_since_adoption": "Months since adoption", "after_launch": "After library launch",
    "seniority_rank": "Seniority", "tech_savviness": "Tech savviness", "months_in_position": "Months in position",
    "months_in_company": "Months in company", "received_ai_training": "AI training",
    "weekly_work_hours": "Weekly hours", "hours_dev": "Hours away from 37 h", "avoidable_share": "Avoidable share now", "avoidable_share_prev": "Avoidable share last month",
    "avoidable_share_cum": "Avoidable share to date",
}


def _next_month(m: str) -> str:
    return str((pd.Period(m, "M") + 1))


def _prev_month(m: str) -> str:
    return str((pd.Period(m, "M") - 1))


# ----------------------------------------------------------------------------
# Panel
# ----------------------------------------------------------------------------
def build_panel(D: dict) -> pd.DataFrame:
    """Employee x month grid with behaviour features of month t and the t+1 targets (NaN where not yet observed).

    Columns `target_month`, `spend_next`, `avoid_share_next`, `active_next`; the last month (2026-11) has no target
    and is what the final model scores for 2026-12.
    """
    ev, emp = D["events"], D["employees"].copy()
    months = sorted(ev["month"].unique())
    ev = ev.assign(
        frontier=(ev["model_name"] == "Frontier").astype(float), library=ev["library_template_id"].notna().astype(float),
        agent=ev["is_agent_run"].astype(float), ok=ev["success"].astype(float),
        day=ev["timestamp"].dt.normalize())
    retry_cost = ev["cost_usd"] * ev["retry_count"] / (1 + ev["retry_count"])
    runaway_cost = np.where(ev["is_runaway"], ev["cost_usd"], 0.0)
    ev["avoidable"] = np.minimum(ev["cost_usd"], ev["excess_cost"] + runaway_cost + retry_cost)
    g = ev.groupby(["employee_id", "month"]).agg(
        spend=("cost_usd", "sum"), requests=("event_id", "count"), active_days=("day", "nunique"),
        share_agent=("agent", "mean"), share_frontier=("frontier", "mean"), share_library=("library", "mean"),
        success_rate=("ok", "mean"), avg_retries=("retry_count", "mean"), avoidable=("avoidable", "sum"))
    grid = pd.MultiIndex.from_product([emp["employee_id"], months], names=["employee_id", "month"])
    p = g.reindex(grid).reset_index()
    p[["spend", "requests", "active_days", "avoidable"]] = p[["spend", "requests", "active_days", "avoidable"]].fillna(0)
    p["avoid_share"] = (p["avoidable"] / p["spend"]).where(p["spend"] > 0)
    p = p.sort_values(["employee_id", "month"])
    by = p.groupby("employee_id")
    p["spend_prev"] = by["spend"].shift(1).fillna(0)
    p["spend_next"] = by["spend"].shift(-1)
    p["avoid_share_next"] = by["avoid_share"].shift(-1)
    p["active_next"] = by["requests"].shift(-1) > 0
    p["target_month"] = p["month"].map(_next_month)
    p.loc[p["spend_next"].isna(), "target_month"] = np.nan
    for c in ["share_agent", "share_frontier", "share_library", "success_rate", "avg_retries"]:
        p[c] = p[c].fillna(0)          # no requests this month -> zero shares (the request count says it is empty)
    p["avoidable_share"] = p["avoid_share"].fillna(0)
    p["avoidable_share_prev"] = p.groupby("employee_id")["avoidable_share"].shift(1).fillna(0)
    cum = p.groupby("employee_id")[["avoidable", "spend"]].cumsum()
    p["avoidable_share_cum"] = (cum["avoidable"] / cum["spend"].replace(0, np.nan)).fillna(0)
    p["log_spend"], p["log_spend_prev"] = np.log1p(p["spend"]), np.log1p(p["spend_prev"])
    p["log_requests"] = np.log1p(p["requests"])
    e = emp.copy()
    e["seniority_rank"] = e["seniority"].map(SENIORITY_RANK)
    e["received_ai_training"] = e["received_ai_training"].astype(float)
    e["hours_dev"] = (e["weekly_work_hours"] - 37).abs()
    for prog in sorted(e["program"].unique()):
        e[f"prog_{prog}"] = (e["program"] == prog).astype(float)
    keep = ["employee_id", "team_id", "employee_name", "job_title", "role", "region", "adoption_date",
            *PROFILE[:-1], "hours_dev"] + [c for c in e.columns if c.startswith("prog_")]
    p = p.merge(e[list(dict.fromkeys(keep))], on="employee_id")
    next_start = pd.PeriodIndex(p["month"], freq="M").to_timestamp(how="end") + pd.Timedelta(days=1)
    p["months_since_adoption"] = (next_start - p["adoption_date"]).dt.days / 30.4
    p["after_launch"] = (p["target_month"].fillna(FORECAST_TARGET) >= LIBRARY_LAUNCH).astype(float)
    return p.reset_index(drop=True)


def _split(p: pd.DataFrame):
    t = p["target_month"]
    train = p[t.between(*TRAIN_TARGETS)]
    test = p[t.between(*TEST_TARGETS)]
    final = p[p["month"] == _prev_month(FORECAST_TARGET)]
    return train, test, final


# ----------------------------------------------------------------------------
# 1. Regression
# ----------------------------------------------------------------------------
HORIZONS = (1, 2, 3)                        # months ahead
LAST_MONTH = "2026-11"                      # last month with data: forecasts start from its features


def _add_months(m: str, h: int) -> str:
    return str(pd.Period(m, "M") + h)


FORECAST_MONTHS = [_add_months(LAST_MONTH, h) for h in HORIZONS]      # 2026-12 .. 2027-02


@dataclass
class Forecast:
    model_name: str
    candidates: dict                 # name -> pooled team-level test MAE
    metrics: dict                    # MAPE, bias over the test months (all horizons pooled, team-month level)
    test: pd.DataFrame               # team_id, month, horizon, actual, predicted, budget_usd  (test target months)
    future: pd.DataFrame             # team_id, month, horizon, forecast, budget, vs_budget, over_budget


def _reg_features(p: pd.DataFrame) -> list[str]:
    return BEHAVIOUR + ["after_launch"] + PROFILE + [c for c in p.columns if c.startswith("prog_")]


def _fit_reg(kind: str, X: pd.DataFrame, y: np.ndarray):
    if kind == "Ridge (log spend)":
        m = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    else:
        m = GradientBoostingRegressor(loss="huber", n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8,
                                      random_state=SEED)
    z = np.log1p(y) - X["log_spend"].values        # log change vs this month (the naive forecast is "no change")
    m.fit(X, z)
    return m, float(np.mean(np.exp(z - m.predict(X))))      # smearing factor for the back-transform


def _predict_reg(model, smear, X) -> np.ndarray:
    return np.clip(np.expm1(model.predict(X) + X["log_spend"].values) * smear, 0, None)


def _horizon_frame(p: pd.DataFrame, h: int) -> pd.DataFrame:
    """Panel rows with the spend `h` months after the feature month as target `y`; employees who have adopted by then."""
    d = p.copy()
    d["y"] = d.groupby("employee_id")["spend"].shift(-h)
    d["target_month"] = d["month"].map(lambda m: _add_months(m, h))
    d["after_launch"] = (d["target_month"] >= LIBRARY_LAUNCH).astype(float)
    d["horizon"] = h
    return d[d["months_since_adoption"] + h - 1 > -1]


def _team_level(df: pd.DataFrame, pred, budgets: pd.DataFrame) -> pd.DataFrame:
    g = df.assign(pred=pred).groupby(["team_id", "target_month", "horizon"], as_index=False).agg(
        actual=("y", "sum"), predicted=("pred", "sum")).rename(columns={"target_month": "month"})
    return g.merge(budgets, on=["team_id", "month"], how="left")


def _scores(t: pd.DataFrame) -> dict:
    """MAPE and bias (signed: + means the forecast is too high) on team-month rows."""
    return dict(MAPE=float((np.abs(t["actual"] - t["predicted"]) / t["actual"]).mean()),
                bias=float((t["predicted"].sum() - t["actual"].sum()) / t["actual"].sum()))


def _forecast() -> Forecast:
    D = load()
    p = build_panel(D)
    feats = _reg_features(p)
    bud = D["budgets"]
    frames = {h: _horizon_frame(p, h) for h in HORIZONS}
    labelled = {h: f[f["y"].notna()] for h, f in frames.items()}
    tr = {h: f[f["target_month"].between(*TRAIN_TARGETS)] for h, f in labelled.items()}
    te = {h: f[f["target_month"].between(*TEST_TARGETS)] for h, f in labelled.items()}
    fitted, cand, tests = {}, {}, {}
    for kind in ("Ridge (log spend)", "Gradient boosting"):
        fitted[kind] = {h: _fit_reg(kind, tr[h][feats], tr[h]["y"].values) for h in HORIZONS}
        tests[kind] = pd.concat([_team_level(te[h], _predict_reg(*fitted[kind][h], te[h][feats]), bud)
                                 for h in HORIZONS])
        cand[kind] = float(np.abs(tests[kind]["actual"] - tests[kind]["predicted"]).mean())
    best = min(cand, key=cand.get)
    test = tests[best]

    # final refit on every labelled month, forecast the next 3 months from the last month's features
    last_bud = bud.sort_values("month").groupby("team_id")["budget_usd"].last()
    rows = []
    for h in HORIZONS:
        full = labelled[h]
        mf, sf = _fit_reg(best, full[feats], full["y"].values)
        fin = frames[h][frames[h]["month"] == LAST_MONTH]
        g = fin.assign(pred=_predict_reg(mf, sf, fin[feats])).groupby("team_id", as_index=False).agg(forecast=("pred", "sum"))
        g["month"], g["horizon"] = _add_months(LAST_MONTH, h), h
        rows.append(g)
    fut = pd.concat(rows, ignore_index=True)
    fut["budget"] = fut["team_id"].map(last_bud)
    fut["vs_budget"] = fut["forecast"] / fut["budget"] - 1
    fut["over_budget"] = fut["forecast"] > fut["budget"]
    return Forecast(best, cand, _scores(test), test, fut)


@st.cache_data(show_spinner="Training spend forecast…")
def spend_forecast(version: str = MODEL_VERSION) -> Forecast:
    return _forecast()


def forecast_scores(fc: Forecast, team_ids) -> dict:
    """Test-month MAPE and bias of the spend forecast, restricted to some teams (team-month level)."""
    t = fc.test[fc.test["team_id"].isin(team_ids)]
    return _scores(t) if len(t) > 2 else {}


def group_forecast(fc: Forecast, team_ids) -> pd.DataFrame:
    """Forecast summed from team level to (department, region): forecast, p10-p90 band, budget, per future month.

    The band is the 10th-90th percentile of the relative test errors of those groups, per horizon (it widens with it).
    """
    tm = load()["teams"][["team_id", "program", "region"]]
    tm = tm[tm["team_id"].isin(team_ids)]
    t = fc.test.merge(tm, on="team_id").groupby(["program", "region", "month", "horizon"], as_index=False)[
        ["actual", "predicted"]].sum()
    q = (t["actual"] / t["predicted"] - 1).groupby(t["horizon"]).quantile([0.10, 0.90]).unstack()
    g = fc.future.merge(tm, on="team_id").groupby(["program", "region", "month", "horizon"], as_index=False)[
        ["forecast", "budget"]].sum()
    g["lo"] = g["forecast"] * (1 + g["horizon"].map(q[0.10]))
    g["hi"] = g["forecast"] * (1 + g["horizon"].map(q[0.90]))
    g["over_budget"] = g["forecast"] > g["budget"]
    return g


# ----------------------------------------------------------------------------
# 2. Classification
# ----------------------------------------------------------------------------
@dataclass
class WasteRisk:
    model_name: str
    candidates: dict                 # name -> test ROC AUC
    metrics: dict                    # AUC, precision, recall, f1, threshold, cutoff, naive_*
    confusion: np.ndarray            # [[tn, fp], [fn, tp]] on test
    scores: pd.DataFrame             # one row per employee: risk for 2026-12 + profile
    drivers: pd.Series               # feature label -> effect (coefficient or permutation importance)
    driver_kind: str


CLS_BEHAVIOUR = [c for c in BEHAVIOUR if c != "months_since_adoption"] + [
    "avoidable_share", "avoidable_share_prev", "avoidable_share_cum"]


def _add_month_z(p: pd.DataFrame) -> pd.DataFrame:
    """Standardise behaviour columns across the employees active in the same month (`<col>_z`).

    Absolute levels shift when the shared library launches (Jul), which broke a pooled logistic model (test AUC ~0.54);
    "how does this person compare with peers this month" is stable. Uses only month-t data, nothing fitted over time.
    """
    p = p.copy()
    act = p["requests"] > 0
    for c in CLS_BEHAVIOUR:
        g = p[act].groupby("month")[c]
        z = (p[c] - g.transform("mean").reindex(p.index)) / g.transform("std").reindex(p.index)
        p[c + "_z"] = z.fillna(0)
    return p


def _cls_features(p: pd.DataFrame) -> list[str]:
    return ([c + "_z" for c in CLS_BEHAVIOUR] + ["months_since_adoption"] + PROFILE
            + [c for c in p.columns if c.startswith(("prog_", "seg_"))])


def _best_f1_threshold(y, prob) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[int(np.argmax([f1_score(y, prob >= t, zero_division=0) for t in grid]))])


def _waste_risk() -> WasteRisk:
    from sklearn.inspection import permutation_importance

    D = load()
    p = build_panel(D)
    p = _add_month_z(p)
    seg = employee_segments().set_index("employee_id")["segment"]
    p["segment"] = p["employee_id"].map(seg)
    for s in SEGMENTS:
        p[f"seg_{s}"] = (p["segment"] == s).astype(float)
    feats = _cls_features(p)
    train, test, final = _split(p)
    ok = lambda d: d[(d["requests"] > 0) & d["active_next"]]
    tr, te = ok(train), ok(test)
    cutoff = float(tr["avoid_share_next"].quantile(TOP_QUARTILE))       # training months only
    ytr, yte = (tr["avoid_share_next"] >= cutoff).astype(int), (te["avoid_share_next"] >= cutoff).astype(int)

    logit = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5))
    forest = RandomForestClassifier(n_estimators=400, min_samples_leaf=10, class_weight="balanced", oob_score=True,
                                    n_jobs=-1, random_state=SEED)
    models = {"Logistic regression": logit, "Random forest": forest}
    cand, probs = {}, {}
    for name, m in models.items():
        m.fit(tr[feats], ytr)
        probs[name] = m.predict_proba(te[feats])[:, 1]
        cand[name] = float(roc_auc_score(yte, probs[name]))
    best = max(cand, key=cand.get)
    m, prob = models[best], probs[best]
    ptrain = m.oob_decision_function_[:, 1] if best == "Random forest" else m.predict_proba(tr[feats])[:, 1]
    thr = _best_f1_threshold(ytr, ptrain)                                 # chosen on training data
    pred = prob >= thr
    naive = (te["avoidable_share"] >= cutoff).astype(int)
    metrics = dict(AUC=cand[best], precision=float(precision_score(yte, pred, zero_division=0)),
                   recall=float(recall_score(yte, pred)), F1=float(f1_score(yte, pred)), threshold=thr, cutoff=cutoff,
                   naive_AUC=float(roc_auc_score(yte, te["avoidable_share"])),
                   naive_precision=float(precision_score(yte, naive, zero_division=0)),
                   naive_recall=float(recall_score(yte, naive)), naive_F1=float(f1_score(yte, naive)),
                   base_rate=float(yte.mean()))
    conf = confusion_matrix(yte, pred, labels=[0, 1])

    # final refit on all labelled months, score everyone active in 2026-11 for 2026-12
    allk = ok(p[p["target_month"].between(TRAIN_TARGETS[0], TEST_TARGETS[1])])
    yall = (allk["avoid_share_next"] >= cutoff).astype(int)               # same cutoff: fixed on training months
    from sklearn.base import clone
    mf = clone(m).fit(allk[feats], yall)
    nov = final[final["requests"] > 0].copy()
    nov["risk"] = mf.predict_proba(nov[feats])[:, 1]
    nov["high_risk"] = nov["risk"] >= thr
    nov["segment"] = nov["employee_id"].map(seg)
    if best == "Logistic regression":
        drivers = pd.Series(mf[-1].coef_[0], index=feats)
        kind = "Logistic coefficient (scaled features)"
    else:
        imp = permutation_importance(m, te[feats], yte, scoring="roc_auc", n_repeats=10, random_state=SEED)
        drivers = pd.Series(imp.importances_mean, index=feats)
        kind = "Permutation importance (AUC drop)"
    drivers.index = [LABELS.get(i.removesuffix("_z"), i.replace("seg_", "Segment: ").replace("prog_", "Team: "))
                     for i in drivers.index]
    scores = nov[["employee_id", "employee_name", "job_title", "role", "region", "team_id", "segment", "risk",
                  "high_risk", "avoidable_share", "spend"]].rename(columns={"avoidable_share": "avoidable_now"})
    return WasteRisk(best, cand, metrics, conf, scores, drivers, kind)


@st.cache_data(show_spinner="Training waste-risk model…")
def waste_risk(version: str = MODEL_VERSION) -> WasteRisk:
    return _waste_risk()

