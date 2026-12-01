"""Difference-in-differences: which actions actually change cost efficiency and productivity?

Panel = employee x month (12 months). Outcomes:
  task_min       average hands-on minutes per task (productivity; lower = faster)
  log_cost_eff   log(successful AI tasks per $ of token cost)      (cost efficiency; higher = better)
  agent_time     average completion minutes of agent-assisted tasks (needs agent tasks before AND after)

Action 1 - start using agents: staggered adoption (first agent run month differs by employee).
           Callaway & Sant'Anna estimator, not-yet-treated employees as controls. Employees who start in
           months 1-2 have no pre-period and are dropped.
Action 2 - shared agent library launch (one date, everyone): exposure design. Low tech-savviness employees use
           templates most, so they are 'treated' vs high tech-savviness employees; two-way fixed effects.
           Month 8 (launch month) is dropped; pre = months 4-7, post = months 9-12. A placebo launch at month 6
           checks for pre-existing differences.
Training, tenure and weekly hours have no start date, so DiD cannot estimate them.
"""

import warnings

import numpy as np
import pandas as pd
import streamlit as st
from diff_diff import CallawaySantAnna, TwoWayFixedEffects

from data_layer import TIME_RECLAIM, load

LAUNCH_MONTH, MIN_FIRST_AGENT = 8, 3
OUTCOME_LABEL = {"task_min": "Avg task completion time", "log_cost_eff": "Cost efficiency",
                 "agent_time": "Avg task time with agents"}


@st.cache_data(show_spinner=False)
def did_panel() -> pd.DataFrame:
    D = load()
    ev, pr, emp, vol = D["events"].copy(), D["processes"], D["employees"], D["volume_emp"]
    months = sorted(ev["month"].unique())
    mi = {m: i + 1 for i, m in enumerate(months)}
    ev["t"] = ev["month"].map(mi)
    ev = ev.merge(pr[["process_id", "manual_minutes"]], on="process_id")
    saved = (ev["est_minutes_saved"] / TIME_RECLAIM / ev["manual_minutes"]).clip(upper=0.95)
    ev["comp_time"] = ev["manual_minutes"] * (1 - saved)            # completion time of an AI-assisted task
    g = ev.groupby(["employee_id", "t"]).agg(cost=("cost_usd", "sum"), ok=("success", "sum")).reset_index()
    g["cost_eff"] = g["ok"] / g["cost"]
    a = (ev[ev["is_agent_run"]].groupby(["employee_id", "t"])["comp_time"].mean().rename("agent_time").reset_index())
    h = vol.merge(pr[["process_id", "manual_minutes", "chat_time_saving", "agent_time_saving"]], on="process_id")
    h["t"] = h["month"].map(mi)
    h["hrs"] = (h["manual_runs"] * h["manual_minutes"]
                + h["ai_chat_runs"] * h["manual_minutes"] * (1 - h["chat_time_saving"])
                + h["agent_runs"] * h["manual_minutes"] * (1 - h["agent_time_saving"])) / 60
    hh = h.groupby(["employee_id", "t"]).agg(hrs=("hrs", "sum"), runs=("total_runs", "sum")).reset_index()
    hh["task_min"] = hh["hrs"] * 60 / hh["runs"]
    P = hh[hh["runs"] > 0].merge(g, on=["employee_id", "t"], how="left").merge(a, on=["employee_id", "t"], how="left")
    fa = ev[ev["is_agent_run"]].groupby("employee_id")["t"].min().rename("first_agent")
    e = emp.set_index("employee_id")[["program", "tech_savviness"]].join(fa)
    e["first_agent"] = e["first_agent"].fillna(0).astype(int)
    P = P.merge(e, left_on="employee_id", right_index=True)
    P["log_cost_eff"] = np.log(P["cost_eff"].where(P["cost_eff"] > 0))
    return P


def _summ(att, se, p):
    att, se, p = (float(np.ravel(v)[0]) for v in (att, se, p))
    return dict(att=att, lo=att - 1.96 * se, hi=att + 1.96 * se, p=p)


def _agents(P: pd.DataFrame, y: str):
    A = P[P["first_agent"] >= MIN_FIRST_AGENT].dropna(subset=[y]).copy()
    if A["employee_id"].nunique() < 15 or A["first_agent"].nunique() < 2:
        return None, None
    r = CallawaySantAnna(control_group="not_yet_treated", allow_unbalanced_panel=True).fit(
        A, outcome=y, unit="employee_id", time="t", first_treat="first_agent")
    s = r.aggregate("simple")
    es = r.aggregate("event_study").to_dataframe()[["event_time", "att", "se"]]
    base = float(A.loc[A["t"] < A["first_agent"], y].mean())      # treated employees' average before starting
    return dict(_summ(s.att, s.se, s.p_value), n=A["employee_id"].nunique(), base=base), es


def _library(P: pd.DataFrame, y: str):
    med = P.drop_duplicates("employee_id")["tech_savviness"].median()
    B = P[P["t"].between(4, 12) & (P["t"] != LAUNCH_MONTH)].copy()
    B["treat"] = (B["tech_savviness"] < med).astype(int)
    B["post"] = (B["t"] > LAUNCH_MONTH).astype(int)
    B = B.dropna(subset=[y])
    if B.groupby("treat")["employee_id"].nunique().min() < 8:
        return None, None, None
    est = TwoWayFixedEffects()
    r = est.fit(B, outcome=y, treatment="treat", post="post", unit="employee_id")
    es = TwoWayFixedEffects().fit(B, outcome=y, treatment="treat", unit="employee_id", time="t", event_study=True,
                                  reference_period=7, post_periods=[9, 10, 11, 12]).to_dataframe()[["event_time", "att", "se"]]
    pl = P[P["t"].between(3, 7)].copy()
    pl["treat"] = (pl["tech_savviness"] < med).astype(int)
    pl["post"] = (pl["t"] >= 6).astype(int)
    pl = pl.dropna(subset=[y])
    rp = TwoWayFixedEffects().fit(pl, outcome=y, treatment="treat", post="post", unit="employee_id")
    return dict(_summ(r.att, r.se, r.p_value), n=B["employee_id"].nunique()), es, _summ(rp.att, rp.se, rp.p_value)


@st.cache_data(show_spinner="Estimating difference-in-differences…")
def did_results(program: str | None = None) -> dict:
    """All estimates for one team (`program`, e.g. 'Lunar') or the whole company (None)."""
    P = did_panel()
    if program:
        P = P[P["program"] == program]
    out = dict(agents={}, agents_es={}, library={}, library_es={}, placebo={})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for y in ("task_min", "log_cost_eff"):
            try:
                out["agents"][y], out["agents_es"][y] = _agents(P, y)
            except Exception:
                out["agents"][y], out["agents_es"][y] = None, None
        for y in ("task_min", "log_cost_eff", "agent_time"):
            try:
                out["library"][y], out["library_es"][y], out["placebo"][y] = _library(P, y)
            except Exception:
                out["library"][y], out["library_es"][y], out["placebo"][y] = None, None, None
    return out


def pct_effect(log_att: float) -> float:
    """Effect on a log outcome as a % change."""
    return (np.exp(log_att) - 1) * 100


def significant(r: dict | None) -> bool:
    return bool(r) and (r["lo"] > 0 or r["hi"] < 0)
