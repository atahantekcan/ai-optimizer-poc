"""
Data access + the two core manager metrics.

  (a) Token cost & optimisation points   -> waste_breakdown()
  (b) Where agent adoption is needed     -> process_opportunity()

Screens should import from here instead of re-deriving numbers, so every page agrees.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
TIME_RECLAIM = 0.4  # share of saved minutes that becomes usable capacity (same assumption as the simulator)


@st.cache_data(show_spinner="Loading usage data…")
def load():
    ev = pd.read_csv(DATA / "usage_events.csv", parse_dates=["timestamp"], low_memory=False)
    ev["date"] = ev["timestamp"].dt.normalize()
    ev["month"] = ev["timestamp"].dt.to_period("M").astype(str)
    ev["total_tokens"] = ev["input_tokens"] + ev["output_tokens"]
    ev["excess_cost"] = (ev["cost_usd"] - ev["cost_if_right_sized_usd"]).clip(lower=0)
    ev["mode"] = np.where(ev["is_agent_run"], "Agent run", "Chat")
    ev["source"] = np.where(ev["library_template_id"].notna(), "Shared library", "Ad hoc")
    return dict(
        events=ev,
        employees=pd.read_csv(DATA / "employees.csv", parse_dates=["adoption_date"]),
        teams=pd.read_csv(DATA / "teams.csv"),
        roles=pd.read_csv(DATA / "roles.csv"),
        processes=pd.read_csv(DATA / "processes.csv"),
        library=pd.read_csv(DATA / "agent_library.csv"),
        accounts=pd.read_csv(DATA / "accounts.csv"),
        volume=pd.read_csv(DATA / "work_volume_monthly.csv"),
        volume_emp=pd.read_csv(DATA / "work_volume_employee_monthly.csv"),
        budgets=pd.read_csv(DATA / "budgets.csv"),
        models=pd.read_csv(DATA / "models.csv"),
    )


def usd(x: float, compact: bool = True) -> str:
    if compact and abs(x) >= 1e6:
        return f"${x / 1e6:,.1f}M"
    if compact and abs(x) >= 1e4:
        return f"${x / 1e3:,.0f}K"
    return f"${x:,.0f}"


def pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:.{digits}f}%"


def waste_breakdown(f: pd.DataFrame, library: pd.DataFrame) -> pd.DataFrame:
    """Optimisation levers with estimated avoidable spend.

    The levers overlap (one request can be oversized AND ad hoc), so they must not be summed.
    """
    over = f.loc[f["is_oversized"], "excess_cost"].sum()
    run = f.loc[f["is_runaway"], "cost_usd"].sum()
    # shared-library lever: ad hoc spend that a template would run at ~token_efficiency of the tokens
    eff = library.set_index("process_id")["token_efficiency"]
    adhoc = f[f["source"] == "Ad hoc"].groupby("process_id")["cost_usd"].sum()
    lib = (adhoc * (1 - eff.reindex(adhoc.index).fillna(1))).sum()
    # retries: cost of the failed attempts (retry multiplier) on successful + failed runs
    retry = (f["cost_usd"] * f["retry_count"] / (1 + f["retry_count"])).sum()
    return pd.DataFrame(
        [
            ("Oversized model", "Task sent to a bigger model than it needs", over, int(f["is_oversized"].sum())),
            ("Runaway agents", "Agent loops with abnormal step counts", run, int(f["is_runaway"].sum())),
            ("Ad hoc instead of shared agent", "Same workflow rebuilt per user vs library template", lib,
             int((f["source"] == "Ad hoc").sum())),
            ("Retries", "Re-runs after low-quality output", retry, int((f["retry_count"] > 0).sum())),
        ],
        columns=["lever", "what", "avoidable_usd", "requests"],
    )


def process_opportunity(vol: pd.DataFrame, proc: pd.DataFrame, ev: pd.DataFrame, roles: pd.DataFrame,
                        n_months: int) -> pd.DataFrame:
    """Per process: how much work is still manual / chat-only, and what moving it to agents is worth.

    addressable hours (x TIME_RECLAIM) = manual runs        x minutes x agent time-saving x suitability
                      + chat-only runs     x minutes x (agent saving - chat saving) x suitability
    `n_months` converts the selected period into a per-month figure.
    """
    g = vol.groupby("process_id")[["manual_runs", "ai_chat_runs", "agent_runs", "total_runs"]].sum()
    d = proc.set_index("process_id").join(g, how="inner").join(roles.set_index("role")["hourly_cost_usd"], on="role")
    d["manual_share"] = d["manual_runs"] / d["total_runs"]
    d["chat_share"] = d["ai_chat_runs"] / d["total_runs"]
    d["agent_share"] = d["agent_runs"] / d["total_runs"]
    d["hours_manual"] = d["manual_runs"] * d["manual_minutes"] * d["agent_time_saving"] * d["agent_suitability"] / 60
    d["hours_chat"] = (d["ai_chat_runs"] * d["manual_minutes"]
                       * (d["agent_time_saving"] - d["chat_time_saving"]).clip(lower=0)
                       * d["agent_suitability"] / 60)
    d["addressable_hours"] = d["hours_manual"] + d["hours_chat"]
    d["addressable_hours"] *= TIME_RECLAIM
    d["value_usd"] = d["addressable_hours"] * d["hourly_cost_usd"]
    agent_cost = ev[ev["is_agent_run"]].groupby("process_id")["cost_usd"].median()
    d["agent_run_cost"] = agent_cost.reindex(d.index).fillna(agent_cost.median())
    d["agent_cost_usd"] = (d["manual_runs"] + d["ai_chat_runs"]) * d["agent_suitability"] * d["agent_run_cost"]
    d["net_value_usd"] = d["value_usd"] - d["agent_cost_usd"]
    per_month = ["addressable_hours", "value_usd", "agent_cost_usd", "net_value_usd"]
    d[[c + "_pm" for c in per_month]] = d[per_month] / max(n_months, 1)
    return d.reset_index().sort_values("net_value_usd", ascending=False)


# ----------------------------------------------------------------------------
# Time spent, workflow steps, employees, adoption bands
# ----------------------------------------------------------------------------
ADOPTION_BANDS = ["Not adopted", "Developing", "High adoption"]
NOT_ADOPTED_BELOW, HIGH_ADOPTION_FROM = 0.20, 0.40   # share of an employee's work done with agents


def adoption_band(share):
    """<20% of work done with agents = not adopted; 20-40% = developing; 40%+ = high adoption."""
    return np.where(share < NOT_ADOPTED_BELOW, "Not adopted",
                    np.where(share < HIGH_ADOPTION_FROM, "Developing", "High adoption"))


def hands_on_hours(vol: pd.DataFrame, proc: pd.DataFrame) -> pd.DataFrame:
    """Add human hands-on hours to a work-volume table (team- or employee-level).

    manual run = full manual_minutes; AI-chat / agent runs = manual_minutes x (1 - time saving).
    """
    p = proc[["process_id", "process_name", "journey_stage", "manual_minutes", "chat_time_saving",
              "agent_time_saving"]]
    d = vol.merge(p, on="process_id")
    d["hours_manual"] = d["manual_runs"] * d["manual_minutes"] / 60
    d["hours_chat"] = d["ai_chat_runs"] * d["manual_minutes"] * (1 - d["chat_time_saving"]) / 60
    d["hours_agent"] = d["agent_runs"] * d["manual_minutes"] * (1 - d["agent_time_saving"]) / 60
    d["hours_total"] = d[["hours_manual", "hours_chat", "hours_agent"]].sum(axis=1)
    return d


def monthly_time_per_task(vol: pd.DataFrame, proc: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """Average hands-on minutes per task, by month and team (role)."""
    d = hands_on_hours(vol, proc).merge(teams[["team_id", "role"]], on="team_id")
    g = d.groupby(["month", "role"], as_index=False)[["hours_total", "total_runs"]].sum()
    g["avg_minutes"] = g["hours_total"] * 60 / g["total_runs"]
    return g


def step_summary(vol: pd.DataFrame, f: pd.DataFrame, proc: pd.DataFrame) -> pd.DataFrame:
    """Per workflow step: total hands-on hours (by how it was done) and token cost (agent vs chat)."""
    h = hands_on_hours(vol, proc).groupby(["process_id", "process_name", "journey_stage"], as_index=False)[
        ["hours_manual", "hours_chat", "hours_agent", "hours_total", "manual_runs", "ai_chat_runs", "agent_runs",
         "total_runs"]].sum()
    c = f.pivot_table(index="process_id", columns="mode", values="cost_usd", aggfunc="sum", fill_value=0)
    c = c.rename(columns={"Agent run": "cost_agent", "Chat": "cost_chat"}).reindex(columns=["cost_agent", "cost_chat"],
                                                                                    fill_value=0)
    h = h.merge(c, left_on="process_id", right_index=True, how="left").fillna({"cost_agent": 0, "cost_chat": 0})
    h["cost_total"] = h["cost_agent"] + h["cost_chat"]
    h["agent_share"] = h["agent_runs"] / h["total_runs"]
    h["cost_per_ai_run"] = h["cost_total"] / (h["ai_chat_runs"] + h["agent_runs"]).replace(0, np.nan)
    return h.sort_values("process_id").reset_index(drop=True)


def employee_summary(f: pd.DataFrame, vol_emp: pd.DataFrame, emp: pd.DataFrame) -> pd.DataFrame:
    """Per employee: cost & usage, share of work done with agents, adoption band.

    `emp` is already filtered to the selected team/regions; `vol_emp` and `f` to the period.
    """
    w = vol_emp[vol_emp["employee_id"].isin(emp["employee_id"])].groupby("employee_id")[
        ["manual_runs", "ai_chat_runs", "agent_runs", "total_runs"]].sum()
    e = f.groupby("employee_id").agg(
        spend=("cost_usd", "sum"), requests=("event_id", "count"), tokens=("total_tokens", "sum"),
        retries=("retry_count", "sum"), avoidable=("excess_cost", "sum"), value=("est_value_usd", "sum"),
        successful=("success", "sum"))
    out = emp.set_index("employee_id")[["employee_name", "job_title", "role", "region", "team_id"]].join(w).join(e)
    out = out.fillna({c: 0 for c in e.columns})
    out["agent_share"] = (out["agent_runs"] / out["total_runs"]).fillna(0)
    out["adoption"] = adoption_band(out["agent_share"])
    out["cost_per_request"] = out["spend"] / out["requests"].replace(0, np.nan)
    return out.reset_index().sort_values("spend", ascending=False)


# ----------------------------------------------------------------------------
# Drivers: how cost / time relate to who the user is
# ----------------------------------------------------------------------------
SENIORITY_RANK = {"junior": 1, "mid": 2, "senior": 3, "manager": 4}
OUTCOME_METRICS = {
    "cost": "Token spend",
    "hours": "Time spent (hands-on hours)",
}
NUMERIC_DESCRIPTORS = {
    "seniority_rank": "Seniority (junior=1 … manager=4)",
    "tech_savviness": "Tech savviness (0–1)",
    "activity_level": "Activity level (work intensity)",
    "tenure_months": "Months since agent adoption date",
    "agent_share": "Share of work done with agents",
}


def employee_features(f: pd.DataFrame, vol_emp: pd.DataFrame, emp: pd.DataFrame, proc: pd.DataFrame,
                      asof: str = "2026-11-30") -> pd.DataFrame:
    """One row per employee: outcomes (cost, time) and descriptors (role, seniority, savviness …).

    """
    v = vol_emp[vol_emp["employee_id"].isin(emp["employee_id"])]
    h = hands_on_hours(v, proc).groupby("employee_id")[["hours_total", "total_runs", "agent_runs"]].sum()
    s = f.groupby("employee_id")["cost_usd"].sum().rename("cost")
    d = emp.set_index("employee_id").join(h).join(s)
    d = d[(d["cost"] > 0) & (d["total_runs"] > 0)].copy()
    d["hours"] = d["hours_total"]
    d["agent_share"] = d["agent_runs"] / d["total_runs"]
    d["seniority_rank"] = d["seniority"].map(SENIORITY_RANK)
    d["tenure_months"] = (pd.Timestamp(asof) - d["adoption_date"]).dt.days / 30.4
    d["team"] = d["program"] + " · " + d["role"]
    return d.reset_index()


def driver_correlations(d: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of each descriptor (rows) with each outcome (columns).

    Categorical descriptors (team, region) are one-hot encoded: 'Is Lunar' etc.
    """
    X = d[list(NUMERIC_DESCRIPTORS)].rename(columns=NUMERIC_DESCRIPTORS)
    for col, prefix in (("program", "Team"), ("region", "Region")):
        for val in sorted(d[col].unique()):
            X[f"{prefix}: {val}"] = (d[col] == val).astype(float)
    X = X.loc[:, X.nunique() > 1]
    Y = d[list(OUTCOME_METRICS)].rename(columns=OUTCOME_METRICS)
    return pd.DataFrame({y: X.apply(lambda c: c.corr(Y[y])) for y in Y})


def cost_efficiency_by_month(f: pd.DataFrame, by: str) -> pd.DataFrame:
    """Cost efficiency = successful AI tasks / token cost (successful tasks per $), per month and `by`."""
    g = f.groupby(["month", by]).agg(tasks=("success", "sum"), cost=("cost_usd", "sum")).reset_index()
    g["efficiency"] = g["tasks"] / g["cost"]
    return g
