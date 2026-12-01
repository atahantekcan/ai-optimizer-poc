"""KPI card rows shared by the Overview and Team detail screens (so both always agree)."""

import pandas as pd

import theme as ct
from data_layer import pct, usd


def cost_cards(f: pd.DataFrame, bud: pd.DataFrame, wb: pd.DataFrame):
    spend = f["cost_usd"].sum()
    by_month = f.groupby("month")["cost_usd"].sum()
    last = by_month.index[-1]
    prev = by_month.index[-2] if len(by_month) > 1 else None
    mom = f"{(by_month[last] / by_month[prev] - 1) * 100:+.0f}% vs {prev}" if prev else ""
    budget = bud["budget_usd"].sum()
    value = f["est_value_usd"].sum()
    avoid = wb.loc[wb.lever.isin(["Oversized model", "Runaway agents"]), "avoidable_usd"].sum()
    ct.kpi_row([
        ct.Kpi("Token spend", usd(spend), f"{usd(by_month[last])} in {last}  ·  {mom}".strip(" ·"),
               bad_if_up=True, tone="dark"),
        ct.Kpi("Budget used", pct(spend / budget) if budget else "–",
               f"{usd(abs(spend - budget))} {'over' if spend > budget else 'under'} budget" if budget else "",
               delta_kind="bad" if spend > budget else "good"),
        ct.Kpi("Avoidable spend", usd(avoid), "oversized models + runaway agents", delta_kind="neutral"),
        ct.Kpi("Cost per active user / month", usd(spend / f.groupby("month")["employee_id"].nunique().sum()),
               delta_kind="neutral"),
        ct.Kpi("Est. value per $1 of tokens", f"${value / spend:,.0f}", "from minutes saved × loaded hourly cost",
               delta_kind="neutral"),
    ])


def adoption_cards(vol: pd.DataFrame, opp: pd.DataFrame):
    tot = vol[["manual_runs", "ai_chat_runs", "agent_runs"]].sum()
    allruns = tot.sum()
    ct.kpi_row([
        ct.Kpi("Work done with agents", pct(tot.agent_runs / allruns), f"{tot.agent_runs:,.0f} of {allruns:,.0f} runs",
               delta_kind="neutral", tone="accent"),
        ct.Kpi("Still fully manual", pct(tot.manual_runs / allruns), f"{tot.manual_runs:,.0f} runs",
               delta_kind="neutral"),
        ct.Kpi("Addressable hours / month", f"{opp['addressable_hours_pm'].sum():,.0f}h",
               "if suited processes moved to agents", delta_kind="neutral"),
        ct.Kpi("Net value / month", usd(opp["net_value_usd_pm"].sum()), "after agent token cost", delta_kind="good"),
    ])
