"""Difference-in-differences recommended actions and event-study charts for the Team detail screen."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as ct
from data_layer import TIME_RECLAIM, usd
from did_analysis import LAUNCH_MONTH, did_results, pct_effect, significant

def _pick(team: dict | None, overall: dict | None):
    """Team-specific estimate when it is significant, else the company-wide one."""
    if team and significant(team):
        return team, "team estimate"
    return overall, "company-wide estimate"


def did_team(program: str, f: pd.DataFrame, people: pd.DataFrame, n_months: int, hourly: float):
    """Recommended actions for the selected team/regions with what each should deliver."""
    T, O = did_results(program), did_results(None)
    ag_t, ag_t_src = _pick(T["agents"]["task_min"], O["agents"]["task_min"])
    ag_c, _ = _pick(T["agents"]["log_cost_eff"], O["agents"]["log_cost_eff"])
    lb_c, lb_c_src = _pick(T["library"]["log_cost_eff"], O["library"]["log_cost_eff"])

    # action 1: employees still doing most work without agents
    target = people[people["adoption"] == "Not adopted"]
    runs_pm = target["total_runs"].sum() / max(n_months, 1)
    hours = runs_pm * abs(ag_t["att"]) / 60
    extra = target["spend"].sum() * (1 / (1 + pct_effect(ag_c["att"]) / 100) - 1)
    # action 2: employees whose AI work is mostly ad hoc (not on shared templates)
    src = f.groupby("employee_id")["source"].apply(lambda s: (s == "Ad hoc").mean())
    adhoc_ids = src[src >= 0.5].index
    adhoc_spend = f[f["employee_id"].isin(adhoc_ids)]["cost_usd"].sum()
    saving = adhoc_spend * (1 - 1 / (1 + pct_effect(lb_c["att"]) / 100))

    ct.block_title("Recommended actions",
                   "Where difference-in-differences says each action would pay off for this team and these regions.")
    ct.kpi_row([
        ct.Kpi(f"1 · Move {len(target)} non-adopters to agents", f"≈ {hours:,.0f} h / month",
               f"<b>Delivers:</b> tasks about {abs(ag_t['att']):.0f} min faster ({ag_t_src}; 95% CI "
               f"{ag_t['lo']:.0f} to {ag_t['hi']:.0f}), worth about {usd(hours * TIME_RECLAIM * hourly)} a month at "
               f"{TIME_RECLAIM:.0%} usable capacity.<br><b>Trade-off:</b> cost efficiency falls about "
               f"{abs(pct_effect(ag_c['att'])):.0f}%, roughly {usd(extra / max(n_months, 1))} more token spend a month.",
               delta_kind="neutral", tone="accent"),
        ct.Kpi(f"2 · Put {len(adhoc_ids)} ad hoc users on shared templates", f"≈ {usd(saving)} saved",
               f"<b>Delivers:</b> about {pct_effect(lb_c['att']):.0f}% more successful tasks per $ ({lb_c_src}; 95% CI "
               f"{pct_effect(lb_c['lo']):+.0f}% to {pct_effect(lb_c['hi']):+.0f}%) on {usd(adhoc_spend)} of their "
               f"ad hoc token spend.<br><b>Note:</b> no reliable change in task time, so pair with action 1 "
               "for speed.", delta_kind="neutral"),
    ])


def _event_chart(es: pd.DataFrame, title: str, log: bool, x_title: str, shift: int = 0, height: int = 300):
    d = es.dropna(subset=["se"]).copy()
    d["x"] = d["event_time"] - shift
    f = (lambda v: pct_effect(v)) if log else (lambda v: v)
    d["y"], d["lo"], d["hi"] = f(d["att"]), f(d["att"] - 1.96 * d["se"]), f(d["att"] + 1.96 * d["se"])
    ref = es[es["se"].isna()]
    if len(ref):
        d = pd.concat([d, pd.DataFrame({"x": ref["event_time"] - shift, "y": 0.0, "lo": 0.0, "hi": 0.0})])
    d = d.sort_values("x")
    fig = go.Figure()
    fig.add_scatter(x=pd.concat([d["x"], d["x"][::-1]]), y=pd.concat([d["hi"], d["lo"][::-1]]), fill="toself",
                    mode="lines", fillcolor="rgba(142,141,141,0.22)", line=dict(width=0), hoverinfo="skip",
                    showlegend=False)
    post = d["x"] >= (0 if shift == 0 else 1)
    fig.add_scatter(x=d["x"], y=d["y"], mode="lines", line=dict(color=ct.GREY_MID, width=2), showlegend=False,
                    hoverinfo="skip")
    fig.add_scatter(x=d["x"][~post], y=d["y"][~post], mode="markers", name="Before",
                    marker=dict(color=ct.GREY_DARK, size=8), hovertemplate="%{y:+.1f}<extra>before</extra>")
    fig.add_scatter(x=d["x"][post], y=d["y"][post], mode="markers", name="After",
                    marker=dict(color=ct.GREEN, size=9), hovertemplate="%{y:+.1f}<extra>after</extra>")
    fig.add_hline(y=0, line=dict(color=ct.GREY_LIGHT, dash="dot", width=1))
    fig.add_vline(x=-0.5 if shift == 0 else 0.5, line=dict(color=ct.GREY_DARK, dash="dot", width=1))
    fig.update_layout(title=title, margin=dict(t=60, b=100), legend=dict(y=-0.36, yanchor="top"))
    fig.update_xaxes(title=x_title, dtick=1)
    fig.update_yaxes(ticksuffix="%" if log else " min", title="Effect vs comparison group")
    return ct.style_fig(fig, height)


def did_charts():
    """Event-study charts (company-wide estimates): how outcomes move around each action."""
    R = did_results(None)
    ct.block_title("Difference-in-differences: effect of each action over time",
                   "Months before and after the action, compared with similar employees who had not taken it. "
                   "Company-wide estimates; the shaded band is the 95% confidence interval.")
    tab1, tab2 = st.tabs(["Start using agents", "Shared agent library"])
    with tab1:
        a, b = st.columns(2, gap="large")
        a.plotly_chart(_event_chart(R["agents_es"]["task_min"], "Task completion time, months around first agent use",
                                    False, "Months since first agent run"), width="stretch")
        b.plotly_chart(_event_chart(R["agents_es"]["log_cost_eff"], "Cost efficiency, months around first agent use",
                                    True, "Months since first agent run"), width="stretch")
    with tab2:
        a, b = st.columns(2, gap="large")
        a.plotly_chart(_event_chart(R["library_es"]["log_cost_eff"], "Cost efficiency, months around library launch",
                                    True, "Months since library launch", shift=LAUNCH_MONTH), width="stretch")
        b.plotly_chart(_event_chart(R["library_es"]["task_min"], "Task completion time, months around library launch",
                                    False, "Months since library launch", shift=LAUNCH_MONTH), width="stretch")
