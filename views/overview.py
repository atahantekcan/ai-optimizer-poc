"""Screen 1 - Executive overview: token cost & optimisation, and agent adoption opportunities."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import theme as ct
from data_layer import (cost_efficiency_by_month, driver_correlations, employee_features, load,
                        monthly_time_per_task, pct, process_opportunity, usd, waste_breakdown)
from kpis import adoption_cards, cost_cards
from predictive import FORECAST_TARGET, forecast_scores, spend_forecast

D = load()
ev, teams, procs = D["events"], D["teams"], D["processes"]

# ----------------------------------------------------------------------------
# Filters
# ----------------------------------------------------------------------------
st.sidebar.markdown("### Filters")
months = sorted(ev["month"].unique())
m0, m1 = st.sidebar.select_slider("Period", options=months, value=(months[0], months[-1]))
roles_sel = st.sidebar.multiselect("Team", list(ct.ROLE_COLORS), default=list(ct.ROLE_COLORS),
                                   format_func=ct.role_label)
regions_sel = st.sidebar.multiselect("Region", sorted(teams["region"].unique()),
                                     default=sorted(teams["region"].unique()))
st.sidebar.caption("Simulated data · 220 employees · Dec 2025 – Nov 2026")

in_period = lambda s: (s >= m0) & (s <= m1)
f = ev[in_period(ev["month"]) & ev["role"].isin(roles_sel) & ev["region"].isin(regions_sel)]
scope_teams = teams[teams["role"].isin(roles_sel) & teams["region"].isin(regions_sel)]
vol = D["volume"][in_period(D["volume"]["month"]) & D["volume"]["team_id"].isin(scope_teams["team_id"])]
bud = D["budgets"][in_period(D["budgets"]["month"]) & D["budgets"]["team_id"].isin(scope_teams["team_id"])]
if f.empty:
    st.warning("No data for the selected filters.")
    st.stop()
n_months = f["month"].nunique()

ct.header(
    "Where our AI tokens go, and where agents should go next",
    "A single view for Lunar, Orbit and Galaxy leadership: control token spend, and find the "
    "processes where agent adoption pays back the most.",
    eyebrow="Executive overview",
)

# ----------------------------------------------------------------------------
# 01 · Token cost & optimisation
# ----------------------------------------------------------------------------
ct.section("01", "Token cost & optimisation", "Where can we spend less for the same outcome?")
wb = waste_breakdown(f, D["library"])
spend = f["cost_usd"].sum()
cost_cards(f, bud, wb)

c1, c2 = st.columns(2, gap="large")
with c1:
    m = f.groupby(["month", "role"], as_index=False)["cost_usd"].sum()
    m["team"] = m["role"].map(ct.role_label)
    fig = px.bar(m, x="month", y="cost_usd", color="team", color_discrete_map=ct.ROLE_COLORS_BY_LABEL,
                 title="Monthly token spend by team", labels={"cost_usd": "", "month": "", "team": ""},
                 category_orders={"team": [ct.role_label(r) for r in ct.ROLE_COLORS]})
    b = bud.groupby("month")["budget_usd"].sum().reset_index()
    fig.add_trace(go.Scatter(x=b["month"], y=b["budget_usd"], name="Budget", mode="lines",
                             line=dict(color=ct.DANGER, width=2, dash="dot")))
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_layout(margin=dict(t=60, b=70), legend=dict(y=-0.14, yanchor="top"))
    st.plotly_chart(ct.style_fig(fig, 400), width="stretch")

with c2:
    t = monthly_time_per_task(vol, procs, teams)
    t = t[t["role"].isin(roles_sel)]
    vol_by_month = t.groupby("month")["total_runs"].sum()
    fig = go.Figure()
    vt = t.groupby(["month", "role"], as_index=False)["total_runs"].sum()
    for role in ct.ROLE_COLORS:
        r = vt[vt["role"] == role]
        if r.empty:
            continue
        fig.add_bar(x=r["month"], y=r["total_runs"], name=ct.role_label(role) + " · tasks", yaxis="y2",
                    marker_color=ct.ROLE_COLORS[role], opacity=0.28, showlegend=False,
                    hovertemplate="%{y:,.0f} tasks<extra>" + ct.role_label(role) + "</extra>")
    for role in ct.ROLE_COLORS:
        r = t[t["role"] == role]
        if r.empty:
            continue
        fig.add_scatter(x=r["month"], y=r["avg_minutes"], name=ct.role_label(role), mode="lines+markers",
                        line=dict(color=ct.ROLE_COLORS[role], width=3), marker=dict(size=7),
                        hovertemplate="%{y:.0f} min / task<extra>" + ct.role_label(role) + "</extra>")
    fig.update_layout(
        title="Avg time spent per task by team",
        yaxis=dict(title="Minutes per task", rangemode="tozero"),
        yaxis2=dict(overlaying="y", side="right", showgrid=False, visible=False,
                    range=[0, vol_by_month.max() * 2.6]),
        barmode="stack", margin=dict(t=60, b=70), legend=dict(y=-0.14, yanchor="top"),
    )
    st.plotly_chart(ct.style_fig(fig, 400), width="stretch")
    st.caption("Hands-on minutes per task: manual runs take the full process time, AI-assisted runs "
               "take time × (1 − saving). Lines fall as more work moves to chat and agents. "
               "Pale bars (same team colours) show tasks completed per month.")

ct.block_title("Cost efficiency over time",
               "Successful AI tasks per $ of token spend, by team. Higher means more accepted work per dollar.")
ce = cost_efficiency_by_month(f, "role")
fig = go.Figure()
for role in ct.ROLE_COLORS:
    r = ce[ce["role"] == role]
    if r.empty:
        continue
    fig.add_scatter(x=r["month"], y=r["efficiency"], name=ct.role_label(role), mode="lines+markers",
                    line=dict(color=ct.ROLE_COLORS[role], width=3), marker=dict(size=7),
                    hovertemplate="%{y:.2f} tasks per $<extra>" + ct.role_label(role) + "</extra>")
fig.update_yaxes(title="Successful tasks per $", rangemode="tozero")
fig.update_layout(margin=dict(t=10, b=70), legend=dict(y=-0.2, yanchor="top"))
st.plotly_chart(ct.style_fig(fig, 340), width="stretch")

ct.block_title("Optimisation levers", "Estimated avoidable spend by lever. Levers overlap, so they are not additive.")
wt = pd.concat([waste_breakdown(f[f["role"] == r], D["library"]).assign(role=r) for r in ct.ROLE_COLORS
                if (f["role"] == r).any()])
wt["team"] = wt["role"].map(ct.role_label)
order = wb.sort_values("avoidable_usd")["lever"].tolist()
fig = px.bar(wt, x="avoidable_usd", y="lever", color="team", orientation="h", barmode="stack",
             color_discrete_map=ct.ROLE_COLORS_BY_LABEL, labels={"avoidable_usd": "", "lever": "", "team": ""},
             category_orders={"lever": order, "team": [ct.role_label(r) for r in ct.ROLE_COLORS]},
             hover_data={"what": True, "requests": ":,", "avoidable_usd": ":$,.0f"})
for _, row in wb.iterrows():
    fig.add_annotation(x=row["avoidable_usd"], y=row["lever"], text=usd(row["avoidable_usd"]), showarrow=False,
                       xanchor="left", xshift=6, font=dict(size=12, color=ct.TEXT_MID))
fig.update_layout(bargap=0.5, margin=dict(t=10, b=60), legend=dict(y=-0.2, yanchor="top"))
fig.update_xaxes(visible=False, range=[0, wb["avoidable_usd"].max() * 1.15])
fig.update_yaxes(gridcolor=ct.BG)
st.plotly_chart(ct.style_fig(fig, 300), width="stretch")

run = f[f["is_runaway"]]
if len(run):
    ct.insight(f"<b>{len(run):,} runaway agent runs</b> account for <b>{pct(run['cost_usd'].sum() / spend)}</b> of spend "
               f"({usd(run['cost_usd'].sum())}). They concentrate in "
               f"<b>{run.groupby('process_name')['cost_usd'].sum().idxmax()}</b>.", warn=True)

# ----------------------------------------------------------------------------
# 02 · Agent adoption opportunities
# ----------------------------------------------------------------------------
ct.section("02", "Agent adoption opportunities", "Which processes should move to agents next?")
opp = process_opportunity(vol, procs, f, D["roles"], n_months)
adoption_cards(vol, opp)

mix = vol.merge(teams[["team_id", "role"]], on="team_id").groupby("role")[["manual_runs", "ai_chat_runs", "agent_runs"]].sum()
mix = mix.div(mix.sum(axis=1), axis=0).reset_index().melt("role", var_name="how", value_name="share")
mix["how"] = mix["how"].map({"manual_runs": "Manual", "ai_chat_runs": "AI chat", "agent_runs": "Agent"})
mix["team"] = mix["role"].map(ct.role_label)
fig = px.bar(mix, x="share", y="team", color="how", orientation="h", barmode="stack",
             title="How work gets done", labels={"share": "", "team": "", "how": ""},
             category_orders={"how": ["Manual", "AI chat", "Agent"], "team": [ct.role_label(r) for r in ct.ROLE_COLORS]},
             color_discrete_map=ct.MODE_COLORS, text=mix["share"].map(lambda x: f"{x:.0%}"))
fig.update_traces(textposition="inside", insidetextanchor="middle")
fig.update_xaxes(tickformat=".0%")
fig.update_yaxes(gridcolor=ct.BG, autorange="reversed")
st.plotly_chart(ct.style_fig(fig, 280), width="stretch")

ct.block_title("Top 10 processes by net value of moving to agents",
               "Net of agent token cost, per month. Ranked by value; “Agent fit” is how well the process suits agentic automation (0–1).")
show = opp.head(10).assign(team=lambda d: d["role"].map(ct.PROGRAM_OF_ROLE),
                          addressable_hours_pm=lambda d: d["addressable_hours_pm"].round(0),
                          net_value_usd_pm=lambda d: d["net_value_usd_pm"].round(0))[
    ["process_name", "team", "total_runs", "manual_share", "agent_share", "agent_suitability",
     "addressable_hours_pm", "net_value_usd_pm"]]
st.dataframe(
    show, hide_index=True, width="stretch",
    column_config={
        "process_name": "Process", "team": "Team",
        "total_runs": st.column_config.NumberColumn("Runs", format="localized"),
        "manual_share": st.column_config.ProgressColumn("Manual", format="percent", min_value=0, max_value=1),
        "agent_share": st.column_config.ProgressColumn("Agent", format="percent", min_value=0, max_value=1),
        "agent_suitability": st.column_config.NumberColumn("Agent fit", format="%.2f"),
        "addressable_hours_pm": st.column_config.NumberColumn("Hours / mo", format="localized"),
        "net_value_usd_pm": st.column_config.NumberColumn("Net value / mo", format="dollar"),
    },
)
top1 = opp.iloc[0]
ct.insight(f"<b>{top1['process_name']}</b> ({ct.PROGRAM_OF_ROLE[top1['role']]}) is the largest single opportunity: "
           f"<b>{pct(top1['manual_share'])}</b> of runs are still manual and only <b>{pct(top1['agent_share'])}</b> use an agent, "
           f"worth about <b>{usd(top1['net_value_usd_pm'])}</b> a month net of token cost.")

# ----------------------------------------------------------------------------
# 03 · What drives cost and time?
# ----------------------------------------------------------------------------
ct.section("03", "What drives cost and time?", "How do user characteristics relate to cost and time spent?")
vol_emp = D["volume_emp"][in_period(D["volume_emp"]["month"])]
scope_emp = D["employees"][D["employees"]["team_id"].isin(scope_teams["team_id"])]
feat = employee_features(f, vol_emp, scope_emp, procs)
if len(feat) < 10:
    st.info("Too few employees in this selection for a meaningful correlation analysis.")
else:
    corr = driver_correlations(feat)
    corr = corr[~corr.index.str.startswith(("Team:", "Region:"))]   # team / region are not offered here
    chosen = st.multiselect("User characteristics (rows)", list(corr.index), default=list(corr.index),
                            key="corr_rows")
    z = corr.loc[chosen] if chosen else corr
    fig = go.Figure(go.Heatmap(
        z=z.values, x=[c.split(" (")[0] for c in z.columns], y=z.index, zmin=-1, zmax=1,
        colorscale=[[0, ct.BLACK], [0.5, ct.WHITE], [1, ct.GREEN]], xgap=3, ygap=3,
        text=np.round(z.values, 2), texttemplate="%{text:+.2f}", textfont=dict(size=12),
        colorbar=dict(title="r", thickness=10, len=0.8), hovertemplate="%{y}<br>%{x}: r = %{z:+.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", gridcolor=ct.BG)
    fig.update_xaxes(side="top", gridcolor=ct.BG)
    fig.update_layout(title="Correlation of user characteristics with cost and time",
                      margin=dict(t=110, l=8, r=8, b=8))
    st.plotly_chart(ct.style_fig(fig, 120 + 38 * len(z)), width="stretch")
    st.caption("Pearson r across employees (−1 to +1). Green = rises together, black = moves in opposite "
               "directions. Correlation is not causation; "
               "causal analysis is Phase 2.")
    row, col = corr.stack().abs().idxmax()
    r = corr.loc[row, col]
    ct.insight(f"Strongest relationship in this selection: <b>{row}</b> vs <b>{col.lower()}</b> "
               f"(r = <b>{r:+.2f}</b>). Time spent is hands-on hours "
               "(manual runs at full time, AI runs reduced by the time saving).")

# ----------------------------------------------------------------------------
# 04 · Spend forecast vs budget
# ----------------------------------------------------------------------------
ct.section("04", "Spend forecast vs budget", "Which teams will go over their token budget next month?")
fc = spend_forecast()
show_pred = st.toggle("Show predictions", value=True, key="show_pred")
scope_ids = scope_teams["team_id"].tolist()
act = ev.groupby(["team_id", "month"])["cost_usd"].sum().unstack(fill_value=0)
last_m = act.columns[-1]
ranked = act.reindex(scope_ids).fillna(0)[last_m].sort_values(ascending=False).index.tolist()
pick_teams = st.multiselect("Teams in chart", ranked, default=ranked[:5])
dec = fc.december[fc.december["team_id"].isin(scope_ids)]
TEAM_LINES = [ct.BLACK, ct.GREEN, ct.GREY_MID, ct.GREY_DARK, ct.GREEN_FILL, ct.GREY_LIGHT]


def _rgba(hex_, a):
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def forecast_chart():
    fig = go.Figure()
    tm = fc.team_months[fc.team_months["is_test"]]
    bud_all = D["budgets"]
    for i, tid in enumerate(pick_teams):
        col = TEAM_LINES[i % len(TEAM_LINES)]
        a = act.loc[tid]
        fig.add_scatter(x=a.index, y=a.values, name=tid, mode="lines+markers", line=dict(color=col, width=3),
                        marker=dict(size=6), legendgroup=tid, hovertemplate="$%{y:,.0f}<extra>" + tid + " actual</extra>")
        b = bud_all[bud_all["team_id"] == tid].sort_values("month")
        fig.add_scatter(x=b["month"], y=b["budget_usd"], mode="lines", line=dict(color=col, width=1.5, dash="dot"),
                        legendgroup=tid, showlegend=False, hovertemplate="$%{y:,.0f}<extra>" + tid + " budget</extra>")
        if not show_pred:
            continue
        t = tm[tm["team_id"] == tid].sort_values("month")
        d = fc.december[fc.december["team_id"] == tid].iloc[0]
        xs = list(t["month"]) + [FORECAST_TARGET]
        pred, lo, hi = list(t["predicted"]) + [d["forecast"]], list(t["lo"]) + [d["lo"]], list(t["hi"]) + [d["hi"]]
        fig.add_scatter(x=xs, y=hi, mode="lines", line=dict(width=0), legendgroup=tid, showlegend=False,
                        hoverinfo="skip")
        fig.add_scatter(x=xs, y=lo, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=_rgba(col, 0.14),
                        legendgroup=tid, showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=xs, y=pred, mode="lines+markers", line=dict(color=col, width=2, dash="dash"),
                        marker=dict(size=6, symbol="circle-open"), legendgroup=tid, showlegend=False,
                        hovertemplate="$%{y:,.0f}<extra>" + tid + " forecast</extra>")
        if d["over_budget"]:
            flagged = any(t_.name == "Forecast over budget" for t_ in fig.data)
            fig.add_scatter(x=[FORECAST_TARGET], y=[d["forecast"]], mode="markers", name="Forecast over budget",
                            marker=dict(color=ct.DANGER, size=12, symbol="diamond", line=dict(color=ct.WHITE, width=1.5)),
                            legendgroup="over", showlegend=not flagged,
                            hovertemplate="$%{y:,.0f}<extra>" + tid + " over budget</extra>")
    fig.add_scatter(x=[None], y=[None], mode="lines", name="Budget", line=dict(color=ct.GREY_MID, width=1.5, dash="dot"))
    if show_pred:
        fig.add_scatter(x=[None], y=[None], mode="lines", name="Forecast", line=dict(color=ct.GREY_MID, width=2, dash="dash"))
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", rangemode="tozero")
    fig.update_xaxes(range=[act.columns[0], FORECAST_TARGET if show_pred else last_m])
    fig.update_layout(title="Monthly token spend, forecast and budget by team", margin=dict(t=60, b=80),
                      legend=dict(orientation="h", y=-0.12, yanchor="top"))
    return ct.style_fig(fig, 460)


if not pick_teams:
    st.info("Select at least one team.")
elif show_pred:
    sc = forecast_scores(fc, scope_ids)
    cc, ck = st.columns([3, 1], gap="large")
    with cc:
        st.plotly_chart(forecast_chart(), width="stretch")
    with ck:
        if sc:
            ct.kpi_row([ct.Kpi("MAE", usd(sc["MAE"]), delta_kind="neutral"),
                        ct.Kpi("MAPE", pct(sc["MAPE"]), delta_kind="neutral"),
                        ct.Kpi("R²", f"{sc['R2']:.2f}", delta_kind="neutral"),
                        ct.Kpi("Budget calls correct", pct(sc["overrun_correct"]), delta_kind="neutral",
                               tone="accent")])
    tbl = dec.assign(vs=lambda d: d["vs_budget"] * 100).sort_values("vs", ascending=False)[
        ["team_id", "forecast", "budget", "vs"]]
    st.dataframe(tbl, hide_index=True, width="stretch", height=min(420, 38 + 35 * len(tbl)), column_config={
        "team_id": "Team", "forecast": st.column_config.NumberColumn(f"Forecast {FORECAST_TARGET}", format="dollar"),
        "budget": st.column_config.NumberColumn("Budget", format="dollar"),
        "vs": st.column_config.NumberColumn("Forecast vs budget", format="%+.0f%%")})
else:
    st.plotly_chart(forecast_chart(), width="stretch")

ct.footnote()
