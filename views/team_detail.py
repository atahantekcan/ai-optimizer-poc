"""Screen 2 - Team detail: one team, one or more regions. Workflow steps, people, expensive tasks."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import theme as ct
from data_layer import (ADOPTION_BANDS, HIGH_ADOPTION_FROM, NOT_ADOPTED_BELOW, cost_efficiency_by_month, employee_summary, load, pct,
                        process_opportunity, step_summary, usd, waste_breakdown)
from kpis import adoption_cards, cost_cards
from did_view import did_charts, did_team
from predictive import waste_risk
from segments import SEGMENTS, SEGMENT_INFO, employee_segments

D = load()
ev, teams, procs, emps = D["events"], D["teams"], D["processes"], D["employees"]

# ----------------------------------------------------------------------------
# Filters: one team, many regions
# ----------------------------------------------------------------------------
st.sidebar.markdown("### Filters")
role = st.sidebar.selectbox("Team", list(ct.ROLE_COLORS), format_func=ct.role_label)
all_regions = sorted(teams["region"].unique())
regions = st.sidebar.multiselect("Region", all_regions, default=all_regions)
months = sorted(ev["month"].unique())
m0, m1 = st.sidebar.select_slider("Period", options=months, value=(months[0], months[-1]))
st.sidebar.caption("Simulated data · 220 employees · Dec 2025 – Nov 2026")
if not regions:
    st.warning("Select at least one region.")
    st.stop()

in_period = lambda s: (s >= m0) & (s <= m1)
team_ids = teams[(teams["role"] == role) & teams["region"].isin(regions)]["team_id"]
f = ev[in_period(ev["month"]) & (ev["role"] == role) & ev["region"].isin(regions)]
vol = D["volume"][in_period(D["volume"]["month"]) & D["volume"]["team_id"].isin(team_ids)]
vol_emp = D["volume_emp"][in_period(D["volume_emp"]["month"])]
bud = D["budgets"][in_period(D["budgets"]["month"]) & D["budgets"]["team_id"].isin(team_ids)]
emp = emps[(emps["role"] == role) & emps["region"].isin(regions)]
if f.empty:
    st.warning("No data for the selected filters.")
    st.stop()
n_months = f["month"].nunique()
program = ct.PROGRAM_OF_ROLE[role]

ct.header(f"{program} · {role}",
          f"{len(emp)} employees across {', '.join(regions)}. Where do agents cost the most, where does the "
          "time go, and who still needs to adopt agents?",
          eyebrow="Team detail")

wb = waste_breakdown(f, D["library"])
opp = process_opportunity(vol, procs, f, D["roles"], n_months)
cost_cards(f, bud, wb)
adoption_cards(vol, opp)

people = employee_summary(f, vol_emp, emp)           # also used further down

# ----------------------------------------------------------------------------
# 01 · Workflow steps
# ----------------------------------------------------------------------------
ct.section("01", "Workflow steps", "Where is more agent usage needed, and where is it inefficient?")
steps = step_summary(vol, f, procs)
order = steps["process_name"].tolist()          # journey order (process ids follow the customer journey)

fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                    subplot_titles=("Total time spent (hands-on hours)", "Token cost (USD)"))
for col, name, color in [("hours_manual", "Manual", ct.MODE_COLORS["Manual"]),
                         ("hours_chat", "AI chat", ct.MODE_COLORS["AI chat"]),
                         ("hours_agent", "Agent", ct.MODE_COLORS["Agent"])]:
    fig.add_bar(y=steps["process_name"], x=steps[col], name=name, orientation="h", marker_color=color,
                legendgroup=name, hovertemplate="%{x:,.0f} h<extra>" + name + "</extra>", row=1, col=1)
for col, name in [("cost_agent", "Agent"), ("cost_chat", "AI chat")]:
    fig.add_bar(y=steps["process_name"], x=steps[col], name=name, orientation="h",
                marker_color=ct.MODE_COLORS[name], legendgroup=name, showlegend=False,
                hovertemplate="$%{x:,.0f}<extra>" + name + "</extra>", row=1, col=2)
fig.update_layout(barmode="stack", margin=dict(t=120, l=8, r=8, b=8), legend=dict(y=1.16, yanchor="bottom"))
fig.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=order, gridcolor=ct.BG)
fig.update_xaxes(tickformat=",.0f", row=1, col=1)
fig.update_xaxes(tickprefix="$", tickformat=",.0f", row=1, col=2)
fig.update_annotations(font=dict(size=14, family=ct.FONT), x=0, xanchor="left")
fig.for_each_annotation(lambda a: a.update(x=0.0 if "time" in a.text else 0.53))
st.plotly_chart(ct.style_fig(fig, 110 + 34 * len(steps)), width="stretch")
st.caption("Steps are in customer-journey order. Time = human hands-on hours (manual runs take the full process "
           "time; AI runs take time × (1 − saving)). Cost = token spend of AI-assisted runs only.")

ct.block_title("Cost efficiency over time",
               "Successful AI tasks per $ of token spend. Higher means more accepted work per dollar.")
people["Adoption"] = people["adoption"]
seg = employee_segments().set_index("employee_id")
people["segment"] = people["employee_id"].map(seg["segment"])
BREAKDOWNS = {"Geography": ("region", None), "Role": ("job_title", None), "Adoption category": ("adoption", ADOPTION_BANDS)}
pick = st.radio("Break down by", list(BREAKDOWNS), horizontal=True, key="ce_breakdown")
dim, order_ = BREAKDOWNS[pick]
fe = f.assign(job_title=f["employee_id"].map(emps.set_index("employee_id")["job_title"]),
              adoption=f["employee_id"].map(people.set_index("employee_id")["adoption"]))
ce = cost_efficiency_by_month(fe, dim)
groups = [g for g in (order_ or sorted(ce[dim].unique())) if g in set(ce[dim])]
palette = [ct.GREY_DARK, ct.GREEN, ct.GREY_MID, ct.GREEN_FILL, ct.GREY_LIGHT]
tot = fe.groupby("month").agg(tasks=("success", "sum"), cost=("cost_usd", "sum"))
fig = go.Figure()
for i, g in enumerate(groups):
    r = ce[ce[dim] == g]
    color = ct.BAND_COLORS[g] if dim == "adoption" else palette[i % len(palette)]
    fig.add_scatter(x=r["month"], y=r["efficiency"], name=g, mode="lines+markers",
                    line=dict(color=color, width=2), marker=dict(size=6),
                    hovertemplate="%{y:.2f} tasks per $<extra>" + g + "</extra>")
fig.add_scatter(x=tot.index, y=tot["tasks"] / tot["cost"], name="All selected", mode="lines+markers",
                line=dict(color=ct.BLACK, width=3), marker=dict(size=7),
                hovertemplate="%{y:.2f} tasks per $<extra>All selected</extra>")
fig.update_yaxes(title="Successful tasks per $", rangemode="tozero")
fig.update_layout(margin=dict(t=10, b=70), legend=dict(y=-0.2, yanchor="top"))
st.plotly_chart(ct.style_fig(fig, 340), width="stretch")
if dim == "adoption":
    st.caption("Adoption category is the employee's share of work done with agents over the selected period: "
               f"under {NOT_ADOPTED_BELOW:.0%} not adopted, {NOT_ADOPTED_BELOW:.0%}–{HIGH_ADOPTION_FROM:.0%} developing, "
               f"{HIGH_ADOPTION_FROM:.0%}+ high adoption.")

# usage gap vs efficiency issue, in plain words
gap = steps.assign(open_hours=steps["hours_manual"] + steps["hours_chat"]).sort_values("open_hours", ascending=False).iloc[0]
costly = steps.dropna(subset=["cost_per_ai_run"]).sort_values("cost_per_ai_run", ascending=False).iloc[0]
c1, c2 = st.columns(2, gap="large")
with c1:
    ct.insight(f"<b>More usage needed:</b> <b>{gap['process_name']}</b> still absorbs "
               f"<b>{gap['hours_manual'] + gap['hours_chat']:,.0f}h</b> of manual and chat-only time, "
               f"with just <b>{pct(gap['agent_share'])}</b> of runs handled by agents.")
with c2:
    ct.insight(f"<b>Efficiency issue:</b> <b>{costly['process_name']}</b> is the most expensive step per AI run "
               f"(<b>{usd(costly['cost_per_ai_run'], compact=False)}</b> on average, "
               f"{usd(costly['cost_total'])} in total). Check model sizing and runaway loops.", warn=True)

# ----------------------------------------------------------------------------
# 02 · People
# ----------------------------------------------------------------------------
ct.section("02", "People & agent adoption", "Who uses agents, and what does it cost?")
counts = people["adoption"].value_counts().reindex(ADOPTION_BANDS, fill_value=0)
n = len(people)
ct.kpi_row([
    ct.Kpi("Not adopted", f"{counts['Not adopted']}", f"{pct(counts['Not adopted'] / n)} of employees · under {NOT_ADOPTED_BELOW:.0%} of work with agents", delta_kind="neutral"),
    ct.Kpi("Developing adoption", f"{counts['Developing']}", f"{pct(counts['Developing'] / n)} of employees · {NOT_ADOPTED_BELOW:.0%}–{HIGH_ADOPTION_FROM:.0%}", delta_kind="neutral"),
    ct.Kpi("High adoption", f"{counts['High adoption']}", f"{pct(counts['High adoption'] / n)} of employees · {HIGH_ADOPTION_FROM:.0%}+ of work with agents", delta_kind="neutral", tone="accent"),
])

c1, c2 = st.columns([2, 3], gap="large")
with c1:
    by_reg = people.groupby(["region", "adoption"]).size().unstack(fill_value=0).reindex(columns=ADOPTION_BANDS, fill_value=0)
    by_reg.loc["All selected"] = by_reg.sum()
    pctdf = by_reg.div(by_reg.sum(axis=1), axis=0)
    long = pctdf.reset_index().melt("region", var_name="band", value_name="share")
    fig = px.bar(long, x="share", y="region", color="band", orientation="h", barmode="stack",
                 title="Agent adoption rate by region", labels={"share": "", "region": "", "band": ""},
                 category_orders={"band": ADOPTION_BANDS, "region": ["All selected"] + [r for r in regions]},
                 color_discrete_map=ct.BAND_COLORS, text=long["share"].map(lambda x: f"{x:.0%}" if x >= 0.06 else ""))
    fig.update_traces(textposition="inside", insidetextanchor="middle")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(gridcolor=ct.BG, autorange="reversed")
    st.plotly_chart(ct.style_fig(fig, 340), width="stretch")
with c2:
    sc = people[people["requests"] > 0]
    fig = px.scatter(sc, x="agent_share", y="spend", color="adoption", size="requests", size_max=26,
                     hover_name="employee_name", title="Cost vs agent adoption by employee",
                     labels={"agent_share": "Share of work done with agents", "spend": "Token spend", "adoption": ""},
                     category_orders={"adoption": ADOPTION_BANDS}, color_discrete_map=ct.BAND_COLORS,
                     hover_data={"job_title": True, "region": True, "requests": ":,", "agent_share": ":.0%",
                                 "spend": ":$,.0f", "adoption": False})
    for x in (NOT_ADOPTED_BELOW, HIGH_ADOPTION_FROM):
        fig.add_vline(x=x, line=dict(color=ct.GREY_LIGHT, dash="dot", width=1))
    fig.update_traces(marker=dict(line=dict(color=ct.GREY_DARK, width=0.5), opacity=0.85))
    fig.update_xaxes(tickformat=".0%", range=[-0.02, 1])
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    st.plotly_chart(ct.style_fig(fig, 340), width="stretch")


c3, c4 = st.columns([2, 3], gap="large")
with c3:
    basis = st.radio("Usage measured by", ["Token spend", "AI requests"], horizontal=True, key="pie_basis")
    col = {"Token spend": "spend", "AI requests": "requests"}[basis]
    by_title = people.groupby("job_title", as_index=False).agg(value=(col, "sum"), employees=("employee_id", "count"))
    by_title = by_title[by_title["value"] > 0].sort_values("value", ascending=False)
    fig = px.pie(by_title, names="job_title", values="value", hole=0.5, title=f"Usage by role ({basis.lower()})",
                 color_discrete_sequence=[ct.BLACK, ct.GREEN, ct.GREY_MID, ct.GREEN_FILL, ct.GREY_LIGHT, ct.GREY_DARK])
    fig.update_traces(textinfo="percent", textposition="inside", sort=False,
                      marker=dict(line=dict(color=ct.WHITE, width=2)),
                      hovertemplate="%{label}<br>%{value:,.0f} (%{percent})<extra></extra>")
    fig.update_layout(legend=dict(orientation="h", y=-0.05, yanchor="top"), margin=dict(t=60, b=10))
    st.plotly_chart(ct.style_fig(fig, 380), width="stretch")
with c4:
    t = by_title.assign(share=by_title["value"] / by_title["value"].sum(),
                        per_emp=by_title["value"] / by_title["employees"])
    ct.block_title("Usage by role", f"Job titles in the selected team and regions, ranked by {basis.lower()}.")
    st.dataframe(t[["job_title", "employees", "value", "share", "per_emp"]], hide_index=True, width="stretch",
                 column_config={
                     "job_title": st.column_config.TextColumn("Role", width=190),
                     "employees": st.column_config.NumberColumn("Employees", format="%d"),
                     "value": st.column_config.NumberColumn(basis, format="dollar" if col == "spend" else "localized"),
                     "share": st.column_config.ProgressColumn("Share", format="percent", min_value=0, max_value=1),
                     "per_emp": st.column_config.NumberColumn("Per employee", format="dollar" if col == "spend" else "localized"),
                 })

# --- employee segments (PCA) -------------------------------------------------
emp_attr = emps.set_index("employee_id")[["months_in_position", "months_in_company", "received_ai_training",
                                          "weekly_work_hours"]]
pp = people.join(emp_attr, on="employee_id").join(seg[["pc1", "pc2"]], on="employee_id")
ct.block_title("Employee segments",
               "Four groups found with a PCA on cost, usage, adoption, quality, tenure, AI training and weekly hours, "
               "compared with team peers. Each employee keeps one segment, whatever filters are set.")
cnt = pp["segment"].value_counts()
ct.kpi_row([ct.Kpi(sg, f"{int(cnt.get(sg, 0))}",
                   f"{pct(cnt.get(sg, 0) / len(pp))} of employees · {SEGMENT_INFO[sg][0]}<br><br>"
                   f"<b>Action:</b> {SEGMENT_INFO[sg][1]}",
                   delta_kind="neutral", tone="accent" if sg == SEGMENTS[0] else "default") for sg in SEGMENTS])
fig = px.scatter(pp, x="pc1", y="pc2", color="segment", hover_name="employee_name",
                 title="Employees on the first two components",
                 labels={"pc1": "Component 1 (27%)", "pc2": "Component 2 (19%)", "segment": ""},
                 category_orders={"segment": SEGMENTS}, color_discrete_map=ct.SEGMENT_COLORS,
                 hover_data={"job_title": True, "pc1": False, "pc2": False})
fig.update_traces(marker=dict(size=11, opacity=0.85, line=dict(color=ct.GREY_DARK, width=0.5)))
fig.update_layout(legend=dict(y=-0.16, yanchor="top"), margin=dict(b=80))
st.plotly_chart(ct.style_fig(fig, 480), width="stretch")
st.markdown(
    f'<div style="color:{ct.GREY_DARK};font-size:.8125rem;line-height:1.5;margin:-.5rem 0 1.2rem">'
    "<b>Component 1 (27% of variance):</b> higher = lower spend and better cost efficiency. "
    "<b>Component 2 (19%):</b> higher = more oversized models, less tech-savvy. "
    "Together the four components explain 66% of the differences between people.</div>",
    unsafe_allow_html=True)
prof = pp.groupby("segment").agg(
    employees=("employee_id", "count"), spend=("spend", "mean"), cost_per_task=("cost_per_request", "mean"),
    agent_share=("agent_share", "mean"), ok=("successful", "sum"), tot=("spend", "sum"),
    months_in_company=("months_in_company", "mean"), trained=("received_ai_training", "mean"),
    weekly_work_hours=("weekly_work_hours", "mean")).reindex([x for x in SEGMENTS if x in cnt.index])
prof["efficiency"] = prof["ok"] / prof["tot"]
st.dataframe(
    prof.reset_index()[["segment", "employees", "spend", "cost_per_task", "efficiency", "agent_share",
                        "months_in_company", "trained", "weekly_work_hours"]],
    hide_index=True, width="stretch",
    column_config={
        "segment": st.column_config.TextColumn("Segment", width=230),
        "employees": st.column_config.NumberColumn("People", format="%d"),
        "spend": st.column_config.NumberColumn("Avg spend", format="dollar"),
        "cost_per_task": st.column_config.NumberColumn("Cost / task", format="dollar"),
        "efficiency": st.column_config.NumberColumn("Tasks per $", format="%.2f"),
        "agent_share": st.column_config.ProgressColumn("Agent share", format="percent", min_value=0, max_value=1),
        "months_in_company": st.column_config.NumberColumn("Months in co.", format="%.0f"),
        "trained": st.column_config.ProgressColumn("AI-trained", format="percent", min_value=0, max_value=1),
        "weekly_work_hours": st.column_config.NumberColumn("Weekly hours", format="%.1f"),
    })
st.caption("Averages over the selected employees and period. Tasks per $ = successful AI tasks / token cost.")

ct.block_title("Cost and usage by employee",
               f"Sorted by token spend. Adoption: under {NOT_ADOPTED_BELOW:.0%} of an employee's work done with agents = not adopted, "
               f"{NOT_ADOPTED_BELOW:.0%}–{HIGH_ADOPTION_FROM:.0%} = developing, {HIGH_ADOPTION_FROM:.0%}+ = high adoption.")
st.dataframe(
    people[["employee_name", "job_title", "segment", "region", "spend", "requests", "avoidable", "agent_share", "adoption"]],
    hide_index=True, width="stretch", height=420,
    column_config={
        "employee_name": st.column_config.TextColumn("Employee", width=150),
        "job_title": st.column_config.TextColumn("Title", width=215),
        "segment": st.column_config.TextColumn("Segment", width=235),
        "region": st.column_config.TextColumn("Region", width=85),
        "spend": st.column_config.NumberColumn("Token spend", format="dollar", width=100),
        "requests": st.column_config.NumberColumn("AI requests", format="localized", width=95),
        "avoidable": st.column_config.NumberColumn("Avoidable", format="dollar", width=90),
        "agent_share": st.column_config.ProgressColumn("Work done with agents", format="percent", min_value=0, max_value=1, width=165),
        "adoption": st.column_config.TextColumn("Adoption", width=110),
    },
)

# ----------------------------------------------------------------------------
# 03 · Most expensive tasks
# ----------------------------------------------------------------------------
ct.section("03", "Most expensive tasks", "Which individual AI tasks cost the most?")
TOP = 200
names = emps.set_index("employee_id")[["employee_name", "job_title"]]
tasks = f.nlargest(TOP, "cost_usd").join(names, on="employee_id")
tasks["segment"] = tasks["employee_id"].map(seg["segment"])
tasks = tasks.assign(outcome=np.where(tasks["success"].astype(str).str.lower().isin(["true", "1"]),
                                       "Completed", "Failed"),
                     flag=np.select([tasks["is_runaway"], tasks["is_oversized"], tasks["is_undersized"]],
                                    ["Runaway agent", "Oversized model", "Undersized model"], "")
                     )[["employee_name", "job_title", "segment", "journey_stage", "process_name", "outcome", "mode", "retry_count", "cost_usd", "flag",
   "timestamp"]]
ct.block_title(f"Top {TOP} tasks by cost", f"Highest token cost first, out of {len(f):,} AI tasks in the selected scope. "
               "“Flag” shows the likely cause: runaway agent loop, model bigger or smaller than the task needs.")
st.dataframe(
    tasks, hide_index=True, width="stretch", height=480,
    column_config={
        "employee_name": st.column_config.TextColumn("Employee", width=150),
        "job_title": st.column_config.TextColumn("Title", width=215),
        "segment": st.column_config.TextColumn("Segment", width=235),
        "journey_stage": st.column_config.TextColumn("Journey stage", width=140),
        "process_name": st.column_config.TextColumn("Workflow step", width=205),
        "outcome": st.column_config.TextColumn("Outcome", width=90),
        "mode": st.column_config.TextColumn("Mode", width=80),
        "retry_count": st.column_config.NumberColumn("Retries", format="%d", width=65),
        "cost_usd": st.column_config.NumberColumn("Cost", format="dollar", width=90),
        "flag": st.column_config.TextColumn("Flag", width=115),
        "timestamp": st.column_config.DatetimeColumn("Date", format="D MMM YYYY", width=100),
    },
)

# ----------------------------------------------------------------------------
# 04 · Waste risk next month
# ----------------------------------------------------------------------------
ct.section("04", "Waste risk next month", "Who is likely to have high avoidable spend next month?")
wr = waste_risk()
risk = wr.scores[(wr.scores["role"] == role) & wr.scores["region"].isin(regions)].sort_values("risk", ascending=False)
mt = wr.metrics
ck, cm = st.columns([3, 2], gap="large")
with ck:
    ct.kpi_row([
        ct.Kpi("High risk next month", f"{int(risk['high_risk'].sum())}",
               f"{pct(risk['high_risk'].mean() if len(risk) else 0)} of {len(risk)} employees",
               delta_kind="bad" if risk["high_risk"].sum() else "neutral", tone="dark"),
        ct.Kpi("ROC AUC", f"{mt['AUC']:.2f}", delta_kind="neutral"),
        ct.Kpi("Precision", pct(mt["precision"]), delta_kind="neutral"),
        ct.Kpi("Recall", pct(mt["recall"]), delta_kind="neutral"),
        ct.Kpi("F1", f"{mt['F1']:.2f}", delta_kind="neutral"),
    ])
with cm:
    cmx = wr.confusion
    fig = go.Figure(go.Heatmap(
        z=cmx, x=["Not high", "High"], y=["Not high", "High"], xgap=3, ygap=3, showscale=False,
        colorscale=[[0, ct.WHITE], [1, ct.GREEN_FILL]], text=cmx, texttemplate="%{text}", textfont=dict(size=15),
        hovertemplate="Actual %{y}, predicted %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(title="Actual", autorange="reversed", gridcolor=ct.BG)
    fig.update_xaxes(title="Predicted", gridcolor=ct.BG)
    fig.update_layout(title="Confusion matrix (test months)", margin=dict(t=50, b=10, l=8, r=8))
    st.plotly_chart(ct.style_fig(fig, 240), width="stretch")

c1, c2 = st.columns([3, 2], gap="large")
with c1:
    top = risk.head(15).iloc[::-1]
    fig = px.bar(top, x="risk", y="employee_name", color="segment", orientation="h", color_discrete_map=ct.SEGMENT_COLORS,
                 category_orders={"segment": SEGMENTS}, title="Top 15 employees by predicted waste risk",
                 labels={"risk": "Predicted risk", "employee_name": "", "segment": ""},
                 hover_data={"job_title": True, "region": True, "avoidable_now": ":.0%", "risk": ":.0%"})
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.update_yaxes(gridcolor=ct.BG)
    fig.update_layout(bargap=0.35, legend=dict(y=-0.14, yanchor="top"), margin=dict(t=60, b=70))
    st.plotly_chart(ct.style_fig(fig, 150 + 26 * len(top)), width="stretch")
with c2:
    dr = wr.drivers.reindex(wr.drivers.abs().sort_values(ascending=False).index).head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=dr.values, y=dr.index, orientation="h",
                           marker_color=[ct.GREEN if v > 0 else ct.GREY_MID for v in dr.values],
                           hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
    fig.update_xaxes(title=wr.driver_kind, zeroline=True,
                     zerolinecolor=ct.GREY_LIGHT)
    fig.update_yaxes(gridcolor=ct.BG)
    fig.update_layout(title="What moves risk most", margin=dict(t=60, b=40))
    st.plotly_chart(ct.style_fig(fig, 150 + 26 * 15), width="stretch")

if len(risk):
    st.dataframe(risk.head(15)[["employee_name", "job_title", "segment", "region", "risk", "avoidable_now", "spend"]],
                 hide_index=True, width="stretch", column_config={
                     "employee_name": "Employee", "job_title": "Title", "segment": "Segment", "region": "Region",
                     "risk": st.column_config.ProgressColumn("Risk next month", format="percent", min_value=0, max_value=1),
                     "avoidable_now": st.column_config.NumberColumn("Avoidable share now", format="percent"),
                     "spend": st.column_config.NumberColumn("Spend now", format="dollar")})

# ----------------------------------------------------------------------------
# Recommended actions (difference-in-differences)
# ----------------------------------------------------------------------------
did_team(program, f, people, n_months, float(D["roles"].set_index("role").loc[role, "hourly_cost_usd"]))
did_charts()

ct.footnote()
