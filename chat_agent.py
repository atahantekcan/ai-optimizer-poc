"""Grounded Q&A over the prototype data.

The model never sees raw rows. It gets a glossary of how every metric is defined plus four read-only tools
that aggregate the same tables the dashboards use, so answers agree with the screens.
"""

import json

import numpy as np
import pandas as pd

from predictive import FORECAST_MONTHS, spend_forecast, waste_risk
from segments import employee_segments
from data_layer import (OUTCOME_METRICS, driver_correlations, employee_features, hands_on_hours, load,
                        process_opportunity, waste_breakdown)

MODEL = "claude-sonnet-5-5"
MAX_ROWS = 40

SYSTEM = """You are the analyst assistant inside "AI Cost & Adoption Intelligence", a proof-of-concept built for the \
Business Analytics course (ESADE FTMBA 2028). Users are senior managers of three teams: Lunar (Sales, role "Sales"), \
Orbit (Value Engineering) and Galaxy (Deployment Engineering). All data is entirely synthetic (220 employees, 26 \
processes, Dec 2025 - Nov 2026).

RULES
- Answer only from this glossary and from tool results. If the data cannot answer, say so. Never invent numbers.
- For "why did X happen" questions: query the data (compare periods, teams, processes, models, flags) and explain what \
the data shows. Say clearly when something is an observed pattern vs your inference; correlation is not causation.
- For "what does X mean" questions: use the glossary; add the actual current value via a tool when useful.
- Be concise: lead with the answer, then 2-4 supporting numbers. Use $ and % formatting. Name the team as "Lunar (Sales)" etc.
- You may mention that the dataset is simulated and that cause flags (oversized, runaway) are labels built into it.

GLOSSARY
- Token spend / cost_usd: price of one AI request = tokens x model price (cheaper cached input). Spend is the sum.
- Request: one AI interaction (chat or agent run). mode = "Chat" or "Agent run". source = "Shared library" (a library \
agent template) or "Ad hoc" (built by the user).
- Models come in tiers (small / medium / large). required_tier is the tier the task actually needs. Oversized = used a \
bigger tier than needed (wasted money: excess_cost = cost - cost_if_right_sized). Undersized = smaller than needed \
(cheap but lower quality, more retries).
- Runaway agent: an agent loop with abnormal step count (cap 400 steps); very expensive. Flag is_runaway.
- Retries: re-runs after low-quality output; each retry multiplies cost. success = whether the final output was accepted.
- Avoidable spend (dashboard card) = excess cost of oversized models + cost of runaway agents. The four optimisation \
levers (oversized model, runaway agents, ad hoc instead of shared agent, retries) overlap and must not be summed.
- Work volume: every task is done manually, with AI chat, or with an agent (manual_runs, ai_chat_runs, agent_runs).
- Hands-on time per task: a manual run takes the full manual_minutes; an AI run takes manual_minutes x (1 - time saving). \
Agents save more than chat. "Avg time per task" = hands-on minutes / tasks.
- Agent adoption (per employee) = agent runs / all runs. Under 20% = Not adopted, 20-40% = Developing, 40%+ = High adoption.
- Estimated value = minutes saved x loaded hourly cost of the role (Sales $75, Value Eng $105, Deployment Eng $95); only \
40% of saved minutes are counted as usable capacity. "Est. value per $1" = value / token spend.
- Net value of moving a process to agents = value of the addressable hours (manual + chat-only work x agent saving x \
agent suitability x 0.4) minus the agent token cost; shown per month.
- Employee descriptors: seniority (junior, mid, senior, manager), tech_savviness (0-1), activity_level (work intensity \
multiplier), job_title, region (APAC, Americas, EMEA), months_in_position, months_in_company, received_ai_training \
(official AI training, true/false) and weekly_work_hours (cost efficiency is best around 37 h and falls above ~40 h).
- Cost efficiency = successful AI tasks / token cost (tasks per $). Experience and training raise it; very long weeks lower it.
- Segments (PCA on cost, usage, adoption, quality, tenure, training and hours, compared with team peers): "Agent power \
users" (most spend, high agent use), "Seasoned & efficient" (long tenure, cheap, best value per $), "Newcomers needing \
enablement" (short tenure, rarely trained, oversized models), "Overstretched" (47+ weekly hours, many retries). Use \
group_by/filter "segment".
- Spend forecast: predicted token spend per team for the next 3 months (Dec 2026 - Feb 2027), built from each \
employee's last two months of behaviour and profile, compared with the flat monthly team budget. vs_budget = the \
3-month forecast vs 3 x budget (% gap); over_budget = at least one forecast month above budget.
- Waste risk (watch list): probability that an employee's avoidable-spend share next month (oversized models + runaway \
agents + retries, divided by spend) lands in the top quartile. high_risk = probability above the model's decision \
threshold. Employees on the list are candidates for AI training, shared templates or a workload review.

TOOLS: use query_usage for cost/requests, query_workload for volume/time/adoption, process_opportunities for the \
agent-adoption ranking, driver_correlations for user-characteristic relationships, predictions for next-month budget overruns and the \
waste-risk watch list ("which teams will go over budget?", "who should get AI training first?"). Prefer one precise query over many."""

TOOLS = [
    {"name": "query_usage",
     "description": "Aggregate AI usage events (cost, requests, tokens, retries, success, avoidable cost, value). "
                    "Use group_by to break down; use filters to restrict. Returns up to 40 rows.",
     "input_schema": {"type": "object", "properties": {
         "group_by": {"type": "array", "items": {"type": "string"},
                      "description": "Any of: month, program, role, region, team_id, process_name, journey_stage, "
                                     "model_tier, model_name, mode, source, seniority, job_title, employee_name, flag, "
                                     "segment, received_ai_training"},
         "metrics": {"type": "array", "items": {"type": "string"},
                     "description": "Any of: spend, requests, tokens, avg_cost, retries, retry_rate, success_rate, "
                                    "avoidable_cost, runaway_runs, oversized_runs, undersized_runs, value_usd, "
                                    "avg_quality"},
         "filters": {"type": "object", "description": "column -> value or list of values (same columns as group_by; "
                                                      "month as 'YYYY-MM'; flag in Runaway agent/Oversized model/"
                                                      "Undersized model/None)"},
         "sort_by": {"type": "string"}, "limit": {"type": "integer"}},
         "required": ["metrics"]}},
    {"name": "query_workload",
     "description": "Aggregate work volume and time: manual/chat/agent runs, agent share and hands-on time. "
                    "Returns up to 40 rows.",
     "input_schema": {"type": "object", "properties": {
         "group_by": {"type": "array", "items": {"type": "string"},
                      "description": "Any of: month, program, role, region, team_id, process_name, journey_stage, "
                                     "employee_name, job_title, seniority, segment, received_ai_training"},
         "metrics": {"type": "array", "items": {"type": "string"},
                     "description": "Any of: manual_runs, ai_chat_runs, agent_runs, total_runs, manual_share, "
                                    "chat_share, agent_share, hands_on_hours, avg_minutes_per_task"},
         "filters": {"type": "object"}, "sort_by": {"type": "string"}, "limit": {"type": "integer"}},
         "required": ["metrics"]}},
    {"name": "process_opportunities",
     "description": "Processes ranked by net monthly value of moving them to agents (as in the Top 10 table).",
     "input_schema": {"type": "object", "properties": {
         "role": {"type": "string", "description": "Optional: Sales, Value Engineering or Deployment Engineering"},
         "limit": {"type": "integer"}}}},
    {"name": "predictions",
     "description": "Model predictions for next month(s): 'spend_forecast' = 3-month forecast spend vs budget per team "
                    "(sorted by overrun); 'waste_risk' = employees ranked by probability of high avoidable spend "
                    "(the watch list, with segment and training status). Optional filters; up to 40 rows.",
     "input_schema": {"type": "object", "properties": {
         "what": {"type": "string", "enum": ["spend_forecast", "waste_risk"]},
         "role": {"type": "string", "description": "Sales, Value Engineering or Deployment Engineering"},
         "region": {"type": "string", "description": "APAC, Americas or EMEA"},
         "only_flagged": {"type": "boolean", "description": "spend_forecast: only teams forecast over budget; "
                                                            "waste_risk: only high-risk employees"},
         "limit": {"type": "integer"}}, "required": ["what"]}},
    {"name": "driver_correlations",
     "description": "Pearson correlations between user characteristics (seniority, tech savviness, activity, tenure, "
                    "agent share, team, region) and cost and hands-on hours. Optional role filter.",
     "input_schema": {"type": "object", "properties": {"role": {"type": "string"}}}},
]


class Data:
    """Lazily-built tables shared by all tool calls."""

    def __init__(self):
        D = load()
        self.D = D
        seg = employee_segments()[["employee_id", "segment"]]
        ev = (D["events"].merge(D["employees"][["employee_id", "employee_name", "job_title", "seniority",
                                                "received_ai_training"]], on="employee_id", how="left")
              .merge(seg, on="employee_id", how="left"))
        ev["flag"] = np.select([ev["is_runaway"], ev["is_oversized"], ev["is_undersized"]],
                               ["Runaway agent", "Oversized model", "Undersized model"], "None")
        ev["success"] = ev["success"].astype(float)
        self.ev = ev
        emp = D["employees"][["employee_id", "employee_name", "job_title", "seniority", "program", "role", "region",
                              "team_id", "received_ai_training"]].merge(seg, on="employee_id")
        v = hands_on_hours(D["volume_emp"], D["processes"]).merge(emp.drop(columns=["team_id"]), on="employee_id")
        self.wl = v


def _filter(df: pd.DataFrame, filters: dict | None):
    for col, val in (filters or {}).items():
        if col not in df.columns:
            raise ValueError(f"unknown filter column {col}")
        vals = val if isinstance(val, list) else [val]
        df = df[df[col].isin(vals)]
    return df


def _out(df: pd.DataFrame, sort_by, limit):
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False)
    df = df.head(min(int(limit or MAX_ROWS), MAX_ROWS))
    return json.loads(df.round(3).to_json(orient="records"))


USAGE_AGG = {
    "spend": lambda g: g["cost_usd"].sum(), "requests": lambda g: len(g), "tokens": lambda g: g["total_tokens"].sum(),
    "avg_cost": lambda g: g["cost_usd"].mean(), "retries": lambda g: g["retry_count"].sum(),
    "retry_rate": lambda g: (g["retry_count"] > 0).mean(), "success_rate": lambda g: g["success"].mean(),
    "avoidable_cost": lambda g: g["excess_cost"].sum(), "runaway_runs": lambda g: g["is_runaway"].sum(),
    "oversized_runs": lambda g: g["is_oversized"].sum(), "undersized_runs": lambda g: g["is_undersized"].sum(),
    "value_usd": lambda g: g["est_value_usd"].sum(), "avg_quality": lambda g: g["quality_score"].mean(),
}


def _agg(df, group_by, metrics, fns):
    bad = [m for m in metrics if m not in fns]
    if bad:
        raise ValueError(f"unknown metrics {bad}; choose from {list(fns)}")
    if group_by:
        missing = [c for c in group_by if c not in df.columns]
        if missing:
            raise ValueError(f"unknown group_by {missing}")
        rows = {k: {m: fns[m](g) for m in metrics} for k, g in df.groupby(group_by)}
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index = pd.MultiIndex.from_tuples([k if isinstance(k, tuple) else (k,) for k in out.index], names=group_by)
        return out.reset_index()
    return pd.DataFrame([{m: fns[m](df) for m in metrics}])


def run_tool(data: Data, name: str, args: dict):
    D = data.D
    if name == "query_usage":
        df = _filter(data.ev, args.get("filters"))
        out = _agg(df, args.get("group_by"), args["metrics"], USAGE_AGG)
        return _out(out, args.get("sort_by") or args["metrics"][0], args.get("limit"))
    if name == "query_workload":
        df = _filter(data.wl, args.get("filters"))
        fns = {
            "manual_runs": lambda g: g["manual_runs"].sum(), "ai_chat_runs": lambda g: g["ai_chat_runs"].sum(),
            "agent_runs": lambda g: g["agent_runs"].sum(), "total_runs": lambda g: g["total_runs"].sum(),
            "manual_share": lambda g: g["manual_runs"].sum() / g["total_runs"].sum(),
            "chat_share": lambda g: g["ai_chat_runs"].sum() / g["total_runs"].sum(),
            "agent_share": lambda g: g["agent_runs"].sum() / g["total_runs"].sum(),
            "hands_on_hours": lambda g: g["hours_total"].sum(),
            "avg_minutes_per_task": lambda g: g["hours_total"].sum() * 60 / g["total_runs"].sum(),
        }
        out = _agg(df, args.get("group_by"), args["metrics"], fns)
        return _out(out, args.get("sort_by") or args["metrics"][0], args.get("limit"))
    if name == "process_opportunities":
        vol, ev = D["volume"], data.ev
        if args.get("role"):
            tids = D["teams"][D["teams"]["role"] == args["role"]]["team_id"]
            vol, ev = vol[vol["team_id"].isin(tids)], ev[ev["role"] == args["role"]]
        opp = process_opportunity(vol, D["processes"], ev, D["roles"], ev["month"].nunique())
        cols = ["process_name", "role", "total_runs", "manual_share", "chat_share", "agent_share", "agent_suitability",
                "addressable_hours_pm", "net_value_usd_pm"]
        return _out(opp[cols], None, args.get("limit") or 10)
    if name == "driver_correlations":
        emp = D["employees"]
        f = data.ev
        if args.get("role"):
            emp, f = emp[emp["role"] == args["role"]], f[f["role"] == args["role"]]
        d = employee_features(f, D["volume_emp"], emp, D["processes"])
        c = driver_correlations(d)
        return {"n_employees": len(d), "outcomes": list(OUTCOME_METRICS.values()),
                "correlations": json.loads(c.round(2).to_json(orient="index"))}
    if name == "predictions":
        teams = D["teams"][["team_id", "role", "program", "region"]]
        if args["what"] == "spend_forecast":
            fu = spend_forecast().future
            d = fu.pivot(index="team_id", columns="month", values="forecast")
            d.columns = [f"forecast_{c}_usd" for c in d.columns]
            d["budget_usd_per_month"] = fu.groupby("team_id")["budget"].first()
            d["vs_budget"] = fu.groupby("team_id")["forecast"].sum() / (3 * d["budget_usd_per_month"]) - 1
            d["months_over_budget"] = fu.groupby("team_id")["over_budget"].sum()
            d["over_budget"] = d["months_over_budget"] > 0
            d = d.reset_index().merge(teams, on="team_id")
            cols = ["team_id", "program", "role", "region", *[c for c in d.columns if c.startswith("forecast_")],
                    "budget_usd_per_month", "vs_budget", "months_over_budget", "over_budget"]
            sort = "vs_budget"
        elif args["what"] == "waste_risk":
            d = waste_risk().scores.drop(columns=["role", "region"]).merge(teams, on="team_id")
            d = d.merge(D["employees"][["employee_id", "received_ai_training"]], on="employee_id")
            d = d.rename(columns={"risk": "risk_probability", "avoidable_now": "avoidable_share_now",
                                  "spend": "spend_last_month_usd"})
            cols = ["employee_name", "job_title", "program", "role", "region", "team_id", "segment",
                    "received_ai_training", "risk_probability", "high_risk", "avoidable_share_now",
                    "spend_last_month_usd"]
            sort = "risk_probability"
        else:
            raise ValueError("what must be spend_forecast or waste_risk")
        d = d[(d["role"] == args["role"]) if args.get("role") else slice(None)]
        if args.get("region"):
            d = d[d["region"] == args["region"]]
        if args.get("only_flagged"):
            d = d[d["over_budget" if args["what"] == "spend_forecast" else "high_risk"]]
        return _out(d[cols], sort, args.get("limit"))
    raise ValueError(f"unknown tool {name}")


def ask(client, data: Data, history: list[dict], max_rounds: int = 6):
    """Run the tool loop. `history` is a list of {role, content} text turns. Returns (answer, tool_log)."""
    msgs = [{"role": m["role"], "content": m["content"]} for m in history]
    log = []
    for _ in range(max_rounds):
        resp = client.messages.create(model=MODEL, max_tokens=1500, system=SYSTEM, tools=TOOLS, messages=msgs)
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text"), log
        msgs.append({"role": "assistant", "content": resp.content})
        results = []
        for b in resp.content:
            if b.type != "tool_use":
                continue
            try:
                out = run_tool(data, b.name, b.input)
                payload, err = json.dumps(out, default=str), False
            except Exception as e:  # report the problem back so the model can retry
                payload, err = f"Error: {e}", True
            log.append({"tool": b.name, "input": b.input, "error": err})
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": payload, "is_error": err})
        msgs.append({"role": "user", "content": results})
    return "I could not finish this analysis within the allowed number of steps; try a narrower question.", log
