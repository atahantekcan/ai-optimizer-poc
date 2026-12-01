"""
Synthetic data for the AI cost & adoption POC: "Agentic AI cost & adoption intelligence".

Simulates one year of AI usage by the three customer-journey roles:

    Sales                   (Lunar,  Associate Account Executive)  - opens the account
    Value Engineering       (Orbit,  Value Engineer)               - quantifies & proves the value
    Deployment Engineering  (Galaxy, Deployment Engineer)          - builds what was sold

The data is built to answer the two questions senior managers own:

  (a) Where do token costs go, and where can we optimise?
        -> usage_events.csv  (oversized models, runaway agents, reinvented workflows,
                              retries from undersized models) + budgets.csv
  (b) Which processes still need agents to raise efficiency?
        -> processes.csv + work_volume_monthly.csv  (ALL work, not just AI-assisted work:
                              manual runs vs chat-assisted vs agent runs per process)

Every illustrative number (prices, minutes, hourly rates) is an assumption, not real company data.
Ground-truth labels (is_oversized, is_runaway, cost_if_right_sized_usd ...) are included so the
analytics can be validated; they would not exist in real telemetry.

Usage:
    python simulate_data.py --seed 42 --out data
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Models (generic tiers; prices illustrative, USD per 1M tokens)
# ----------------------------------------------------------------------------
MODELS = pd.DataFrame(
    {
        "tier": [1, 2, 3],
        "model_name": ["Light", "Standard", "Frontier"],
        "price_in_per_m": [0.25, 3.0, 15.0],
        "price_out_per_m": [1.25, 15.0, 75.0],
        "cached_input_discount": [0.9, 0.9, 0.9],
        "base_latency_s": [1.5, 4.0, 9.0],
    }
)

# ----------------------------------------------------------------------------
# Roles
#   rate       work items per active day (all work, AI-assisted or not)
#   base_ai    probability a work item is AI-assisted for a fully ramped, average user
#   agent_mult scales how often AI-assisted work is delegated to an agent
#   hourly     illustrative fully-loaded cost of an hour of the role's time (USD)
# ----------------------------------------------------------------------------
ROLES = {
    "Sales": dict(program="Lunar", title="Associate Account Executive", share=0.40, rate=6.0,
                  base_ai=0.75, savvy=-0.05, lag=20, agent_mult=2.0, hourly=75),
    "Value Engineering": dict(program="Orbit", title="Value Engineer", share=0.25, rate=3.0,
                              base_ai=0.85, savvy=+0.05, lag=10, agent_mult=1.9, hourly=105),
    "Deployment Engineering": dict(program="Galaxy", title="Deployment Engineer", share=0.35, rate=4.0,
                                   base_ai=0.90, savvy=+0.20, lag=0, agent_mult=2.0, hourly=95),
}
REGIONS = {"EMEA": 0.45, "Americas": 0.35, "APAC": 0.20}
TEAMS_PER_REGION = 2

# Agent tool footprint per role: (tool, probability)
TOOLS = {
    "Sales": [("CRM", .40), ("Email & calendar", .30), ("Web research", .20), ("Process-mining MCP", .10)],
    "Value Engineering": [("Process-mining MCP", .35), ("Benchmark library", .25), ("Spreadsheet & slides", .30),
                          ("CRM", .10)],
    "Deployment Engineering": [("Process-mining MCP", .25), ("SAP/Oracle extractor", .30), ("Git & IDE", .25),
                               ("Data pipeline CLI", .20)],
}


def P(pid, name, role, stage, tier, tin, tout, w, minutes, suit, ag_save, ch_save, prop,
      runaway=1.0, customer=True):
    """One process definition.

    tier/tin/tout   required model tier, mean input / output tokens per AI run
    w               relative frequency of the process within the role's work
    minutes         manual effort per run without AI
    suit            agent suitability 0-1 (how well the process fits agentic automation)
    ag_save/ch_save share of manual time saved when done by an agent / with plain chat
    prop            current propensity of AI users to delegate it to an agent
                    (the gap between `suit` and `prop` is the adoption opportunity)
    runaway         multiplier on the runaway-agent probability
    customer        whether the run is attributable to a customer account
    """
    return dict(process_id=pid, process_name=name, role=role, journey_stage=stage, required_tier=tier,
                mean_input_tokens=tin, mean_output_tokens=tout, weight=w, manual_minutes=minutes,
                agent_suitability=suit, agent_time_saving=ag_save, chat_time_saving=ch_save,
                agent_propensity=prop, runaway_mult=runaway, customer_facing=customer)


PROCESSES = [
    # ---- Sales (Lunar) ---------------------------------------------------------------------------
    P("SAL-01", "Account research brief", "Sales", "Prospecting", 2, 1800, 700, .16, 45, .85, .75, .45, .22),
    P("SAL-02", "Outbound email sequence", "Sales", "Prospecting", 1, 300, 350, .20, 20, .80, .70, .50, .08),
    P("SAL-03", "Discovery call prep", "Sales", "Discovery", 1, 1500, 500, .12, 30, .70, .60, .40, .10),
    P("SAL-04", "Call summary & CRM update", "Sales", "Discovery", 1, 2500, 300, .22, 15, .95, .85, .55, .04),
    P("SAL-05", "RFP questionnaire response", "Sales", "Proposal", 3, 5000, 1500, .05, 180, .80, .70, .35, .12),
    P("SAL-06", "Proposal drafting", "Sales", "Proposal", 3, 1500, 1200, .06, 120, .60, .55, .40, .10),
    P("SAL-07", "Pricing approval summary", "Sales", "Proposal", 2, 1200, 400, .04, 25, .70, .60, .30, .06),
    P("SAL-08", "Pipeline forecast commentary", "Sales", "Pipeline management", 2, 2000, 600, .08, 40, .75,
      .70, .40, .07, customer=False),
    # ---- Value Engineering (Orbit) ---------------------------------------------------------------
    P("VAL-01", "Value hypothesis builder", "Value Engineering", "Value discovery", 2, 2500, 900, .14, 90,
      .75, .65, .40, .25),
    P("VAL-02", "Process benchmark analysis", "Value Engineering", "Value discovery", 3, 4000, 1000, .12, 150,
      .85, .80, .40, .45),
    P("VAL-03", "Business case model", "Value Engineering", "Business case", 3, 3000, 1200, .12, 240, .70,
      .60, .35, .20),
    P("VAL-04", "Executive summary deck", "Value Engineering", "Business case", 2, 2000, 1000, .12, 120, .65,
      .55, .40, .10),
    P("VAL-05", "Demo script tailoring", "Value Engineering", "Demos & workshops", 2, 1500, 800, .12, 60,
      .70, .60, .40, .08),
    P("VAL-06", "Value workshop prep", "Value Engineering", "Demos & workshops", 2, 2200, 900, .10, 120,
      .75, .65, .35, .06),
    P("VAL-07", "Proof-of-value readout", "Value Engineering", "Value realization", 3, 5000, 1500, .08, 180,
      .80, .70, .30, .15),
    P("VAL-08", "Value realization report", "Value Engineering", "Value realization", 2, 3500, 900, .10, 90,
      .90, .85, .40, .05),
    P("VAL-09", "Renewal & expansion brief", "Value Engineering", "Value realization", 2, 2500, 700, .10, 60,
      .85, .75, .40, .04),
    # ---- Deployment Engineering (Galaxy) ---------------------------------------------------------
    P("DEP-01", "Requirements workshop notes", "Deployment Engineering", "Discover", 1, 3500, 600, .10, 45,
      .85, .80, .50, .15),
    P("DEP-02", "Scoping & effort estimate", "Deployment Engineering", "Discover", 2, 2000, 800, .06, 90,
      .60, .50, .35, .08),
    P("DEP-03", "Data model mapping", "Deployment Engineering", "Build", 3, 4500, 1200, .12, 180, .75, .65,
      .30, .35, runaway=2.5),
    P("DEP-04", "Extraction & transformation code", "Deployment Engineering", "Build", 3, 1200, 900, .20,
      120, .80, .70, .45, .55, runaway=1.5),
    P("DEP-05", "Data pipeline debugging", "Deployment Engineering", "Build", 3, 3500, 800, .14, 90, .80,
      .70, .40, .50, runaway=3.0),
    P("DEP-06", "Test case generation", "Deployment Engineering", "Test & go-live", 2, 1500, 900, .08, 60,
      .85, .80, .45, .12),
    P("DEP-07", "Solution documentation", "Deployment Engineering", "Test & go-live", 1, 2500, 1000, .10,
      75, .90, .85, .55, .10),
    P("DEP-08", "Go-live checklist & runbook", "Deployment Engineering", "Test & go-live", 1, 1200, 600,
      .05, 40, .80, .75, .50, .06),
    P("DEP-09", "Adoption enablement materials", "Deployment Engineering", "Adopt & support", 2, 1500,
      1200, .08, 90, .85, .80, .50, .05),
]

FIRST_NAMES = ["Aiko", "Amara", "Andrei", "Anika", "Arjun", "Beatriz", "Bruno", "Camille", "Carlos", "Chiara",
               "Daniel", "Dara", "Elena", "Emeka", "Farah", "Felix", "Gabriela", "Hana", "Hugo", "Ibrahim",
               "Ines", "Ivan", "Jana", "Jonas", "Kaito", "Katarina", "Lars", "Leila", "Lucas", "Mara",
               "Mateo", "Mei", "Nadia", "Nikolai", "Noor", "Olivia", "Omar", "Paula", "Priya", "Rafael",
               "Rhea", "Sana", "Sebastian", "Sofia", "Tariq", "Thea", "Tomas", "Valentina", "Yara", "Zoe"]
LAST_NAMES = ["Abadi", "Almeida", "Andersen", "Bauer", "Bianchi", "Castillo", "Chen", "Costa", "Dubois", "Eriksson",
              "Fernandez", "Fischer", "Garcia", "Haddad", "Hoffmann", "Ivanov", "Jansen", "Kaplan", "Khan", "Kowalski",
              "Larsen", "Lopez", "Mahlangu", "Martin", "Meier", "Moreau", "Nakamura", "Novak", "Okafor", "Olsen",
              "Park", "Patel", "Petrov", "Ramos", "Rossi", "Sato", "Schmidt", "Silva", "Singh", "Tanaka",
              "Torres", "Varga", "Vogel", "Weber", "Wilson", "Yilmaz", "Zhang", "Zimmermann", "Nieminen", "Bernard"]
JOB_TITLES = {
    "Sales": {"junior": "Associate Account Executive", "mid": "Account Executive",
              "senior": "Senior Account Executive", "manager": "Sales Manager"},
    "Value Engineering": {"junior": "Associate Value Engineer", "mid": "Value Engineer",
                          "senior": "Senior Value Engineer", "manager": "Value Engineering Manager"},
    "Deployment Engineering": {"junior": "Associate Deployment Engineer", "mid": "Deployment Engineer",
                               "senior": "Senior Deployment Engineer", "manager": "Deployment Engineering Manager"},
}

INDUSTRIES = ["Manufacturing", "Banking & Insurance", "Life Sciences", "Retail & CPG", "Energy & Utilities",
              "Automotive", "Telecom & Media", "Logistics"]
# journey stage of an account decides which roles work on it
ROLE_ACCOUNT_STAGES = {
    "Sales": ["Prospect", "Evaluation"],
    "Value Engineering": ["Prospect", "Evaluation", "Live"],
    "Deployment Engineering": ["Implementation", "Live"],
}

AGENT_CONTEXT_FACTOR = 25.0   # input-token inflation of an agent step vs a single chat prompt
CHAT_CONTEXT_FACTOR = 2.5    # attached documents, transcripts, CRM records
TIME_RECLAIM = 0.4           # share of saved minutes that turns into usable capacity

HOUR_PROBS = np.array(
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.005, 0.01, 0.03, 0.08, 0.11, 0.12, 0.10,
     0.07, 0.08, 0.11, 0.11, 0.09, 0.06, 0.03, 0.02, 0.01, 0.005, 0.0, 0.0]
)
HOUR_PROBS = HOUR_PROBS / HOUR_PROBS.sum()


# ----------------------------------------------------------------------------
# Table builders
# ----------------------------------------------------------------------------
def build_processes():
    proc = pd.DataFrame(PROCESSES)
    # one shared-library template per process (Phase 3 "plug & play" agent library)
    rng = np.random.default_rng(0)
    lib = pd.DataFrame(
        {
            "template_id": [f"TPL-{i + 1:03d}" for i in range(len(proc))],
            "process_id": proc["process_id"],
            "process_name": proc["process_name"],
            "role": proc["role"],
            "recommended_tier": proc["required_tier"],
            "token_efficiency": rng.uniform(0.55, 0.85, len(proc)).round(2),  # token share vs ad hoc
            "requires_tech_skill": (proc["required_tier"] == 3) & (proc["role"] == "Deployment Engineering"),
        }
    )
    return proc, lib


def build_accounts(n, rng):
    """Anonymised customer accounts (deliberately not real company names)."""
    stage = rng.choice(["Prospect", "Evaluation", "Implementation", "Live"], n, p=[.30, .20, .20, .30])
    return pd.DataFrame(
        {
            "account_id": [f"ACC-{i + 1:03d}" for i in range(n)],
            "industry": rng.choice(INDUSTRIES, n),
            "region": rng.choice(list(REGIONS), n, p=list(REGIONS.values())),
            "journey_stage": stage,
            "arr_potential_usd": (rng.lognormal(np.log(450_000), 0.7, n) // 1000 * 1000).astype(int),
            "attention": rng.lognormal(0, 0.9, n),  # heavy tail: a few key accounts absorb most AI work
        }
    )


def build_employees(n, rollout_mean, rollout_sd, n_days, rng):
    rows = []
    counts = {r: int(round(n * c["share"])) for r, c in ROLES.items()}
    regs, pr = list(REGIONS), np.array(list(REGIONS.values()))
    for role, k in counts.items():
        cfg = ROLES[role]
        region = rng.choice(regs, k, p=pr)
        savvy = np.clip(rng.beta(2, 2, k) + cfg["savvy"], 0.02, 0.98)
        adopt = (np.clip(rng.normal(rollout_mean, rollout_sd, k), 0, None) + cfg["lag"]).astype(int)
        churner = rng.random(k) < 0.25 * (1.1 - savvy)
        churn = np.where(churner, adopt + rng.integers(30, 150, k), 10**6)
        prog = cfg["program"][:3].upper()
        rows.append(
            pd.DataFrame(
                {
                    "role": role,
                    "program": cfg["program"],
                    "region": region,
                    "team_id": [f"{prog}-{r[:4].upper()}-{rng.integers(1, TEAMS_PER_REGION + 1)}" for r in region],
                    "seniority": rng.choice(["junior", "mid", "senior", "manager"], k, p=[.30, .40, .20, .10]),
                    "tech_savviness": savvy.round(3),
                    "activity_level": rng.lognormal(0, 0.7, k).round(3),
                    "adoption_day": np.minimum(adopt, n_days - 1),
                    "churn_day": churn,
                    "is_planned_churner": churner,
                }
            )
        )
    emp = pd.concat(rows, ignore_index=True)
    emp.insert(0, "employee_id", [f"E{i + 1:04d}" for i in range(len(emp))])
    # fictional, unique names from a separate RNG so the simulation's random stream is untouched
    nrng = np.random.default_rng(7)
    pick = nrng.choice(len(FIRST_NAMES) * len(LAST_NAMES), len(emp), replace=False)
    emp.insert(1, "employee_name", [f"{FIRST_NAMES[p // len(LAST_NAMES)]} {LAST_NAMES[p % len(LAST_NAMES)]}"
                                    for p in pick])
    # agent power-users vs sceptics: lognormal multiplier (mean 1) on how often a person delegates to an agent
    sigma = 0.8
    emp["agent_affinity"] = nrng.lognormal(-sigma ** 2 / 2, sigma, len(emp))
    emp.insert(2, "job_title", [JOB_TITLES[r][sn] for r, sn in zip(emp["role"], emp["seniority"])])
    add_experience_and_hours(emp)
    return emp


def add_experience_and_hours(emp):
    """Tenure, official AI training and weekly hours. Separate RNG: the main random stream is untouched.

    Assumptions (documented in README):
      - months_in_company grows with seniority; months_in_position is a share of it (never longer).
      - received_ai_training is somewhat more likely for tech-savvy people, but far from certain.
      - weekly_work_hours centres near 38 (managers a little higher).
      - exp_idx (0-1 percentile of tenure) and received_ai_training make people use smaller, right-sized models, waste
        fewer tokens, fail and retry less, and use library agents more -> higher cost efficiency (successful tasks per $).
      - weekly hours follow an inverted U: output quality and model discipline are best around 37 h and fall off
        below ~30 h and above ~40 h (fatigue). hours_pen = ((hours - 37) / 10)^2.
      - more hours also means proportionally more work items (hours / 40).
    exp_idx and hours_pen are model internals and are dropped from the CSV.
    """
    g = np.random.default_rng(11)
    n = len(emp)
    base = emp["seniority"].map({"junior": 14, "mid": 36, "senior": 70, "manager": 96}).to_numpy()
    company = np.maximum(3, np.rint(base * g.lognormal(0, 0.45, n))).astype(int)
    position = np.clip(np.rint(company * g.beta(2.2, 2.8, n)), 1, company).astype(int)
    trained = g.random(n) < np.clip(0.40 + 0.25 * (emp["tech_savviness"].to_numpy() - 0.5), 0.05, 0.95)
    bump = emp["seniority"].map({"junior": 0.0, "mid": 0.0, "senior": 1.0, "manager": 3.0}).to_numpy()
    hours = np.clip(38 + bump + g.normal(0, 6, n), 26, 60).round(1)
    emp["months_in_position"] = position
    emp["months_in_company"] = company
    emp["received_ai_training"] = trained
    emp["weekly_work_hours"] = hours
    emp["exp_idx"] = (0.6 * pd.Series(company).rank(pct=True) + 0.4 * pd.Series(position).rank(pct=True)).to_numpy()
    emp["hours_pen"] = np.minimum(((hours - 37) / 10) ** 2, 2.0)


def role_arrays(proc):
    """Per-role numpy views of the process table for fast vector indexing."""
    out = {}
    for role, g in proc.groupby("role", sort=False):
        w = g["weight"].to_numpy()
        out[role] = dict(
            idx=g.index.to_numpy(),            # position in the global process table
            ids=g["process_id"].to_numpy(),
            names=g["process_name"].to_numpy(),
            stage=g["journey_stage"].to_numpy(),
            req=g["required_tier"].to_numpy(),
            tin=g["mean_input_tokens"].to_numpy(),
            tout=g["mean_output_tokens"].to_numpy(),
            w=w / w.sum(),
            minutes=g["manual_minutes"].to_numpy(),
            suit=g["agent_suitability"].to_numpy(),
            ag_save=g["agent_time_saving"].to_numpy(),
            ch_save=g["chat_time_saving"].to_numpy(),
            prop=g["agent_propensity"].to_numpy(),
            runaway=g["runaway_mult"].to_numpy(),
            cust=g["customer_facing"].to_numpy(),
        )
    return out


def simulate(emp, proc, lib, accounts, start, n_days, library_launch_day, rng):
    tier_lookup = MODELS.set_index("tier")
    RA = role_arrays(proc)
    tpl_of = lib["template_id"].to_numpy()
    eff_of = lib["token_efficiency"].to_numpy()
    n_proc = len(proc)
    n_months = 12
    work = np.zeros((len(emp), n_months, n_proc, 3), dtype=np.int32)  # [manual, chat, agent]

    dates_all = start + pd.to_timedelta(np.arange(n_days), unit="D")
    month_of_day = ((dates_all.year - start.year) * 12 + dates_all.month - start.month).to_numpy()
    month_of_day = np.minimum(month_of_day, n_months - 1)

    # account pools by (role, region)
    pools = {}
    for role, stages in ROLE_ACCOUNT_STAGES.items():
        for reg in REGIONS:
            a = accounts[(accounts["journey_stage"].isin(stages)) & (accounts["region"] == reg)]
            pools[(role, reg)] = (a["account_id"].to_numpy(), (a["attention"] / a["attention"].sum()).to_numpy())

    chunks = []
    for ei, e in enumerate(emp.itertuples(index=False)):
        cfg, ra = ROLES[e.role], RA[e.role]
        days = np.arange(n_days)
        active = (days >= e.adoption_day) & (days < e.churn_day)
        maturity = np.where(active, 0.3 + 0.7 * (1 - np.exp(-(days - e.adoption_day) / 45)), 0.0)
        weekend = dates_all.day_of_week >= 5
        qtr_end = (dates_all.month % 3 == 0) & (dates_all.day >= 15)
        season = 1 + 0.6 * (qtr_end & (e.role in ("Sales", "Value Engineering")))
        lam = cfg["rate"] * e.activity_level * (e.weekly_work_hours / 40) * np.where(weekend, 0.08, 1.0) * season
        n_items = rng.poisson(lam)
        N = int(n_items.sum())
        if N == 0:
            continue
        day_idx = np.repeat(days, n_items)
        mat = maturity[day_idx]

        # ---- which process, AI-assisted or manual, chat or agent
        pi = rng.choice(len(ra["w"]), size=N, p=ra["w"])
        fit = 0.6 + 0.4 * ra["suit"][pi]
        p_ai = np.clip(cfg["base_ai"] * mat * np.clip(0.35 + 0.9 * e.tech_savviness, 0.2, 1.1) * fit, 0, 0.97)
        is_ai = rng.random(N) < p_ai
        p_agent = np.clip(ra["prop"][pi] * mat * (0.4 + e.tech_savviness) * cfg["agent_mult"] * e.agent_affinity * 2.0,
                          0, 0.85)
        is_agent = is_ai & (rng.random(N) < p_agent)

        # ---- work-volume bookkeeping (every item, AI or not)
        gp = ra["idx"][pi]
        kind = np.where(~is_ai, 0, np.where(is_agent, 2, 1))
        m_idx = month_of_day[day_idx]
        np.add.at(work[ei], (m_idx, gp, kind), 1)

        # ---- events only for AI-assisted items
        sel = np.flatnonzero(is_ai)
        if sel.size == 0:
            continue
        n = sel.size
        pi, day_idx, is_agent, mat, gp = pi[sel], day_idx[sel], is_agent[sel], mat[sel], gp[sel]
        hours = rng.choice(24, size=n, p=HOUR_PROBS)
        ts = (start + pd.to_timedelta(day_idx, unit="D") + pd.to_timedelta(hours, unit="h")
              + pd.to_timedelta(rng.integers(0, 3600, n), unit="s"))
        required, m_in, m_out = ra["req"][pi], ra["tin"][pi], ra["tout"][pi]

        # ---- shared library (only after launch; non-technical users benefit most)
        ramp = np.clip((day_idx - library_launch_day) / 90, 0, 1)
        is_lib = rng.random(n) < np.clip(ramp * (0.25 + 0.50 * (1 - e.tech_savviness)) * (1 + 0.3 * e.received_ai_training), 0, 0.95)
        tpl_id = np.where(is_lib, tpl_of[gp], None)
        eff = np.where(is_lib, eff_of[gp], 1.0)
        # prompt discipline: experienced / trained people waste fewer tokens, tired people more (inverted-U in hours)
        eff = eff * np.clip(1 - 0.20 * e.exp_idx - 0.20 * e.received_ai_training + 0.20 * e.hours_pen, 0.55, 1.5)

        # ---- model choice: lazy default to the biggest model -> oversized; a few cost-cutters -> undersized
        p_large = np.clip(0.75 * (1 - e.tech_savviness) + 0.10 - 0.12 * e.exp_idx - 0.12 * e.received_ai_training
                          + 0.08 * e.hours_pen, 0.03, 0.85)
        r = rng.random(n)
        tier = np.where(r < p_large, 3, required)
        tier = np.where((r >= p_large) & (r < p_large + 0.07), np.maximum(1, required - 1), tier)
        tier = np.where(is_lib & (rng.random(n) < 0.95), required, tier)

        # ---- agent run shape
        steps = np.where(is_agent, np.maximum(2, rng.lognormal(np.log(6), 0.5, n)).round(), 1).astype(int)
        runaway = is_agent & (rng.random(n) < 0.004 * ra["runaway"][pi])
        steps = np.where(runaway, np.minimum(steps * rng.uniform(30, 100, n), 400).astype(int), steps)
        tool_calls = np.where(is_agent, np.round(steps * rng.uniform(1.0, 2.5, n)), 0).astype(int)
        tools, tp = zip(*TOOLS[e.role])
        primary_tool = np.where(is_agent, rng.choice(tools, size=n, p=tp), None)

        # ---- tokens
        # agents re-read accumulated context and tool outputs on every step
        ctx = np.where(is_agent, AGENT_CONTEXT_FACTOR, CHAT_CONTEXT_FACTOR)
        tok_in = rng.lognormal(np.log(m_in), 0.6) * eff * steps * ctx
        tok_out = rng.lognormal(np.log(m_out), 0.5) * eff * np.where(is_agent, steps * 0.6, 1.0)
        cache_share = np.where(is_agent, rng.beta(4, 3, n), np.where(is_lib, rng.beta(5, 2, n), 0.0))

        # ---- quality / retries
        gap = np.maximum(required - tier, 0)
        quality = np.clip(0.88 + 0.03 * e.exp_idx - 0.10 * e.hours_pen
                          - 0.22 * gap * (1 - 0.3 * e.exp_idx - 0.2 * e.received_ai_training)
                          + 0.03 * is_lib + rng.normal(0, 0.07, n), 0, 1)
        success = quality >= 0.70
        retries = np.where(success, (rng.random(n) < np.where(is_lib, 0.02, 0.05) * (1 - 0.5 * e.received_ai_training)).astype(int),
                           rng.integers(1, 4, n))
        mult = 1 + retries
        tok_in = (tok_in * mult).astype(int)
        tok_out = (tok_out * mult).astype(int)
        cached = (tok_in * cache_share).astype(int)

        def cost_for(t):
            pin = tier_lookup.loc[t, "price_in_per_m"].values
            pout = tier_lookup.loc[t, "price_out_per_m"].values
            disc = tier_lookup.loc[t, "cached_input_discount"].values
            return ((tok_in - cached) * pin + cached * pin * (1 - disc) + tok_out * pout) / 1e6

        cost, cost_right = cost_for(tier), cost_for(required)
        latency = tier_lookup.loc[tier, "base_latency_s"].values * rng.lognormal(0, 0.3, n) * (1 + tok_out / 2000)

        # ---- business value: manual minutes avoided when the run succeeds
        save = np.where(is_agent, ra["ag_save"][pi], ra["ch_save"][pi])
        minutes_saved = (ra["minutes"][pi] * save * rng.lognormal(0, 0.25, n) * (1 + 0.05 * is_lib)
                         * success * TIME_RECLAIM)
        value = minutes_saved / 60 * cfg["hourly"]

        # ---- customer account attribution
        account = np.full(n, None, dtype=object)
        cust = ra["cust"][pi]
        pool_ids, pool_p = pools[(e.role, e.region)]
        if cust.any() and len(pool_ids):
            account[cust] = rng.choice(pool_ids, size=int(cust.sum()), p=pool_p)

        variant = rng.integers(0, 3, n)
        signature = np.where(is_lib, tpl_id, np.char.add(np.char.add(ra["ids"][pi].astype(str), "|v"),
                                                          variant.astype(str)))
        chunks.append(
            pd.DataFrame(
                {
                    "timestamp": ts, "employee_id": e.employee_id, "role": e.role, "program": e.program,
                    "team_id": e.team_id, "region": e.region,
                    "process_id": ra["ids"][pi], "process_name": ra["names"][pi],
                    "journey_stage": ra["stage"][pi], "account_id": account,
                    "workflow_signature": signature, "library_template_id": tpl_id,
                    "is_agent_run": is_agent, "agent_steps": steps, "primary_tool": primary_tool,
                    "tool_calls": tool_calls, "model_tier": tier,
                    "input_tokens": tok_in, "cached_input_tokens": cached, "output_tokens": tok_out,
                    "retry_count": retries, "cost_usd": cost.round(6), "latency_s": latency.round(2),
                    "quality_score": quality.round(3), "success": success,
                    "est_minutes_saved": minutes_saved.round(1), "est_value_usd": value.round(2),
                    # ---- ground-truth labels (unknown in real telemetry; used to validate analytics)
                    "required_tier": required, "is_oversized": tier > required, "is_undersized": tier < required,
                    "is_runaway": runaway, "cost_if_right_sized_usd": cost_right.round(6),
                }
            )
        )

    ev = pd.concat(chunks, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    ev.insert(0, "event_id", [f"EV{i + 1:08d}" for i in range(len(ev))])
    ev = ev.merge(MODELS[["tier", "model_name"]].rename(columns={"tier": "model_tier"}), on="model_tier")
    ev = ev.sort_values("event_id").reset_index(drop=True)
    return ev, work


def build_work_volume(work, emp, proc, start):
    """Team x month x process: all runs of the process, split manual / chat / agent."""
    E, M, Pn, _ = work.shape
    e_i, m_i, p_i = np.nonzero(work.sum(axis=3))
    df = pd.DataFrame(
        {
            "employee_id": emp["employee_id"].to_numpy()[e_i],
            "team_id": emp["team_id"].to_numpy()[e_i],
            "month": [(start + pd.DateOffset(months=int(m))).strftime("%Y-%m") for m in m_i],
            "process_id": proc["process_id"].to_numpy()[p_i],
            "manual_runs": work[e_i, m_i, p_i, 0],
            "ai_chat_runs": work[e_i, m_i, p_i, 1],
            "agent_runs": work[e_i, m_i, p_i, 2],
        }
    )
    df["total_runs"] = df[["manual_runs", "ai_chat_runs", "agent_runs"]].sum(axis=1)
    g = df.groupby(["team_id", "month", "process_id"], as_index=False)[["manual_runs", "ai_chat_runs", "agent_runs"]].sum()
    g["total_runs"] = g[["manual_runs", "ai_chat_runs", "agent_runs"]].sum(axis=1)
    return g, df.drop(columns="team_id")


def build_monthly_summary(ev, emp):
    """User-month feature table with a churn label (for predictive modelling)."""
    ev = ev.copy()
    ev["month"] = ev["timestamp"].dt.to_period("M")
    g = (
        ev.groupby(["employee_id", "month"])
        .agg(
            n_requests=("event_id", "count"),
            active_days=("timestamp", lambda s: s.dt.normalize().nunique()),
            total_cost_usd=("cost_usd", "sum"),
            total_tokens=("input_tokens", "sum"),
            share_frontier_model=("model_tier", lambda s: (s == 3).mean()),
            share_agent_runs=("is_agent_run", "mean"),
            share_library=("library_template_id", lambda s: s.notna().mean()),
            success_rate=("success", "mean"),
            avg_retries=("retry_count", "mean"),
            value_usd=("est_value_usd", "sum"),
        )
        .reset_index()
    )
    waste = ev.assign(w=ev["cost_usd"] - ev["cost_if_right_sized_usd"]).groupby(["employee_id", "month"])["w"].sum()
    g["wasted_cost_usd"] = g.set_index(["employee_id", "month"]).index.map(waste).values
    last_month = ev["month"].max()
    g["m_ord"] = g["month"].map(lambda m: m.ordinal)
    active = set(zip(g["employee_id"], g["m_ord"]))
    g["churned_next_2m"] = [
        ((i, o + 1) not in active) and ((i, o + 2) not in active) and (o + 2 <= last_month.ordinal)
        for i, o in zip(g["employee_id"], g["m_ord"])
    ]
    g["month"] = g["month"].astype(str)
    g = g.drop(columns="m_ord").merge(emp[["employee_id", "role", "team_id", "seniority", "tech_savviness"]],
                                      on="employee_id")
    return g.round(4)


def build_budgets(ev):
    """Illustrative flat token budget per team: ~110% of that team's average active-month spend."""
    m = ev.groupby(["team_id", ev["timestamp"].dt.to_period("M").astype(str).rename("month")])["cost_usd"].sum()
    avg = m.groupby("team_id").mean()
    months = sorted(m.index.get_level_values("month").unique())
    rows = [dict(team_id=t, month=mo, budget_usd=round(float(avg[t]) * 1.10, -1)) for t in avg.index for mo in months]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--employees", type=int, default=220)
    ap.add_argument("--accounts", type=int, default=90)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--start", default="2025-12-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rollout-mean", type=float, default=60, help="mean adoption day")
    ap.add_argument("--rollout-sd", type=float, default=45)
    ap.add_argument("--library-launch-day", type=int, default=240)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    start = pd.Timestamp(a.start)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    proc, lib = build_processes()
    accounts = build_accounts(a.accounts, rng)
    emp = build_employees(a.employees, a.rollout_mean, a.rollout_sd, a.days, rng)
    ev, work = simulate(emp, proc, lib, accounts, start, a.days, a.library_launch_day, rng)
    volume, volume_emp = build_work_volume(work, emp, proc, start)
    monthly = build_monthly_summary(ev, emp)
    budgets = build_budgets(ev)

    roles = pd.DataFrame([dict(role=r, program=c["program"], title=c["title"], hourly_cost_usd=c["hourly"])
                          for r, c in ROLES.items()])
    teams = (emp.groupby(["team_id", "role", "program", "region"]).size().rename("headcount").reset_index())
    emp_out = emp.assign(adoption_date=(start + pd.to_timedelta(emp["adoption_day"], unit="D")).dt.date
                         ).drop(columns=["adoption_day", "churn_day", "agent_affinity", "exp_idx", "hours_pen"])

    emp_out.to_csv(out / "employees.csv", index=False)
    teams.to_csv(out / "teams.csv", index=False)
    roles.to_csv(out / "roles.csv", index=False)
    MODELS.to_csv(out / "models.csv", index=False)
    proc.to_csv(out / "processes.csv", index=False)
    lib.to_csv(out / "agent_library.csv", index=False)
    accounts.drop(columns="attention").to_csv(out / "accounts.csv", index=False)
    ev.to_csv(out / "usage_events.csv", index=False)
    monthly.to_csv(out / "monthly_user_summary.csv", index=False)
    volume.to_csv(out / "work_volume_monthly.csv", index=False)
    volume_emp.to_csv(out / "work_volume_employee_monthly.csv", index=False)
    budgets.to_csv(out / "budgets.csv", index=False)

    total = ev["cost_usd"].sum()
    waste = (ev["cost_usd"] - ev["cost_if_right_sized_usd"]).clip(lower=0).sum()
    print(f"Wrote 12 tables to {out.resolve()}")
    print(f"  employees: {len(emp_out)} | teams: {len(teams)} | processes: {len(proc)} | accounts: {len(accounts)}")
    print(f"  events: {len(ev):,} | user-months: {len(monthly):,}")
    print(f"  total token cost: ${total:,.0f} | avoidable via right-sizing: ${waste:,.0f} ({waste / total:.1%})")
    print(f"  estimated value of time saved: ${ev['est_value_usd'].sum():,.0f}")
    print(f"  oversized: {ev['is_oversized'].mean():.1%} | undersized: {ev['is_undersized'].mean():.1%} "
          f"| runaway agent runs: {int(ev['is_runaway'].sum())}")
    tv = volume[["manual_runs", "ai_chat_runs", "agent_runs"]].sum()
    print(f"  all work: manual {tv.manual_runs / tv.sum():.1%} | chat {tv.ai_chat_runs / tv.sum():.1%} "
          f"| agent {tv.agent_runs / tv.sum():.1%}")


if __name__ == "__main__":
    main()
