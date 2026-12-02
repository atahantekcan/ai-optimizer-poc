# AI Cost & Adoption Intelligence (POC)

Prototype for senior managers of **Lunar** (Sales), **Orbit** (Value Engineering) and **Galaxy** (Deployment Engineering).
It answers two questions: **(1)** where do token costs go and where can we optimise, **(2)** which processes still need agents.

```
python simulate_data.py --seed 42 --out data   # regenerate synthetic data (~5 s)
streamlit run app.py                                     # run the prototype
```

## Files
| File | Purpose |
|---|---|
| `simulate_data.py` | Synthetic data for the three roles (26 processes, 220 employees, Dec 2025 – Nov 2026) |
| `data_layer.py` | Loading + the two core metrics (`waste_breakdown`, `process_opportunity`). Screens import from here |
| `static/logo.png`, `static/favicon.png` | Top-bar logo (embedded in the page) and browser-tab icon, cropped from `static/tokenwize_logo_negative.png` |
| `theme.py` | Design tokens, CSS, Plotly template, components (`topbar`, `section`, `kpi_row`, `insight`) |
| `app.py` | Entrypoint / router (theme + navigation) |
| `views/overview.py` | Screen 1: Executive overview (cost & optimisation, adoption opportunities) |
| `views/team_detail.py` | Screen 2: Team detail (one team, many regions: workflow steps, people & adoption bands, most expensive tasks) |
| `predictive.py` | Predictive models: next-month spend forecast vs budget (regression) and waste-risk watch list (classification) |
| `kpis.py` | KPI card rows shared by both screens |
| `static/fonts/` | Self-hosted Poppins (served via `enableStaticServing`) |
| `legacy/` | Previous generic 8-department prototype, kept for reference |

## Data tables (`data/`)
`usage_events` (one row per AI request/agent run: tokens, cost, model tier, quality, account, minutes saved, ground-truth waste labels) ·
`work_volume_monthly` (ALL work per team/month/process split manual / chat / agent, the basis for adoption gaps) · `work_volume_employee_monthly` (same, per employee: basis for adoption bands) ·
`processes` (26 processes: manual minutes, agent suitability, time saving, agent propensity) ·
`employees`, `teams`, `roles` (hourly cost), `accounts` (anonymised), `agent_library`, `budgets`, `models`, `monthly_user_summary`.

Key assumptions (all illustrative, not real company data): model prices, manual minutes per process, hourly cost per role,
40% of saved time becoming usable capacity, budgets set to ~110% of each team's average spend.

## Theme
Light theme · Poppins (400 headings, -1px tracking) · black/white base · greys instead of blue (by request) · green `#04CD24` / `#5CFE50`
· grey `#F5F5F5` / border `#E5E5E5` · 4px controls, 8px cards, 4px rounded bar corners.

## Adoption bands (Team detail)
Share of an employee's work done with agents: **<20% not adopted**, **20–40% developing**, **40%+ high adoption**.

## Added screens and features
- **Ask the data** (`views/ask_data.py`, `chat_agent.py`): chat assistant grounded in the prototype tables. Claude gets a metric glossary and four read-only aggregation tools (usage, workload, process opportunities, driver correlations). Needs an Anthropic API key: sidebar field, `ANTHROPIC_API_KEY` env var, or `.streamlit/secrets.toml`.
- **Usage by role** donut + table on Team detail (spend or AI requests by job title).
- **What drives cost and time?** correlation heatmap on the Executive overview (cost efficiency to be defined later).

## Data enrichment: tenure, AI training, weekly hours
`employees.csv` now has `months_in_position`, `months_in_company`, `received_ai_training` and `weekly_work_hours`. They are generated with a separate RNG (seed 11) and feed the simulation:
- **Tenure** grows with seniority; time in position is a share of time in company. More tenure raises cost efficiency (successful tasks per $): fewer oversized models, fewer wasted tokens, fewer failures.
- **Official AI training** (about 45% of staff) has the same direction: smaller right-sized models, fewer retries, more shared-library agents.
- **Weekly hours** follow an inverted U with its peak near 37 h: quality, token discipline and model choice worsen below about 30 h and above about 40 h (`hours_pen = ((h - 37) / 10)^2`). Hours also scale the number of work items (h / 40).
- Checked on the generated data: correlation with cost efficiency about +0.26 (months in position), +0.26 (months in company), +0.09 to +0.18 (training); efficiency peaks at 36–44 h and drops sharply above 48 h.

## Employee segments (PCA)
`segments.py` runs PCA (4 components, about 66% of variance) on 20 per-employee measures, z-scored within team, then k-means (k = 4, fixed seed). Segments are named by rule from their profile: **Agent power users**, **Seasoned & efficient**, **Newcomers needing enablement**, **Overstretched**. They appear in People & agent adoption, the employee table and the top-200 tasks table on Team detail, and the chat assistant can group by `segment`. Needs `scikit-learn`.

## Difference-in-differences (what actions deliver)
`did_analysis.py` (estimation, `diff-diff` library) and `did_view.py` (screens). Shown right below the card rows on both Executive overview (company-wide results + event-study charts) and Team detail (recommended actions with what each delivers).
- **Start using agents** (staggered adoption, Callaway–Sant'Anna): about −16 min per task, but about −73% cost efficiency (tasks per $).
- **Shared agent library launch** (low vs high tech-savviness, two-way fixed effects): about +23% cost efficiency, no reliable change in task time.
- Training, tenure and weekly hours have no start date and cannot be estimated with DiD.

## Predictive models
`predictive.py` (models, metrics, predictions; screens only call `spend_forecast()` / `waste_risk()` and draw). Both train on an employee-month panel rebuilt from `usage_events` (features of month *t*, target in *t+1*). **Splits are by time:** target months 2026-01 to 2026-08 train, 2026-09 to 2026-11 test; the final model is refitted on all months and predicts 2026-12. Thresholds, scalers and cutoffs are fitted on training data only. No plain time trend (spend ramps up until Jun, then is flat).

**1. Spend forecast vs budget** (Executive overview, section 04; the toggle hides all predictions and the error cards)
- Target: employee token spend 1, 2 and 3 months after the feature month (one model per horizon), summed to team level. Forecast months: 2026-12, 2027-01, 2027-02, from the 2026-11 features; the November budget is carried forward. Features: log spend in *t* and *t−1*, requests, active days, share of agent runs / frontier model / library templates, success rate, avg retries, months since adoption date, after-library-launch flag, seniority, tech savviness, tenure, AI training, weekly hours, team.
- Models: ridge vs gradient boosting (Huber loss), both on the log change in spend; the lower pooled test MAE wins (gradient boosting). Test months are the target months 2026-09 to 2026-11, for every horizon.
- The chart sums the team forecasts to department x region (9 lines); the band is the 10th–90th percentile of the test errors of those groups, per horizon. The table below it stays at team level.
- Dashboard cards: MAPE 30.3% and bias −1.0% (test months, all horizons pooled; MAPE by horizon 28% / 24% / 38%). Bias > 0 means the forecast is too high.

**2. Waste risk next month** (Team detail, section 04; follows team and region filters)
- Label: avoidable-spend share in *t+1* (oversized excess + runaway cost + retried attempts, over spend) in the top quartile; cutoff (0.53) from training months. `required_tier`/`model_tier` and `churned_next_2m` are not used.
- Features: same behaviour and profile fields, current / previous / to-date avoidable share and the `segments.py` segment. Behaviour features are standardised within each month (a pooled logistic model broke after the library launch).
- Models: logistic regression (balanced, scaled) vs random forest (balanced); highest test AUC wins (random forest). Threshold maximises F1 on training data (out-of-bag).
- Test scores vs naive "stays in the top quartile": ROC AUC 0.68 vs 0.58, precision 0.37 vs 0.24, recall 0.48 vs 0.24, F1 0.42 vs 0.24 (computed in `predictive.py`; the screen shows only the high-risk card, the top 15 and the drivers).

**Ask the data** has a `predictions` tool (3-month spend forecast per team, waste-risk watch list) and both metrics in its glossary.
