"""Employee segments from a PCA on usage behaviour, tenure, training and working hours.

Pipeline (full period, one label per employee so it stays stable when dashboard filters change):
  1. 20 per-employee measures (cost, volume, adoption, quality, cost efficiency, tech savviness, tenure, training, hours)
  2. log-transform skewed measures, add |weekly hours - 37| so the inverted U becomes linear, z-score WITHIN team
     (so segments describe behaviour relative to team peers, not which team someone is on)
  3. PCA, first 4 components (about 66% of variance), k-means with k = 4 (fixed seed, deterministic)
  4. segments are named by rule from their profile, so the names survive a data refresh
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from data_layer import hands_on_hours, load

N_COMPONENTS, N_SEGMENTS, SEED = 4, 4, 0
HOURS_SWEET_SPOT = 37

POWER, SEASONED, NEWCOMER, OVERSTRETCHED = ("Agent power users", "Seasoned & efficient", "Newcomers needing enablement",
                                            "Overstretched")
SEGMENTS = [POWER, SEASONED, NEWCOMER, OVERSTRETCHED]
SEGMENT_INFO = {
    POWER: ("Highest volume and agent use, very tech-savvy. Drive most of the spend.",
            "Keep them productive; review cost per task and agent step counts."),
    SEASONED: ("Long tenure, trained, light usage, cheapest per task and the best value per $.",
               "Use as role models; they are the next candidates to move from chat to agents."),
    NEWCOMER: ("Short time in role, rarely trained, often pick oversized models; high cost per task.",
               "Official AI training and shared agent templates."),
    OVERSTRETCHED: ("Working far above the 35–40 h range: many retries, low success, highest cost per task.",
                    "Workload review before more AI spend; simpler guard-rails."),
}


def _features(D: dict) -> pd.DataFrame:
    ev = D["events"]
    g = ev.groupby("employee_id").agg(
        spend=("cost_usd", "sum"), req=("event_id", "count"), ok=("success", "sum"), success=("success", "mean"),
        retry_rate=("retry_count", lambda s: (s > 0).mean()), oversized=("is_oversized", "mean"),
        excess=("excess_cost", "sum"), value=("est_value_usd", "sum"),
        adhoc=("library_template_id", lambda s: s.isna().mean()))
    g["cost_per_req"] = g["spend"] / g["req"]
    g["avoidable_share"] = g["excess"] / g["spend"]
    g["value_per_$"] = g["value"] / g["spend"]
    g["cost_efficiency"] = g["ok"] / g["spend"]
    h = hands_on_hours(D["volume_emp"], D["processes"]).groupby("employee_id")[
        ["hours_total", "total_runs", "ai_chat_runs", "agent_runs"]].sum()
    h["agent_share"] = h["agent_runs"] / h["total_runs"]
    h["chat_share"] = h["ai_chat_runs"] / h["total_runs"]
    h["min_per_task"] = h["hours_total"] * 60 / h["total_runs"]
    e = D["employees"].set_index("employee_id").copy()
    e["seniority_rank"] = e["seniority"].map({"junior": 1, "mid": 2, "senior": 3, "manager": 4})
    e["received_ai_training"] = e["received_ai_training"].astype(float)
    return e.join(g).join(h).fillna(0)


@st.cache_data(show_spinner="Computing employee segments…")
def employee_segments() -> pd.DataFrame:
    """One row per employee: segment, PCA coordinates (pc1..pc4)."""
    df = _features(load())
    cols = ["spend", "cost_per_req", "req", "agent_share", "chat_share", "min_per_task", "retry_rate", "success",
            "oversized", "avoidable_share", "adhoc", "value_per_$", "cost_efficiency", "tech_savviness",
            "activity_level", "seniority_rank", "months_in_position", "months_in_company", "received_ai_training",
            "weekly_work_hours"]
    X = df[cols].copy()
    for c in ["spend", "req", "cost_per_req", "value_per_$", "cost_efficiency", "months_in_position",
              "months_in_company"]:
        X[c] = np.log1p(X[c])
    X["hours_dev"] = (df["weekly_work_hours"] - HOURS_SWEET_SPOT).abs()
    Z = X.groupby(df["program"]).transform(lambda s: (s - s.mean()) / s.std()).fillna(0)
    pca = PCA(n_components=N_COMPONENTS, random_state=SEED).fit(Z)
    P = pca.transform(Z)
    km = KMeans(N_SEGMENTS, n_init=50, random_state=SEED).fit(P)
    df["cluster"] = km.labels_
    prof = df.groupby("cluster").agg(hours=("weekly_work_hours", "mean"), spend=("spend", "mean"),
                                     tenure=("months_in_company", "mean"))
    names = {prof["hours"].idxmax(): OVERSTRETCHED}
    rest = prof.drop(index=list(names))
    names[rest["spend"].idxmax()] = POWER
    rest = rest.drop(index=[c for c, n in names.items() if n == POWER])
    names[rest["tenure"].idxmin()] = NEWCOMER
    names.update({c: SEASONED for c in prof.index if c not in names})
    out = pd.DataFrame(P, index=df.index, columns=[f"pc{i + 1}" for i in range(N_COMPONENTS)])
    out["segment"] = df["cluster"].map(names)
    out.attrs["explained"] = pca.explained_variance_ratio_
    return out.reset_index()
