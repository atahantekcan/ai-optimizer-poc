"""
AI Cost & Adoption Intelligence (proof of concept).

Run:
    streamlit run app.py

Entrypoint / router only: sets up the theme once and registers the screens in views/.
Shared logic lives in data_layer.py (metrics), kpis.py (card rows) and theme.py (look & feel).
"""

import streamlit as st

import theme as ct

ct.setup("AI Cost & Adoption Intelligence")
ct.topbar()

pages = [
    st.Page("views/overview.py", title="Executive overview", icon=":material/dashboard:", default=True),
    st.Page("views/team_detail.py", title="Team detail", icon=":material/groups:"),
    st.Page("views/ask_data.py", title="Ask the data", icon=":material/chat:"),
]
st.navigation(pages).run()
