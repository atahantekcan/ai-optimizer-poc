"""Screen 3 - Ask the data: a chat assistant grounded in the same tables as the dashboards."""

import os

import streamlit as st

import theme as ct
from chat_agent import Data, ask

ct.header("Ask the data",
          "Ask what a metric means or why something happened. Answers come from the prototype's own tables, "
          "not from general knowledge.", eyebrow="AI assistant")


def get_key():
    if st.session_state.get("api_key"):
        return st.session_state["api_key"]
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    try:
        k = st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        return None
    return k if k and k.startswith("sk-") else None   # ignore the template placeholder


@st.cache_resource(show_spinner="Preparing data…")
def get_data():
    return Data()


key = get_key()
if not key:
    st.sidebar.markdown("### Anthropic API key")
    typed = st.sidebar.text_input("API key", type="password", help="Kept in this browser session only.")
    if typed:
        st.session_state["api_key"] = typed
        st.rerun()
    ct.insight("<b>Add an Anthropic API key to chat.</b> Paste it in the sidebar, set the ANTHROPIC_API_KEY "
               "environment variable, or put it in .streamlit/secrets.toml.")

SUGGESTIONS = [
    "What does “avoidable spend” mean?",
    "Why is Galaxy's token spend so much higher than Lunar's?",
    "Which processes should move to agents first, and why?",
    "Why did spend rise so quickly in the first months?",
    "What does “time spent” mean in the correlation view?",
    "Who has not adopted agents in Orbit?",
]
if "chat" not in st.session_state:
    st.session_state.chat = []
    st.session_state.tool_logs = []

c_clear = st.sidebar.button("Clear conversation", disabled=not st.session_state.chat)
if c_clear:
    st.session_state.chat, st.session_state.tool_logs = [], []
    st.rerun()

if not st.session_state.chat:
    st.markdown("**Try asking**")
    cols = st.columns(2)
    for i, q in enumerate(SUGGESTIONS):
        if cols[i % 2].button(q, key=f"sug{i}", width="stretch", disabled=not key):
            st.session_state.pending = q
            st.rerun()

logs = iter(st.session_state.tool_logs)
for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            lg = next(logs, [])
            if lg:
                with st.expander(f"Data queried ({len(lg)})"):
                    for c in lg:
                        st.code(f"{c['tool']}({c['input']})" + ("  # error" if c["error"] else ""), language="python")

prompt = st.chat_input("Ask about costs, adoption, time or any metric…", disabled=not key)
prompt = prompt or st.session_state.pop("pending", None)
if prompt and key:
    import anthropic

    st.session_state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Analysing the data…"):
            try:
                answer, log = ask(anthropic.Anthropic(api_key=key), get_data(), st.session_state.chat)
            except anthropic.AuthenticationError:
                st.session_state.pop("api_key", None)
                answer, log = "The API key was rejected. Please check it and try again.", []
            except anthropic.APIError as e:
                answer, log = f"The AI service returned an error: {e.__class__.__name__}. Please try again.", []
    st.session_state.chat.append({"role": "assistant", "content": answer})
    st.session_state.tool_logs.append(log)
    st.rerun()

ct.footnote()
