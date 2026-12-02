"""
Look & feel for the POC (light theme, greys and a green accent).

Design tokens:
  * Font        Poppins (400 for headings, tight negative letter-spacing, e.g. -1px at 2rem)
  * Theme       light: #FFF base, #F5F5F5 secondary, #E5E5E5 border, #666 / #8E8D8D muted text
  * Neutrals    greys
  * Highlight   green: #04CD24 in charts, #5CFE50 for fills
  * Semantic    success #0B9E23, danger #BF281B
  * Shape       4px radius on controls, 8px on large containers; bars have 4px rounded corners
  * Buttons     solid black, white text, 14px/18px
  * Logo        static/logo.png in the top bar

Usage in a page:
    import theme as ct
    ct.setup("Page title")           # page config + CSS + Plotly template
    ct.topbar(); ct.header("Title", "Subtitle")
    ct.kpi_row([ct.Kpi("Spend", "$12K", "+4%", bad_if_up=True), ...])
"""

import base64
from dataclasses import dataclass
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ----------------------------------------------------------------------------
# Tokens (light theme)
# ----------------------------------------------------------------------------
BG = "#FFFFFF"            # page
SURFACE = "#F5F5F5"       # cards, sidebar
BORDER = "#E5E5E5"
GRID = "#EBEBEB"
TEXT = "#000000"
TEXT_MID = "#666666"
TEXT_LOW = "#8E8D8D"
BLACK = "#000000"
GREY_DARK = "#4D4D4D"
GREY_MID = "#8E8D8D"
GREY_LIGHT = "#CBCBCB"
GREEN = "#04CD24"         # charts
GREEN_FILL = "#5CFE50"    # fills (highlight)
SUCCESS = "#0B9E23"
DANGER = "#BF281B"
WHITE = "#FFFFFF"

FONT = '"Poppins", "Helvetica Neue", Helvetica, Arial, sans-serif'

# One colour per customer-journey role so the same role looks the same on every screen.
ROLE_COLORS = {
    "Sales": GREY_MID,                # Lunar
    "Value Engineering": GREEN,       # Orbit
    "Deployment Engineering": BLACK,  # Galaxy
}
PROGRAM_OF_ROLE = {"Sales": "Lunar", "Value Engineering": "Orbit", "Deployment Engineering": "Galaxy"}
ROLE_COLORS_BY_LABEL = {f"{PROGRAM_OF_ROLE[r]} · {r}": c for r, c in ROLE_COLORS.items()}
# How the work gets done / agent adoption bands (agent = green everywhere)
MODE_COLORS = {"Manual": GREY_LIGHT, "AI chat": GREY_MID, "Agent": GREEN}
SEGMENT_COLORS = {"Agent power users": GREEN, "Seasoned & efficient": GREY_DARK,
                  "Newcomers needing enablement": GREY_LIGHT, "Overstretched": BLACK}
BAND_COLORS = {"Not adopted": GREY_LIGHT, "Developing": GREY_MID, "High adoption": GREEN}
COLORWAY = [BLACK, GREY_MID, GREEN, GREY_LIGHT, GREY_DARK, GREEN_FILL]
SEQUENTIAL = [[0, WHITE], [0.35, GREY_LIGHT], [1, BLACK]]
BAR_RADIUS = 4


def role_label(role: str) -> str:
    return f"{PROGRAM_OF_ROLE.get(role, '')} · {role}".strip(" ·")


# ----------------------------------------------------------------------------
# Plotly template
# ----------------------------------------------------------------------------
def _register_plotly_template():
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=FONT, size=12, color=TEXT),
        colorway=COLORWAY,
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        title=dict(font=dict(family=FONT, size=16, color=TEXT), x=0, xanchor="left", y=0.97, yanchor="top"),
        margin=dict(l=8, r=8, t=84, b=8),
        xaxis=dict(showgrid=False, linecolor=GREY_LIGHT, ticks="outside", tickcolor=GREY_LIGHT,
                   tickfont=dict(color=TEXT_MID), title=dict(font=dict(color=TEXT_MID)), zeroline=False),
        yaxis=dict(gridcolor=GRID, gridwidth=1, linecolor=BG, zeroline=False,
                   tickfont=dict(color=TEXT_MID), title=dict(font=dict(color=TEXT_MID))),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                    font=dict(color=TEXT_MID), title=dict(text="")),
        hoverlabel=dict(bgcolor=BLACK, font=dict(family=FONT, color=WHITE, size=12), bordercolor=BLACK),
        bargap=0.25,
        coloraxis=dict(colorscale=SEQUENTIAL,
                       colorbar=dict(outlinewidth=0, thickness=10, tickfont=dict(color=TEXT_MID))),
    )
    try:  # rounded bar corners need plotly >= 6; older versions just get square bars
        t.layout.barcornerradius = BAR_RADIUS
    except (ValueError, AttributeError):
        pass
    pio.templates["optimizer"] = t
    pio.templates.default = "optimizer"


_register_plotly_template()


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(height=height)
    return fig


# ----------------------------------------------------------------------------
# CSS
# ----------------------------------------------------------------------------
_CSS = f"""
@font-face {{ font-family: 'Poppins'; font-weight: 300; font-display: swap; src: url('app/static/fonts/Poppins-300.woff2') format('woff2'); }}
@font-face {{ font-family: 'Poppins'; font-weight: 400; font-display: swap; src: url('app/static/fonts/Poppins-400.woff2') format('woff2'); }}
@font-face {{ font-family: 'Poppins'; font-weight: 500; font-display: swap; src: url('app/static/fonts/Poppins-500.woff2') format('woff2'); }}
@font-face {{ font-family: 'Poppins'; font-weight: 600; font-display: swap; src: url('app/static/fonts/Poppins-600.woff2') format('woff2'); }}

html, body, .stApp, button, input, select, textarea {{ font-family: {FONT} !important; }}
.stApp {{ background: {BG}; color: {TEXT}; }}
.block-container {{ padding: 0 4rem 3rem !important; max-width: 1360px; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}

/* Headings: Poppins 400, tight tracking (heading scale) */
h1, h2, h3, h4, h5 {{ font-family: {FONT} !important; font-weight: 400 !important; color: {TEXT};
  line-height: 1.2 !important; }}
h1 {{ font-size: 2rem !important; letter-spacing: -1px; }}
h2 {{ font-size: 1.5rem !important; letter-spacing: -.5px; margin-top: 2.2rem !important; }}
h3 {{ font-size: 1.125rem !important; letter-spacing: -.2px; }}
p, li, label, .stMarkdown {{ font-size: .9375rem; line-height: 1.5; }}
.stCaption, [data-testid="stCaptionContainer"] {{ color: {TEXT_LOW}; }}

/* Top bar: black band with the logo (white-on-transparent version) */
.cel-topbar {{ background: {BLACK}; color: {WHITE}; margin: 0 -4rem 2rem; padding: 1.1rem 4rem;
  display: flex; align-items: center; gap: .9rem; border-bottom: 3px solid {GREEN_FILL}; }}
.cel-topbar .logo {{ height: 30px; width: auto; display: block; flex: none; }}
.cel-topbar .sep {{ width: 1px; height: 20px; background: #4d4d4d; }}
.cel-topbar .product {{ font-size: .9375rem; color: {GREY_LIGHT}; }}
.cel-topbar .tag {{ margin-left: auto; font-size: .75rem; color: {GREY_LIGHT}; border: 1px solid #4d4d4d;
  padding: 2px 10px; border-radius: 4px; }}

.cel-eyebrow {{ font-size: .75rem; letter-spacing: 1.5px; text-transform: uppercase; color: {TEXT_MID};
  font-weight: 500; margin-bottom: .25rem; }}
.cel-title {{ font-size: 2rem; letter-spacing: -1px; line-height: 1.2; margin: 0 0 .35rem; font-weight: 400; }}
.cel-sub {{ color: {TEXT_MID}; font-size: 1rem; max-width: 780px; margin-bottom: 1.5rem; }}

/* Section header with the manager questions */
.cel-section {{ display: flex; align-items: baseline; gap: .75rem; margin: 2.4rem 0 .9rem;
  padding-top: 1.2rem; border-top: 1px solid {BLACK}; }}
.cel-section .num {{ font-size: .75rem; color: {TEXT_MID}; font-weight: 500; letter-spacing: 1px; }}
.cel-section .t {{ font-size: 1.5rem; letter-spacing: -.5px; line-height: 1.2; }}
.cel-section .q {{ color: {TEXT_MID}; font-size: .875rem; margin-left: auto; }}
.cel-block-title {{ font-size: 1rem; font-weight: 500; margin: 1.6rem 0 .2rem; }}
.cel-block-sub {{ font-size: .8125rem; color: {TEXT_MID}; margin-bottom: .7rem; }}

/* KPI cards */
.cel-kpis {{ margin-bottom: 28px; display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; }}
.cel-kpi {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 16px 18px; background: {WHITE}; }}
.cel-kpi.dark {{ background: {BLACK}; border-color: {BLACK}; color: {WHITE}; }}
.cel-kpi.accent {{ background: {GREEN_FILL}; border-color: {GREEN_FILL}; color: {BLACK}; }}
.cel-kpi .l {{ font-size: .75rem; color: {TEXT_MID}; margin-bottom: 6px; }}
.cel-kpi.dark .l {{ color: {GREY_LIGHT}; }}
.cel-kpi.accent .l {{ color: #1d1d1d; }}
.cel-kpi .v {{ font-size: 1.875rem; letter-spacing: -1px; line-height: 1.1; font-weight: 400; }}
.cel-kpi .d {{ font-size: .75rem; margin-top: 8px; color: {TEXT_MID}; }}
.cel-kpi .d.good {{ color: {SUCCESS}; }}
.cel-kpi .d.bad {{ color: {DANGER}; }}
.cel-kpi.dark .d {{ color: {GREY_LIGHT}; }}
.cel-kpi.dark .d.good {{ color: {GREEN_FILL}; }}
.cel-kpi.dark .d.bad {{ color: #FFB5AF; }}
.cel-kpi.accent .d {{ color: #1d1d1d; }}

/* Insight callout */
.cel-insight {{ background: {SURFACE}; border-left: 4px solid {BLACK}; border-radius: 4px; padding: 14px 18px;
  font-size: .9375rem; margin: 14px 0; }}
.cel-insight b {{ font-weight: 600; }}
.cel-insight.warn {{ border-left-color: {DANGER}; }}

/* Footnote */
.cel-footnote {{ margin-top: 4rem; padding-top: 1rem; border-top: 1px solid {BORDER}; font-size: .75rem;
  color: {TEXT_LOW}; line-height: 1.5; }}

/* Sidebar */
[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ font-size: 1rem !important; }}

/* Controls */
.stButton > button, .stDownloadButton > button {{ background: {BLACK}; color: {WHITE}; border: 0;
  border-radius: 4px; font-size: .875rem; padding: .55rem 1.1rem; transition: background .3s ease-in-out; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ background: {GREY_DARK}; color: {WHITE}; }}
[data-baseweb="select"] > div, [data-baseweb="input"] > div {{ border-radius: 4px !important; }}
[data-baseweb="tag"], [data-tag] {{ background: {BORDER} !important; border-radius: 4px !important; }}
[data-baseweb="tag"], [data-baseweb="tag"] *, [data-tag], [data-tag] * {{ color: {BLACK} !important; }}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 24px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ padding: 10px 0; font-size: .9375rem; color: {TEXT_MID}; background: transparent; }}
.stTabs [aria-selected="true"] {{ color: {BLACK}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {BLACK}; height: 3px; }}

/* Tables */
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 8px; overflow: hidden; }}
"""


STATIC = Path(__file__).parent / "static"


def _logo_src() -> str:
    """Logo embedded as a data URI, so it shows without relying on static file serving."""
    return "data:image/png;base64," + base64.b64encode((STATIC / "logo.png").read_bytes()).decode()


def setup(page_title: str, icon=None):
    """Page config + global CSS. Call once, first thing in the entrypoint."""
    st.set_page_config(page_title=page_title, page_icon=icon or str(STATIC / "favicon.png"), layout="wide", initial_sidebar_state="expanded")
    inject_css()


def inject_css():
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)


FOOTNOTE = ("Prototype prepared for the Business Analytics course, ESADE FTMBA 2028 program. "
            "All data shown is entirely synthesized and does not reflect reality.")


def footnote():
    st.markdown(f'<div class="cel-footnote">{FOOTNOTE}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Components
# ----------------------------------------------------------------------------
def topbar(product: str = "AI Cost & Adoption Intelligence", tag: str = "POC · simulated data"):
    st.markdown(
        f'<div class="cel-topbar"><img class="logo" src="{_logo_src()}" alt="tokenwize">'
        f'<span class="sep"></span><span class="product">{product}</span><span class="tag">{tag}</span></div>',
        unsafe_allow_html=True,
    )


def header(title: str, subtitle: str = "", eyebrow: str = ""):
    eb = f'<div class="cel-eyebrow">{eyebrow}</div>' if eyebrow else ""
    sub = f'<div class="cel-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'{eb}<h1 class="cel-title">{title}</h1>{sub}', unsafe_allow_html=True)


def block_title(title: str, subtitle: str = ""):
    """Title above a chart/table block (outside the Plotly canvas)."""
    sub = f'<div class="cel-block-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="cel-block-title">{title}</div>{sub}', unsafe_allow_html=True)


def section(num: str, title: str, question: str = ""):
    q = f'<span class="q">{question}</span>' if question else ""
    st.markdown(f'<div class="cel-section"><span class="num">{num}</span><span class="t">{title}</span>{q}</div>',
                unsafe_allow_html=True)


@dataclass
class Kpi:
    label: str
    value: str
    delta: str = ""
    bad_if_up: bool = False     # e.g. spend: going up is bad
    tone: str = "default"       # default | dark (black card) | accent (green)
    delta_kind: str = "auto"    # auto | good | bad | neutral


def kpi_row(kpis, style: str = ""):
    cards = []
    for k in kpis:
        kind = k.delta_kind
        if kind == "auto":
            if k.delta.startswith("+"):
                kind = "bad" if k.bad_if_up else "good"
            elif k.delta.startswith(("-", "−")):
                kind = "good" if k.bad_if_up else "bad"
            else:
                kind = "neutral"
        cls = {"default": "", "dark": " dark", "accent": " accent"}[k.tone]
        d = f'<div class="d {kind}">{k.delta}</div>' if k.delta else ""
        cards.append(f'<div class="cel-kpi{cls}"><div class="l">{k.label}</div><div class="v">{k.value}</div>{d}</div>')
    st.markdown(f'<div class="cel-kpis" style="{style}">{"".join(cards)}</div>', unsafe_allow_html=True)


def insight(html: str, warn: bool = False):
    st.markdown(f'<div class="cel-insight{" warn" if warn else ""}">{html}</div>', unsafe_allow_html=True)
