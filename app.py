"""
IBR2 — Cross-Border Consolidation under Tariffs
Interactive research dashboard (December 2026 edition).

Every figure on screen is read from a cited CSV in /data or computed from one when the page loads.
Nothing is simulated or typed in by hand.
"""
import os, math, json, datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
import plotly.express as px

# ------------------------------------------------------------------ palette
TEAL, TEAL_D, TEAL_L = "#0F4C5C", "#08303A", "#17788C"
ORANGE, ORANGE_L = "#E85D2F", "#F59A6E"
CREAM, INK, MUT = "#F7F3EC", "#14323A", "#5C7480"
SAND, MINT, GOLD = "#E9E1D3", "#3FBFC9", "#FFC844"
DATA_AS_AT = "13 December 2026"

st.set_page_config(page_title="IBR2 · Cross-Border Consolidation", page_icon="🌐",
                   layout="wide", initial_sidebar_state="collapsed")

_HERE = os.path.dirname(os.path.abspath(__file__))


def _data_dir():
    for cand in (os.path.join(_HERE, "data"), _HERE):
        if os.path.exists(os.path.join(cand, "frame.csv")):
            return cand
    return None


DATA = _data_dir()
REQUIRED = ["frame.csv", "tar_panel.csv", "tariff_schedule.csv", "crosswalk.csv",
            "macro_context.csv", "deals.csv"]
_missing = [f for f in REQUIRED if DATA is None or not os.path.exists(os.path.join(DATA, f))]
if _missing:
    st.title("Data files not found")
    st.error("These files are missing from the repository: " + ", ".join(_missing) +
             ". Put them in a `data/` folder next to `app.py`.")
    st.stop()


@st.cache_data
def load(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return pd.DataFrame()
    return pd.read_csv(p, encoding="utf-8-sig")


frame, panel, sched = load("frame.csv"), load("tar_panel.csv"), load("tariff_schedule.csv")
cross, macro, deals_raw = load("crosswalk.csv"), load("macro_context.csv"), load("deals.csv")
recent, coverage = load("recent_deals.csv"), load("coverage.csv")

# ------------------------------------------------------------- definitions
BLOCS = {
    "USMCA": {"United States", "Canada", "Mexico"},
    "EU single market": {"Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czechia", "Denmark",
                         "Estonia", "Finland", "France", "Germany", "Greece", "Hungary", "Ireland", "Italy",
                         "Latvia", "Lithuania", "Luxembourg", "Malta", "Netherlands", "Poland", "Portugal",
                         "Romania", "Slovakia", "Slovenia", "Spain", "Sweden", "Norway", "Iceland",
                         "Liechtenstein"},
    "RCEP": {"Australia", "Brunei", "Cambodia", "China", "Indonesia", "Japan", "Laos", "Malaysia",
             "Myanmar", "New Zealand", "Philippines", "Singapore", "South Korea", "Thailand", "Vietnam"},
}
EU_IDX = {"DAX", "CAC 40", "FTSE MIB", "IBEX 35", "AEX", "OMXS30", "OMXH25", "OMXC25", "BEL 20", "OBX"}
START = {"steel": "2018-03-23", "aluminium": "2018-03-23", "copper": "2025-08-01", "autos": "2025-04-03",
         "autoparts": "2025-05-03", "mhdv": "2025-11-01", "lumber": "2025-10-14", "uas": "2026-09-03"}
REGIME_NAME = {"steel": "Steel", "aluminium": "Aluminium", "copper": "Copper", "autos": "Autos",
               "autoparts": "Auto parts", "mhdv": "Heavy vehicles", "lumber": "Timber & lumber",
               "uas": "Drones", "none": "No Section 232 duty"}
# Country centres (lon, lat), hand-set so overseas territories do not pull the point away
LL = {
    "United States": (-97, 39), "Canada": (-106, 56), "Mexico": (-102, 23.5), "United Kingdom": (-2, 53.5),
    "Germany": (10.4, 51.1), "France": (2.4, 46.6), "Netherlands": (5.3, 52.2), "Italy": (12.6, 42.8),
    "Spain": (-3.7, 40.3), "Switzerland": (8.2, 46.8), "Ireland": (-8, 53.2), "Sweden": (16, 62),
    "Denmark": (9.5, 56), "Finland": (26, 64), "Belgium": (4.5, 50.6), "Slovenia": (14.8, 46.1),
    "Australia": (134, -25.5), "India": (79, 22), "South Africa": (24.5, -29), "Japan": (138.5, 36.5),
    "China": (104, 35), "Israel": (35, 31.4), "Brazil": (-52, -10.5), "Argentina": (-64, -34),
    "Botswana": (24, -22), "Chile": (-71, -33), "Hong Kong": (114.2, 22.3), "Indonesia": (113, -1),
    "Luxembourg": (6.1, 49.8), "Mozambique": (35, -18), "Norway": (9, 61), "Poland": (19.4, 52),
    "United Arab Emirates": (54.3, 24), "Portugal": (-8.2, 39.6), "Turkey": (35, 39),
    "South Korea": (127.8, 36.4), "Austria": (14.5, 47.5), "Kuwait": (47.6, 29.3), "Romania": (25, 45.9),
    "Saudi Arabia": (45, 24), "Uzbekistan": (64.5, 41.4),
}


def clean_country(c):
    c = str(c)
    if c.startswith("Germany ("):
        return "Germany"
    return c


def region_of(c):
    c = clean_country(c)
    if c in BLOCS["USMCA"]:
        return "North America (USMCA)"
    if c in BLOCS["EU single market"]:
        return "EU single market"
    if c in BLOCS["RCEP"]:
        return "Asia-Pacific (RCEP)"
    if c in ("United Kingdom", "Switzerland", "Turkey"):
        return "UK, Switzerland, Turkey"
    if c.startswith("Multiple"):
        return "Several countries"
    return "Rest of world"


def pdate(x):
    for f in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return pd.to_datetime(str(x), format=f)
        except Exception:
            pass
    return pd.NaT


def classify(a, t):
    if not a or not t:
        return None, "incomplete", "Both countries are needed."
    if a == t:
        return None, "domestic", "Not cross-border; excluded by the sampling rule."
    A = {b for b, m in BLOCS.items() if a in m}
    T = {b for b, m in BLOCS.items() if t in m}
    sh = A & T
    if not sh:
        return 0, "cross-bloc", "No shared trade agreement."
    if len(sh) > 1 or len(A) > 1 or len(T) > 1:
        return 0, "cross-bloc (coded conservatively)", "Overlapping agreements; coded 0 by the rule."
    return 1, "regional", f"Both inside {next(iter(sh))}."


# ---------------------------------------------------------- build deal table
@st.cache_data
def build_deals(d, f):
    d = d.copy()
    fm = f.drop_duplicates("Company").set_index("Company")
    d["status"] = d["acquirer_company"].map(fm["Status"])
    d["regime"] = d["acquirer_company"].map(fm["s232 regime"])
    d["exposure"] = d["acquirer_company"].map(fm["Exposure direction"])
    d["index"] = d["acquirer_company"].map(fm["Index"])
    d["ann"] = d["announce_date"].map(pdate)
    d.loc[d["ann"].isna(), "ann"] = d.loc[d["ann"].isna(), "complete_date"].map(pdate)
    d["line"] = pd.to_datetime(d["regime"].map(START).fillna("2018-03-23"))
    d["post"] = (d["ann"] >= d["line"]).astype(int)
    d["period"] = d["post"].map({1: "After", 0: "Before"})
    d["year"] = d["ann"].dt.year
    d["same_bloc"] = pd.to_numeric(d["same_bloc"], errors="coerce").fillna(0).astype(int)
    d["val"] = pd.to_numeric(d["deal_value_usd_m"], errors="coerce")
    d["home"] = np.where(d["index"].isin(EU_IDX), "Europe",
                         np.where(d["acquirer_country"] == "United States", "United States", "Other"))
    d["tgt"] = d["target_country"].map(clean_country)
    d["kind"] = d["same_bloc"].map({1: "Regional", 0: "Cross-bloc"})
    return d


deals = build_deals(deals_raw, frame)
clean = deals[deals["doubtful"] != "Y"].copy()


def share_tbl(df, col="same_bloc", by=("status", "period")):
    g = df.groupby(list(by))[col].agg(["sum", "count"])
    return {k: (int(r["sum"]), int(r["count"])) for k, r in g.iterrows()}


def pct(t):
    return 100 * t[0] / t[1] if t and t[1] else float("nan")


def lpm_did(df, col="same_bloc"):
    """Linear probability model y = a + b*Treated + c*After + d*Treated*After, HC1 robust SE."""
    df = df[df["status"].isin(["Treated", "Control"])]
    tr = (df["status"] == "Treated").astype(float).values
    po = df["post"].astype(float).values
    X = np.column_stack([np.ones(len(df)), tr, po, tr * po])
    y = df[col].astype(float).values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    n, k = X.shape
    XtX = np.linalg.inv(X.T @ X)
    meat = (X * res[:, None]).T @ (X * res[:, None])
    V = XtX @ meat @ XtX * n / (n - k)
    se = math.sqrt(V[3, 3])
    p = math.erfc(abs(beta[3] / se) / math.sqrt(2))
    return beta[3] * 100, se * 100, p


T22 = share_tbl(clean)
DID = (pct(T22[("Treated", "After")]) - pct(T22[("Treated", "Before")])) - \
      (pct(T22[("Control", "After")]) - pct(T22[("Control", "Before")]))
LPM_B, LPM_SE, LPM_P = lpm_did(clean)
nonus = clean[clean["acquirer_country"] != "United States"].copy()
nonus["into_us"] = (nonus["target_country"] == "United States").astype(int)
WALL = share_tbl(nonus, "into_us")
WALL_DID = (pct(WALL[("Treated", "After")]) - pct(WALL[("Treated", "Before")])) - \
           (pct(WALL[("Control", "After")]) - pct(WALL[("Control", "Before")]))
W_B, W_SE, W_P = lpm_did(nonus, "into_us")

N_FRAME = len(frame)
N_TRE = int((frame["Status"] == "Treated").sum())
N_CON = int((frame["Status"] == "Control").sum())
N_CTRY = frame["Country"].nunique()
N_ALL, N_CLEAN = len(deals), len(clean)
N_REG = int(clean["same_bloc"].sum())
VAL_BN = clean["val"].sum() / 1000
N_PRICED = int(clean["val"].notna().sum())
N_BUYERS = clean["acquirer_company"].nunique()

# ------------------------------------------------------------------- styles
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Oswald:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 100% -10%, #FBE3D6 0%, rgba(251,227,214,0) 60%),
                      radial-gradient(900px 500px at -10% 10%, #DCEDEF 0%, rgba(220,237,239,0) 55%), {CREAM}; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; height: 0; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 4rem; max-width: 1320px; }}
h1, h2, h3, h4 {{ font-family: 'Oswald', sans-serif !important; color: {TEAL} !important;
                  letter-spacing: .3px; text-transform: uppercase; }}

/* ---------- floating pill navigation ---------- */
.st-key-navbar {{ position: sticky; top: .5rem; z-index: 60; margin: 6px 0 14px; }}
.st-key-navbar [data-testid="stElementContainer"] {{ width: 100% !important; }}
.st-key-navbar [data-testid="stButtonGroup"] {{ width: 100%; }}
.st-key-navbar [role="radiogroup"], .st-key-navbar [data-baseweb="button-group"] {{
  display: flex; flex-wrap: wrap; justify-content: center; gap: 6px; width: 100%;
  background: rgba(255,255,255,.78); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
  padding: 7px; border-radius: 999px; box-shadow: 0 10px 34px rgba(15,76,92,.13); border: 1px solid #E6DDCF; }}
.st-key-navbar button {{
  border: none !important; border-radius: 999px !important; background: transparent !important;
  min-height: 38px; padding: 0 12px !important; color: {TEAL} !important; box-shadow: none !important;
  transition: all .4s cubic-bezier(.2,.8,.2,1) !important; }}
.st-key-navbar button p {{ font-family: 'Oswald', sans-serif !important; text-transform: uppercase;
  letter-spacing: .7px; font-size: .86rem; white-space: nowrap; }}
.st-key-navbar button:hover {{ background: #F1E7DA !important; transform: translateY(-2px); }}
.st-key-navbar button[aria-checked="true"], .st-key-navbar button[kind*="Active"] {{
  background: linear-gradient(135deg,{TEAL},{TEAL_L}) !important; color: white !important;
  box-shadow: 0 6px 18px rgba(15,76,92,.35) !important; transform: translateY(-1px); }}
.st-key-navbar button[aria-checked="true"] p, .st-key-navbar button[kind*="Active"] p {{ color: white !important; }}

/* ---------- page transition every time a section opens ---------- */
@keyframes rise {{ from {{ opacity: 0; transform: translateY(30px); filter: blur(6px); }}
                  to {{ opacity: 1; transform: none; filter: none; }} }}
@keyframes pop {{ 0% {{ opacity: 0; transform: translateY(18px) scale(.96); }}
                 100% {{ opacity: 1; transform: none; }} }}
@keyframes shimmer {{ from {{ background-position: 0% 50%; }} to {{ background-position: 200% 50%; }} }}
@keyframes pulse {{ 0%,100% {{ box-shadow: 0 0 0 0 rgba(232,93,47,.45); }} 50% {{ box-shadow: 0 0 0 10px rgba(232,93,47,0); }} }}
[class*="st-key-page"] {{ animation: rise .8s cubic-bezier(.2,.8,.2,1) both; }}
[data-testid="stPlotlyChart"] {{ animation: pop .9s cubic-bezier(.2,.8,.2,1) both; animation-delay: .2s;
  background: white; border-radius: 22px; padding: 10px 8px 4px; box-shadow: 0 10px 34px rgba(15,76,92,.08);
  border: 1px solid #EFE7DA; overflow: hidden; }}

/* ---------- cards ---------- */
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit,minmax(180px,1fr)); gap: 14px; margin: 8px 0 18px; }}
.kpi {{ background: white; border-radius: 20px; padding: 18px 20px; border: 1px solid #EFE7DA;
       box-shadow: 0 8px 28px rgba(15,76,92,.07); animation: pop .8s cubic-bezier(.2,.8,.2,1) both;
       transition: transform .35s, box-shadow .35s; position: relative; overflow: hidden; }}
.kpi:hover {{ transform: translateY(-5px); box-shadow: 0 18px 40px rgba(15,76,92,.16); }}
.kpi::after {{ content:""; position:absolute; left:0; top:0; height:4px; width:100%;
       background: linear-gradient(90deg,{TEAL},{ORANGE},{TEAL}); background-size: 200% 100%;
       animation: shimmer 4s linear infinite; }}
.kpi .v {{ font-family: 'Oswald'; font-size: 2.3rem; color: {TEAL}; line-height: 1.05; }}
.kpi .v small {{ font-size: 1.1rem; color: {ORANGE}; margin-left: 4px; }}
.kpi .l {{ color: {MUT}; font-size: .86rem; margin-top: 4px; }}
.kpi:nth-child(2) {{ animation-delay: .08s; }} .kpi:nth-child(3) {{ animation-delay: .16s; }}
.kpi:nth-child(4) {{ animation-delay: .24s; }} .kpi:nth-child(5) {{ animation-delay: .32s; }}
.kpi:nth-child(6) {{ animation-delay: .40s; }}

.chapters {{ display:grid; grid-template-columns: repeat(auto-fit,minmax(250px,1fr)); gap:16px; margin: 10px 0 6px; }}
.chap {{ border-radius: 24px; padding: 22px 22px 20px; color: white; position: relative; overflow: hidden;
        background: linear-gradient(150deg,{TEAL} 0%,{TEAL_D} 100%); animation: pop .9s cubic-bezier(.2,.8,.2,1) both;
        transition: transform .4s cubic-bezier(.2,.8,.2,1); min-height: 210px; }}
.chap:hover {{ transform: translateY(-6px) rotate(-.4deg); }}
.chap.o {{ background: linear-gradient(150deg,{ORANGE} 0%,#B8431D 100%); }}
.chap .q {{ font-family:'Oswald'; letter-spacing: 2px; font-size: .8rem; opacity: .8; }}
.chap .big {{ font-family:'Oswald'; font-size: 2.6rem; line-height: 1; margin: 10px 0 6px; }}
.chap .t {{ font-size: .95rem; line-height: 1.45; opacity: .95; }}
.chap::before {{ content:""; position:absolute; right:-40px; top:-40px; width:150px; height:150px; border-radius:50%;
        background: rgba(255,255,255,.08); }}
.chap:nth-child(2) {{ animation-delay:.12s }} .chap:nth-child(3) {{ animation-delay:.24s }} .chap:nth-child(4) {{ animation-delay:.36s }}

.lede {{ font-size: 1.05rem; color: {INK}; max-width: 880px; line-height: 1.6; }}
.small {{ color: {MUT}; font-size: .84rem; }}
.kicker {{ font-family:'Oswald'; color:{ORANGE}; letter-spacing: 3px; font-size: .8rem; text-transform: uppercase; }}

.tl {{ position: relative; margin: 8px 0 0 10px; padding-left: 26px; border-left: 3px solid #E2D7C6; }}
.tl .e {{ position: relative; margin: 0 0 18px; background: white; border-radius: 16px; padding: 12px 16px;
        border: 1px solid #EFE7DA; box-shadow: 0 6px 20px rgba(15,76,92,.06); animation: pop .7s both; }}
.tl .e::before {{ content:""; position:absolute; left:-36px; top:16px; width:15px; height:15px; border-radius:50%;
        background: {ORANGE}; border: 3px solid {CREAM}; }}
.tl .e.new::before {{ animation: pulse 2s infinite; }}
.tl .d {{ font-family:'Oswald'; color:{ORANGE}; letter-spacing:1px; font-size:.85rem; text-transform: uppercase; }}
.tl .s {{ color:{MUT}; font-size:.78rem; margin-top: 4px; }}

.dcards {{ display:grid; grid-template-columns: repeat(auto-fit,minmax(270px,1fr)); gap:14px; }}
.dc {{ background:white; border-radius:20px; padding:16px 18px; border:1px solid #EFE7DA; animation: pop .8s both;
      box-shadow: 0 8px 26px rgba(15,76,92,.07); transition: transform .35s; }}
.dc:hover {{ transform: translateY(-5px); }}
.dc .b {{ font-family:'Oswald'; color:{TEAL}; font-size:1.2rem; text-transform: uppercase; }}
.dc .arrow {{ color:{ORANGE}; font-weight:700; }}
.badge {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:.72rem; font-weight:600;
         letter-spacing:.5px; text-transform: uppercase; }}
.badge.ok {{ background:#DDF0E4; color:#2E7048; }} .badge.pe {{ background:#FDE7C8; color:#9A5B00; }}
.dc a {{ color:{TEAL_L}; font-size:.82rem; }}

.verdict {{ border-radius: 24px; padding: 22px 26px; background: white; border: 1px solid #EFE7DA;
           box-shadow: 0 10px 34px rgba(15,76,92,.08); animation: pop .8s both; }}
.verdict .n {{ font-family:'Oswald'; font-size: 3.4rem; color:{ORANGE}; line-height: 1; }}
.meter {{ height: 12px; border-radius: 99px; background: #EEE6D9; overflow: hidden; margin: 10px 0 4px; }}
.meter > div {{ height: 100%; border-radius: 99px; background: linear-gradient(90deg,{TEAL},{MINT});
               animation: grow 1.6s cubic-bezier(.2,.8,.2,1) both; transform-origin: left; }}
@keyframes grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
div[data-testid="stExpander"] {{ background: white; border-radius: 16px; }}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------ plotly helpers
def style(fig, h=420, legend=True):
    fig.update_layout(
        height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=13),
        margin=dict(t=56, b=20, l=18, r=24), hoverlabel=dict(bgcolor="white", font_family="Inter"),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=.98, xanchor="right", bgcolor="rgba(0,0,0,0)", title_text="") if legend else None,
        showlegend=legend, transition=dict(duration=700, easing="cubic-in-out"))
    fig.update_xaxes(gridcolor="#EFE8DC", zeroline=False)
    fig.update_yaxes(gridcolor="#EFE8DC", zeroline=False)
    return fig


def play_buttons(dur=900, trans=700, x=0.0, y=-0.08, frames=None):
    return [dict(type="buttons", direction="left", x=x, y=y, xanchor="left", yanchor="top",
                 pad=dict(r=8, t=4), showactive=False, bgcolor="white", bordercolor=TEAL,
                 font=dict(color=TEAL, family="Oswald", size=13),
                 buttons=[dict(label="▶  PLAY", method="animate",
                               args=[frames, dict(frame=dict(duration=dur, redraw=True), mode="immediate",
                                                transition=dict(duration=trans, easing="cubic-in-out"))]),
                          dict(label="❚❚  PAUSE", method="animate",
                               args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                                  transition=dict(duration=0))])])]


def slider(labels, prefix="", y=-0.02, active=0):
    return [dict(active=active, y=y, x=0.2, len=0.78, pad=dict(t=30, b=4), currentvalue=dict(
        prefix=prefix, font=dict(family="Oswald", size=16, color=ORANGE)),
        bgcolor="#EEE6D9", activebgcolor=ORANGE, bordercolor="#EEE6D9", tickcolor=MUT,
        font=dict(size=11, color=MUT),
        steps=[dict(label=str(l), method="animate",
                    args=[[str(l)], dict(mode="immediate", frame=dict(duration=600, redraw=True),
                                         transition=dict(duration=500))]) for l in labels])]


def kpis(items):
    html = "".join(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div></div>"
                   for v, l in items)
    st.markdown(f"<div class='kpis'>{html}</div>", unsafe_allow_html=True)


def head(kicker, title, lede=None):
    st.markdown(f"<div class='kicker'>{kicker}</div>", unsafe_allow_html=True)
    st.markdown(f"## {title}")
    if lede:
        st.markdown(f"<div class='lede'>{lede}</div>", unsafe_allow_html=True)


# ====================================================================== HERO
key_dates = macro[macro["Value (%)"].isna() & macro["Measure"].notna()]
ticker_items = [f"<b>{r['Date / period']}</b> — {r['Measure']}" for _, r in key_dates.iterrows()]
ticker_html = "&nbsp;&nbsp;&nbsp;◆&nbsp;&nbsp;&nbsp;".join(ticker_items)
hero_stats = [(N_FRAME, "", "companies tracked"), (N_CTRY, "", "home countries"),
              (N_ALL, "", "deals found"), (N_CLEAN, "", "clean deals tested"),
              (round(VAL_BN, 1), "bn", "USD of priced deals")]
stats_html = "".join(
    f"<div class='st'><div class='n' data-to='{v}' data-dec='{1 if isinstance(v, float) else 0}'>0</div>"
    f"<div class='u'>{u}</div><div class='lb'>{l}</div></div>" for v, u, l in hero_stats)

components.html(f"""
<!doctype html><html><head>
<link href="https://fonts.googleapis.com/css2?family=Oswald:wght@500;600;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:Inter,sans-serif;background:transparent;overflow:hidden}}
.hero{{position:relative;height:440px;border-radius:30px;overflow:hidden;color:#fff;
  background:linear-gradient(125deg,{TEAL_D} 0%,{TEAL} 45%,#12606F 100%);box-shadow:0 20px 50px rgba(8,48,58,.35)}}
.glow{{position:absolute;width:620px;height:620px;border-radius:50%;right:-160px;top:-220px;
  background:radial-gradient(circle,rgba(232,93,47,.55) 0%,rgba(232,93,47,0) 65%);animation:drift 12s ease-in-out infinite alternate}}
.glow2{{position:absolute;width:520px;height:520px;border-radius:50%;left:-200px;bottom:-300px;
  background:radial-gradient(circle,rgba(63,191,201,.35) 0%,rgba(63,191,201,0) 65%);animation:drift 15s ease-in-out infinite alternate-reverse}}
@keyframes drift{{from{{transform:translate(0,0) scale(1)}}to{{transform:translate(-60px,40px) scale(1.12)}}}}
canvas{{position:absolute;right:10px;top:0;width:460px;height:420px;opacity:.95;z-index:1}}
.wrap{{position:relative;z-index:2;display:flex;flex-direction:column;justify-content:space-between;height:100%;padding:32px 470px 64px 44px}}
.k{{font-family:Oswald;letter-spacing:4px;font-size:13px;color:{ORANGE_L};text-transform:uppercase;opacity:0;animation:in .8s .1s forwards}}
h1{{font-family:Oswald;font-weight:700;font-size:50px;line-height:1.0;text-transform:uppercase;margin-top:12px;opacity:0;animation:in .9s .25s forwards}}
h1 span{{color:{ORANGE}}}
.sub{{margin-top:14px;font-size:15.5px;line-height:1.55;opacity:0;max-width:620px;color:#D8E7EA;animation:in .9s .45s forwards}}
@keyframes in{{from{{opacity:0;transform:translateY(22px)}}to{{opacity:1;transform:none}}}}
.stats{{display:flex;gap:30px;flex-wrap:nowrap}}
.st{{opacity:0;animation:in .8s forwards}}
.st:nth-child(1){{animation-delay:.6s}}.st:nth-child(2){{animation-delay:.7s}}.st:nth-child(3){{animation-delay:.8s}}
.st:nth-child(4){{animation-delay:.9s}}.st:nth-child(5){{animation-delay:1s}}
.st .n{{font-family:Oswald;font-size:36px;font-weight:600;display:inline}}
.st .u{{font-family:Oswald;font-size:20px;color:{ORANGE_L};display:inline;margin-left:3px}}
.st .lb{{font-size:11.5px;color:#BFD6DB;letter-spacing:.4px;text-transform:uppercase;margin-top:2px;white-space:nowrap}}
.tick{{position:absolute;left:0;right:0;bottom:0;height:40px;background:rgba(0,0,0,.25);display:flex;align-items:center;overflow:hidden;border-top:1px solid rgba(255,255,255,.1)}}
.tick .lab{{flex:none;background:{ORANGE};height:100%;display:flex;align-items:center;padding:0 16px;font-family:Oswald;letter-spacing:2px;font-size:13px;z-index:2}}
.tick .run{{white-space:nowrap;font-size:13px;color:#E6F0F2;animation:run 70s linear infinite;padding-left:100%}}
.tick b{{color:{GOLD};font-weight:600}}
@keyframes run{{from{{transform:translateX(0)}}to{{transform:translateX(-100%)}}}}
@media (max-width:1000px){{canvas{{display:none}}.wrap{{padding-right:30px}}h1{{font-size:36px}}.stats{{flex-wrap:wrap;gap:16px}}}}
</style></head><body>
<div class="hero">
 <div class="glow"></div><div class="glow2"></div>
 <canvas id="g" width="920" height="840"></canvas>
 <div class="wrap"><div class="txt">
  <div class="k">IBR2 · S P Jain MGB · data as at {DATA_AS_AT}</div>
  <h1>Cross-border consolidation<br>under <span>the tariff wall</span></h1>
  <div class="sub">When the US put Section 232 tariffs on steel, aluminium, copper, cars, trucks and timber,
  did companies start buying inside their own trade bloc instead of across it? Every number on this page
  is computed live from sourced company filings, proclamations and press releases.</div>
 </div>
 <div class="stats">{stats_html}</div></div>
 <div class="tick"><div class="lab">POLICY TIMELINE</div><div class="run">{ticker_html}</div></div>
</div>
<script>
// count-up
document.querySelectorAll('.n').forEach((el,i)=>{{
  const to=parseFloat(el.dataset.to),dec=+el.dataset.dec,t0=performance.now()+600+i*100,D=1800;
  function f(t){{let p=Math.min(Math.max((t-t0)/D,0),1);p=1-Math.pow(1-p,4);
    el.textContent=(to*p).toLocaleString('en-US',{{minimumFractionDigits:dec,maximumFractionDigits:dec}});
    if(p<1)requestAnimationFrame(f)}}requestAnimationFrame(f)}});
// rotating wireframe globe with deal arcs (real corridors)
const arcs={json.dumps([[LL[a][0], LL[a][1], LL[t][0], LL[t][1], int(r)] for (a, t, r) in clean.assign(a=clean['acquirer_country'].map(clean_country)).loc[lambda x: x['a'].isin(LL.keys()) & x['tgt'].isin(LL.keys()) & (x['a'] != x['tgt'])][['a', 'tgt', 'same_bloc']].drop_duplicates().itertuples(index=False)])};
const c=document.getElementById('g'),x=c.getContext('2d'),W=c.width,H=c.height,R=330,cx=W/2,cy=H/2+10;
const rad=Math.PI/180;let rot=-20;
function proj(lon,lat){{const l=(lon+rot)*rad,p=lat*rad,tilt=-18*rad;
  let X=Math.cos(p)*Math.sin(l),Y=Math.sin(p),Z=Math.cos(p)*Math.cos(l);
  const Y2=Y*Math.cos(tilt)-Z*Math.sin(tilt),Z2=Y*Math.sin(tilt)+Z*Math.cos(tilt);
  return [cx+R*X,cy-R*Y2,Z2]}}
function slerp(a,b,t){{const A=[Math.cos(a[1]*rad)*Math.cos(a[0]*rad),Math.cos(a[1]*rad)*Math.sin(a[0]*rad),Math.sin(a[1]*rad)],
  B=[Math.cos(b[1]*rad)*Math.cos(b[0]*rad),Math.cos(b[1]*rad)*Math.sin(b[0]*rad),Math.sin(b[1]*rad)];
  const d=Math.acos(Math.min(1,A[0]*B[0]+A[1]*B[1]+A[2]*B[2]))||1e-6,s1=Math.sin((1-t)*d)/Math.sin(d),s2=Math.sin(t*d)/Math.sin(d);
  const P=[A[0]*s1+B[0]*s2,A[1]*s1+B[1]*s2,A[2]*s1+B[2]*s2],h=1+0.18*Math.sin(Math.PI*t)*Math.min(d,1.6);
  return [Math.atan2(P[1],P[0])/rad,Math.asin(P[2]/Math.hypot(...P))/rad,h]}}
let T=0;
function draw(){{x.clearRect(0,0,W,H);
  const g=x.createRadialGradient(cx-90,cy-110,40,cx,cy,R);g.addColorStop(0,'rgba(63,191,201,.28)');g.addColorStop(1,'rgba(8,48,58,.15)');
  x.beginPath();x.arc(cx,cy,R,0,7);x.fillStyle=g;x.fill();x.strokeStyle='rgba(255,255,255,.25)';x.lineWidth=1.5;x.stroke();
  x.lineWidth=1;x.strokeStyle='rgba(255,255,255,.13)';
  for(let lon=-180;lon<180;lon+=20){{x.beginPath();let f=1;for(let lat=-90;lat<=90;lat+=4){{const p=proj(lon,lat);
    if(p[2]<0){{f=1;continue}}f?x.moveTo(p[0],p[1]):x.lineTo(p[0],p[1]);f=0}}x.stroke()}}
  for(let lat=-60;lat<=60;lat+=20){{x.beginPath();let f=1;for(let lon=-180;lon<=180;lon+=4){{const p=proj(lon,lat);
    if(p[2]<0){{f=1;continue}}f?x.moveTo(p[0],p[1]):x.lineTo(p[0],p[1]);f=0}}x.stroke()}}
  arcs.forEach((a,i)=>{{const ph=((T*0.006+i*0.137)%1);x.beginPath();let f=1;
    for(let k=0;k<=40;k++){{const s=slerp([a[0],a[1]],[a[2],a[3]],k/40),p=proj(s[0],s[1]);
      const X=cx+(p[0]-cx)*s[2],Y=cy+(p[1]-cy)*s[2];if(p[2]<-.05){{f=1;continue}}f?x.moveTo(X,Y):x.lineTo(X,Y);f=0}}
    x.strokeStyle=a[4]?'rgba(255,200,68,.85)':'rgba(245,154,110,.55)';x.lineWidth=a[4]?2:1.3;x.stroke();
    const s=slerp([a[0],a[1]],[a[2],a[3]],ph),p=proj(s[0],s[1]);
    if(p[2]>0){{x.beginPath();x.arc(cx+(p[0]-cx)*s[2],cy+(p[1]-cy)*s[2],2.6,0,7);x.fillStyle='#fff';x.fill()}}}});
  rot+=0.12;T++;requestAnimationFrame(draw)}}
draw();
</script></body></html>
""", height=452)

# ===================================================================== TABS
PAGES = ["◉ The story", "▲ Tariff wall", "◍ Deal globe", "◧ The test", "☰ Deal explorer",
         "◎ Sample frame", "✦ What's new", "＋ Add a deal", "§ Sources"]
with st.container(key="navbar"):
    _sel = st.segmented_control("Section", PAGES, default=PAGES[0], key="nav", label_visibility="collapsed")
PAGE = PAGES.index(_sel) if _sel in PAGES else 0
_page = st.container(key=f"page{PAGE}")
_page.__enter__()

# ---------------------------------------------------------------- STORY
if PAGE == 0:
    reg_share = 100 * N_REG / N_CLEAN
    into_us = int(nonus["into_us"].sum())
    ex = clean[clean["status"] == "Treated"]
    prod = share_tbl(ex, by=("exposure", "period"))
    st.markdown("<div class='kicker'>Four questions · one deal sample</div>", unsafe_allow_html=True)
    st.markdown("## What the data says so far")
    st.markdown(f"""<div class='chapters'>
<div class='chap'><div class='q'>Q1 · HOW HIGH IS THE WALL?</div>
 <div class='big'>{sched.set_index('Regime key').loc['steel', '2026']:.0f}%</div>
 <div class='t'>Section 232 duty on steel in 2026, up from zero in 2017. {N_TRE} of {N_FRAME} companies
 in the sample sit in a sector that the tariffs hit.</div></div>
<div class='chap o'><div class='q'>Q2 · WHERE DO THEY BUY?</div>
 <div class='big'>{100 - reg_share:.0f}%</div>
 <div class='t'>of {N_CLEAN} clean deals still cross a trade-bloc line. Only {N_REG} stay inside USMCA,
 the EU single market or RCEP.</div></div>
<div class='chap'><div class='q'>Q3 · DID THE TARIFF CHANGE IT?</div>
 <div class='big'>{DID:+.1f} pts</div>
 <div class='t'>Difference-in-differences in the regional share. Robust test p = {LPM_P:.2f},
 so the shift is too small to tell apart from chance yet.</div></div>
<div class='chap o'><div class='q'>Q4 · OR DO THEY JUMP THE WALL?</div>
 <div class='big'>{into_us} / {len(nonus)}</div>
 <div class='t'>non-US buyers' deals went into the United States itself, the strategy known as
 "buying inside the wall" (p = {W_P:.2f}).</div></div>
</div>""", unsafe_allow_html=True)

    st.write("")
    kpis([(f"{N_FRAME}", f"companies in {N_CTRY} countries"), (f"{N_TRE}", "in tariff-hit sectors (treated)"),
          (f"{N_CON}", "controls, no Section 232 duty"), (f"{len(panel):,}", "company-years, 2015–2026"),
          (f"{N_ALL}<small>→{N_CLEAN}</small>", "deals found → clean deals"),
          (f"{N_BUYERS}", "different buyers")])

    c1, c2 = st.columns([1.35, 1])
    with c1:
        g = panel.groupby(["year", "status"])["TAR"].mean().reset_index()
        fig = go.Figure()
        for s, col, fill in (("Treated", ORANGE, "rgba(232,93,47,.15)"), ("Control", TEAL, "rgba(15,76,92,.08)")):
            sub = g[g["status"] == s]
            fig.add_trace(go.Scatter(x=sub["year"], y=sub["TAR"], name=s, mode="lines+markers",
                                     line=dict(color=col, width=4, shape="spline"), fill="tozeroy",
                                     fillcolor=fill, marker=dict(size=9, line=dict(color="white", width=2)),
                                     hovertemplate="%{x}: %{y:.1f}%<extra>" + s + "</extra>"))
        for xv, lab in ((2018, "Mar 2018 · steel & aluminium"), (2025, "2025 · copper, cars, trucks, timber")):
            fig.add_vline(x=xv, line=dict(color=ORANGE, dash="dot", width=1.5))
            fig.add_annotation(x=xv, y=1.02, yref="paper", text=lab, showarrow=False, xanchor="left",
                               xshift=6, font=dict(size=11, color=ORANGE, family="Oswald"))
        fig.update_layout(title=dict(text="AVERAGE SECTION 232 RATE FACING EACH GROUP (%)",
                                     font=dict(family="Oswald", size=16, color=TEAL)))
        fig.update_xaxes(dtick=1)
        st.plotly_chart(style(fig, 430), width='stretch')
    with c2:
        vc = clean["kind"].value_counts()
        fig = go.Figure(go.Pie(labels=vc.index, values=vc.values, hole=.68, sort=False,
                               marker=dict(colors=[TEAL, ORANGE], line=dict(color="white", width=4)),
                               textinfo="percent", textfont=dict(family="Oswald", size=16, color="white"),
                               pull=[0, .06], rotation=40))
        fig.add_annotation(text=f"<b>{N_CLEAN}</b><br>clean deals", showarrow=False,
                           font=dict(family="Oswald", size=22, color=TEAL))
        fig.update_layout(title=dict(text="REGIONAL VS CROSS-BLOC", font=dict(family="Oswald", size=16, color=TEAL)))
        st.plotly_chart(style(fig, 430), width='stretch')

    st.markdown(f"<div class='small'>Regional = buyer and target share exactly one of USMCA, the EU single "
                f"market (with Norway, Iceland, Liechtenstein) or RCEP. Clean = not flagged doubtful after "
                f"the source re-check ({N_ALL - N_CLEAN} held back).</div>", unsafe_allow_html=True)

# ------------------------------------------------------------ TARIFF WALL
if PAGE == 1:
    head("Question 1", "The tariff wall, year by year",
         "Press play: each bar is a Section 232 regime and grows to the statutory rate in force that year "
         "(days-weighted average, from the proclamations in the Federal Register).")
    years = [str(y) for y in range(2015, 2027)]
    sc = sched.copy()
    sc = sc[sc[years].max(axis=1) > 0] if all(y in sc.columns for y in years) else sc
    sc["label"] = sc["Sector"].str.replace(" articles and derivatives", "", regex=False).str.slice(0, 38)
    order = sc.sort_values("2026")["label"].tolist()
    cols = [ORANGE if v >= 25 else (GOLD if v > 0 else TEAL) for v in sc.set_index("label").loc[order, "2026"]]

    def bars(y):
        v = sc.set_index("label").loc[order, y]
        return go.Bar(x=v.values, y=order, orientation="h", text=[f"{x:.0f}%" if x else "" for x in v.values],
                      textposition="outside", textfont=dict(family="Oswald", size=14, color=TEAL),
                      marker=dict(color=[ORANGE if x >= 25 else (GOLD if x > 0 else "#CBD9DC") for x in v.values],
                                  line=dict(width=0)),
                      hovertemplate="%{y}: %{x:.1f}%<extra>" + y + "</extra>")

    fig = go.Figure(data=[bars(years[-1])], frames=[go.Frame(data=[bars(y)], name=y) for y in years])
    fig.update_layout(updatemenus=play_buttons(900, 650, y=-0.05, frames=years), sliders=slider(years, "Year: ", y=-0.03, active=len(years) - 1),
                      xaxis=dict(range=[0, 58], title="statutory rate (%)", side="top"), bargap=.28,
                      margin=dict(t=40, b=110, l=10, r=30))
    st.plotly_chart(style(fig, 640, legend=False), width='stretch')

    c1, c2 = st.columns([1.2, 1])
    with c1:
        hm = sc.set_index("label")[years].loc[order[::-1]]
        fig = go.Figure(go.Heatmap(z=hm.values, x=years, y=hm.index, colorscale=[[0, "#F3EEE6"], [.2, "#FFE2B8"],
                        [.5, ORANGE_L], [1, "#A6361A"]], xgap=3, ygap=3, zmin=0, zmax=50,
                        colorbar=dict(title="%", thickness=10, outlinewidth=0),
                        hovertemplate="%{y} · %{x}: %{z:.1f}%<extra></extra>"))
        fig.update_layout(title=dict(text="HEAT MAP · RATE BY REGIME AND YEAR",
                                     font=dict(family="Oswald", size=16, color=TEAL)))
        st.plotly_chart(style(fig, 520, legend=False), width='stretch')
    with c2:
        em = macro[macro["Measure"].astype(str).str.contains("Average effective tariff rate|Applied", regex=True)
                   & macro["Value (%)"].notna()].copy()
        order_eff = ["2024, full year", "January 2025", "2025, full year", "19 February 2026", "24 February 2026",
                     "July 2026", "August 2026", "September 2026"]
        em["o"] = em["Date / period"].map({k: i for i, k in enumerate(order_eff)})
        em = em.dropna(subset=["o"]).sort_values("o")
        fig = go.Figure(go.Scatter(x=em["Date / period"], y=em["Value (%)"], mode="lines+markers+text",
                                   text=[f"{v:.1f}%" for v in em["Value (%)"]], textposition="top center",
                                   textfont=dict(family="Oswald", size=13, color=TEAL),
                                   line=dict(color=TEAL, width=4, shape="spline"),
                                   marker=dict(size=12, color=ORANGE, line=dict(color="white", width=2)),
                                   fill="tozeroy", fillcolor="rgba(15,76,92,.08)",
                                   customdata=em["Source"], hovertemplate="%{x}: %{y}%<br>%{customdata}<extra></extra>"))
        fig.update_layout(title=dict(text="ALL US IMPORTS · AVERAGE TARIFF (%)",
                                     font=dict(family="Oswald", size=16, color=TEAL)),
                          yaxis=dict(range=[0, 18]))
        fig.update_xaxes(tickangle=-35)
        st.plotly_chart(style(fig, 520, legend=False), width='stretch')
        st.markdown("<div class='small'>Snapshots as published (Penn Wharton Budget Model; Tax Foundation). "
                    "Points are in time order but not evenly spaced.</div>", unsafe_allow_html=True)

    st.markdown("### Key dates")
    ev = "".join(f"<div class='e{' new' if i >= len(key_dates) - 3 else ''}'><div class='d'>{r['Date / period']}</div>"
                 f"<div>{r['Measure']}</div><div class='s'>{'' if pd.isna(r['Source']) else r['Source']}</div></div>"
                 for i, (_, r) in enumerate(key_dates.iterrows()))
    st.markdown(f"<div class='tl'>{ev}</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- GLOBE
if PAGE == 2:
    head("Question 2", "Where the money flows",
         "Each arc is a buyer-to-target corridor. Yellow arcs stay inside a trade bloc, orange arcs cross one. "
         "Press play to watch the deals build up year by year while the globe turns.")
    gd = clean.assign(a=clean["acquirer_country"].map(clean_country))
    gd = gd[gd["a"].isin(LL) & gd["tgt"].isin(LL) & (gd["a"] != gd["tgt"]) & gd["year"].notna()]

    def gc(a, b, n=36):
        (lo1, la1), (lo2, la2) = LL[a], LL[b]
        p1 = np.radians([la1, lo1]); p2 = np.radians([la2, lo2])
        A = np.array([math.cos(p1[0]) * math.cos(p1[1]), math.cos(p1[0]) * math.sin(p1[1]), math.sin(p1[0])])
        B = np.array([math.cos(p2[0]) * math.cos(p2[1]), math.cos(p2[0]) * math.sin(p2[1]), math.sin(p2[0])])
        d = math.acos(max(-1, min(1, float(A @ B)))) or 1e-6
        lons, lats = [], []
        for t in np.linspace(0, 1, n):
            P = (math.sin((1 - t) * d) * A + math.sin(t * d) * B) / math.sin(d)
            lats.append(math.degrees(math.asin(P[2] / np.linalg.norm(P))))
            lons.append(math.degrees(math.atan2(P[1], P[0])))
        return lons, lats

    yrs = sorted(int(y) for y in gd["year"].unique())

    def globe_traces(upto):
        sub = gd[gd["year"] <= upto]
        out = []
        for k, col, w, nm in ((1, GOLD, 2.6, "Regional"), (0, ORANGE, 1.6, "Cross-bloc")):
            lo, la = [], []
            for (a, b), _ in sub[sub["same_bloc"] == k].groupby(["a", "tgt"]):
                x, y = gc(a, b)
                lo += x + [None]; la += y + [None]
            out.append(go.Scattergeo(lon=lo or [None], lat=la or [None], mode="lines", name=nm,
                                     line=dict(color=col, width=w), opacity=.85, hoverinfo="skip"))
        cnt = pd.concat([sub["a"], sub["tgt"]]).value_counts()
        out.append(go.Scattergeo(lon=[LL[c][0] for c in cnt.index], lat=[LL[c][1] for c in cnt.index],
                                 text=[f"{c}: {n} deal ends" for c, n in cnt.items()], name="Countries",
                                 mode="markers", hovertemplate="%{text}<extra></extra>",
                                 marker=dict(size=[6 + 2.2 * math.sqrt(n) for n in cnt.values], color="white",
                                             line=dict(color=TEAL, width=2), opacity=.95)))
        return out

    proj_mode = st.radio("View", ["Globe", "Flat map"], horizontal=True, label_visibility="collapsed")
    frames = []
    for i, y in enumerate(yrs):
        lay = dict(geo=dict(projection=dict(rotation=dict(lon=-60 + i * 9, lat=25)))) if proj_mode == "Globe" else {}
        frames.append(go.Frame(data=globe_traces(y), name=str(y), layout=lay))
    fig = go.Figure(data=globe_traces(yrs[-1]), frames=frames)
    fig.update_geos(projection_type="orthographic" if proj_mode == "Globe" else "natural earth",
                    projection_rotation=dict(lon=10, lat=25), showland=True, landcolor="#1D5E6D",
                    showocean=True, oceancolor=TEAL_D, showcountries=True, countrycolor="rgba(255,255,255,.18)",
                    showcoastlines=False, showframe=False, bgcolor="rgba(0,0,0,0)",
                    lataxis=dict(showgrid=True, gridcolor="rgba(255,255,255,.08)"),
                    lonaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,.08)"))
    fig.update_layout(updatemenus=play_buttons(1100, 900, y=0.02, frames=[str(y) for y in yrs]), sliders=slider(yrs, "Deals up to ", y=0.04, active=len(yrs) - 1),
                      margin=dict(t=10, b=80, l=0, r=0))
    st.plotly_chart(style(fig, 680), width='stretch')

    c1, c2 = st.columns([1.25, 1])
    with c1:
        sk = clean.assign(src=clean["home"].map({"Europe": "Buyers from Europe", "United States": "Buyers from the US",
                                                  "Other": "Buyers from elsewhere"}),
                          dst=clean["tgt"].map(region_of))
        fl = sk.groupby(["src", "dst"]).size().reset_index(name="n")
        nodes = sorted(fl["src"].unique()) + sorted(fl["dst"].unique())
        idx = {n: i for i, n in enumerate(nodes)}
        ncol = [TEAL, ORANGE, TEAL_L] + [MUT] * 10
        src_col = {s: c for s, c in zip(sorted(fl["src"].unique()), ["rgba(15,76,92,.45)", "rgba(232,93,47,.45)",
                                                                       "rgba(23,120,140,.45)"])}
        fig = go.Figure(go.Sankey(arrangement="snap", textfont=dict(family="Inter", size=12, color=INK),
            node=dict(label=nodes, pad=18, thickness=18, color=[ncol[i] if i < 3 else "#9DB4BA" for i in range(len(nodes))],
                      line=dict(width=0)),
            link=dict(source=fl["src"].map(idx), target=fl["dst"].map(idx), value=fl["n"],
                      color=fl["src"].map(src_col), hovertemplate="%{source.label} → %{target.label}: %{value} deals<extra></extra>")))
        fig.update_layout(title=dict(text="WHO BUYS WHERE · CLEAN DEALS", font=dict(family="Oswald", size=16, color=TEAL)))
        st.plotly_chart(style(fig, 470, legend=False), width='stretch')
    with c2:
        cor = clean.assign(a=clean["acquirer_country"].map(clean_country)).groupby(["a", "tgt"]).agg(
            n=("deal_id", "size"), reg=("same_bloc", "max")).reset_index().sort_values("n", ascending=False).head(10)
        cor["lab"] = cor["a"].str.replace("United States", "US").str.replace("United Kingdom", "UK") + " → " + \
            cor["tgt"].str.replace("United States", "US").str.replace("United Kingdom", "UK")
        cor = cor.iloc[::-1]
        fig = go.Figure(go.Bar(x=cor["n"], y=cor["lab"], orientation="h", text=cor["n"], textposition="outside",
                               marker=dict(color=[GOLD if r else ORANGE for r in cor["reg"]]),
                               textfont=dict(family="Oswald", size=14),
                               hovertemplate="%{y}: %{x} deals<extra></extra>"))
        fig.update_layout(title=dict(text="TOP 10 CORRIDORS", font=dict(family="Oswald", size=16, color=TEAL)))
        st.plotly_chart(style(fig, 470, legend=False), width='stretch')

# ----------------------------------------------------------------- TEST
if PAGE == 3:
    head("Question 3", "Did the tariff move deals home?",
         "A difference-in-differences test: compare how the regional share changed for buyers in tariff-hit "
         "sectors with how it changed for everyone else. Each sector's own tariff start date splits before from after.")

    def dumbbell(T, title, ylab, rng):
        """Grouped bars, before (light) vs after (bold). PLAY replays the shift from before to after."""
        groups, lab = ["Treated", "Control"], ["Tariff-hit sectors", "Other sectors"]
        b = [pct(T[(g, "Before")]) for g in groups]
        a = [pct(T[(g, "After")]) for g in groups]
        nb = [f"{T[(g, 'Before')][0]} of {T[(g, 'Before')][1]}" for g in groups]
        na = [f"{T[(g, 'After')][0]} of {T[(g, 'After')][1]}" for g in groups]

        def traces(show_after):
            aa = a if show_after else [0, 0]
            return [go.Bar(x=lab, y=b, name="Before tariff", marker=dict(color=["#F4C2AE", "#B9CDD2"]),
                           text=[f"{v:.0f}%<br><sub>{n}</sub>" for v, n in zip(b, nb)], textposition="outside",
                           textfont=dict(family="Oswald", size=17, color=MUT), offsetgroup="b",
                           hovertemplate="%{x} before: %{y:.1f}%<extra></extra>"),
                    go.Bar(x=lab, y=aa, name="After tariff", marker=dict(color=[ORANGE, TEAL]),
                           text=[f"{v:.0f}%<br><sub>{n}</sub>" if show_after else "" for v, n in zip(a, na)],
                           textposition="outside", textfont=dict(family="Oswald", size=19, color=INK),
                           offsetgroup="a", hovertemplate="%{x} after: %{y:.1f}%<extra></extra>")]

        fig = go.Figure(data=traces(True), frames=[go.Frame(data=traces(False), name="before"),
                                                   go.Frame(data=traces(True), name="after")])
        for i in range(2):
            d = a[i] - b[i]
            fig.add_annotation(x=lab[i], y=rng * .98, text=f"{'▲' if d >= 0 else '▼'} {d:+.0f} pts", showarrow=False,
                               bgcolor=ORANGE if i == 0 else TEAL, font=dict(family="Oswald", size=15, color="white"),
                               borderpad=5)
        fig.update_layout(title=dict(text=title, font=dict(family="Oswald", size=16, color=TEAL)),
                          barmode="group", bargap=.35, bargroupgap=.08,
                          yaxis=dict(range=[0, rng], title=ylab),
                          updatemenus=play_buttons(900, 900, x=0, y=-0.12, frames=["before", "after"]),
                          margin=dict(t=60, b=70, l=10, r=10))
        return style(fig, 500)

    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.plotly_chart(dumbbell(T22, "SHARE OF DEALS THAT STAY INSIDE THE BLOC", "% regional", 40),
                        width='stretch')
    with c2:
        conf = max(0, min(100, 100 * (1 - LPM_P)))
        st.markdown(f"""<div class='verdict'>
<div class='kicker'>Difference-in-differences</div>
<div class='n'>{DID:+.1f} pts</div>
<div class='lede' style='margin-top:6px'>Tariff-hit buyers became a little more regional, but other buyers did too.
The gap between the two changes is small.</div>
<div class='small' style='margin-top:14px'>How far from "pure chance" is it? (1 − p)</div>
<div class='meter'><div style='width:{conf:.0f}%'></div></div>
<div class='small'>Linear probability model with robust errors: effect {LPM_B:+.1f} pts, SE {LPM_SE:.1f},
<b>p = {LPM_P:.3f}</b>. A result is usually called significant at p &lt; 0.05.</div>
<div class='lede' style='margin-top:14px'><b>Verdict:</b> no evidence yet that the tariffs pushed deals back
inside trade blocs.</div></div>""", unsafe_allow_html=True)

    st.markdown("### Buying inside the wall")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.plotly_chart(dumbbell(WALL, "NON-US BUYERS · SHARE OF DEALS INTO THE US", "% into the US", 95),
                        width='stretch')
    with c2:
        conf = max(0, min(100, 100 * (1 - W_P)))
        st.markdown(f"""<div class='verdict'>
<div class='kicker'>Difference-in-differences</div>
<div class='n'>{WALL_DID:+.1f} pts</div>
<div class='lede' style='margin-top:6px'>Of {len(nonus)} clean deals by non-US buyers, {int(nonus['into_us'].sum())}
bought a US company. Tariff-hit buyers tilted further toward the US after their tariff.</div>
<div class='meter'><div style='width:{conf:.0f}%'></div></div>
<div class='small'>Effect {W_B:+.1f} pts, SE {W_SE:.1f}, <b>p = {W_P:.2f}</b>. Bigger than Q3, but still not
significant with this many deals.</div></div>""", unsafe_allow_html=True)

    st.markdown("### Producers vs users of the tariffed good")
    ex = clean[clean["status"] == "Treated"]
    rows = []
    for e, nm in (("Producer, protected", "Producers (protected)"), ("User, cost", "Users (pay more)")):
        for p in ("Before", "After"):
            s = ex[(ex["exposure"] == e) & (ex["period"] == p)]
            if len(s):
                rows.append(dict(group=nm, period=p, share=100 * s["same_bloc"].mean(),
                                 lab=f"{int(s['same_bloc'].sum())} of {len(s)}"))
    er = pd.DataFrame(rows)
    if len(er):
        fig = px.bar(er, x="group", y="share", color="period", barmode="group", text="lab",
                     color_discrete_map={"Before": "#B9CDD2", "After": ORANGE})
        fig.update_traces(textposition="outside", textfont=dict(family="Oswald", size=14), width=.32)
        fig.update_layout(yaxis=dict(title="% regional", range=[0, 45]), xaxis=dict(title=""), legend_title_text="",
                          title=dict(text="REGIONAL SHARE BY EXPOSURE", font=dict(family="Oswald", size=16, color=TEAL)))
        st.plotly_chart(style(fig, 420), width='stretch')
    st.markdown("<div class='small'>Producers are protected by the tariff; users pay it on their inputs. "
                "They should react in opposite directions, so they are shown apart. Group sizes are small.</div>",
                unsafe_allow_html=True)

# -------------------------------------------------------------- EXPLORER
if PAGE == 4:
    head("All deals", "Deal explorer", "Filter, hover and click through to the source of every deal.")
    f1, f2, f3, f4 = st.columns([1.2, 1, 1, 1.2])
    yr_min, yr_max = int(deals["year"].min()), int(deals["year"].max())
    yr = f1.slider("Announced", yr_min, yr_max, (yr_min, yr_max))
    kind = f2.multiselect("Type", ["Regional", "Cross-bloc"], default=["Regional", "Cross-bloc"])
    grp = f3.multiselect("Buyer group", ["Treated", "Control"], default=["Treated", "Control"])
    incl = f4.toggle("Include doubtful deals", value=False)
    v = deals if incl else clean
    v = v[v["year"].between(*yr) & v["kind"].isin(kind) & v["status"].isin(grp)]
    kpis([(f"{len(v)}", "deals match"), (f"{int(v['same_bloc'].sum())}", "regional"),
          (f"{v['val'].sum() / 1000:,.1f}<small>bn</small>", f"USD, {int(v['val'].notna().sum())} priced"),
          (f"{v['val'].median():,.0f}<small>m</small>" if v["val"].notna().any() else "–", "median deal, USD"),
          (f"{v['acquirer_company'].nunique()}", "buyers")])

    vv = v.dropna(subset=["ann"]).copy()
    vv["size"] = vv["val"].fillna(vv["val"].median() if vv["val"].notna().any() else 100)
    vv["value_txt"] = vv["val"].map(lambda x: f"USD {x:,.0f}m" if pd.notna(x) else "undisclosed")
    if len(vv):
        fig = px.scatter(vv, x="ann", y="val", size="size", color="kind", size_max=48, log_y=True,
                         color_discrete_map={"Regional": GOLD, "Cross-bloc": ORANGE},
                         hover_name="acquirer_company",
                         hover_data={"target_name": True, "tgt": True, "value_txt": True, "ann": False,
                                     "val": False, "size": False, "kind": False})
        fig.update_traces(marker=dict(line=dict(color="white", width=1.5), opacity=.85))
        fig.add_vline(x=pd.Timestamp("2018-03-23").timestamp() * 1000, line=dict(color=TEAL, dash="dot"))
        fig.add_annotation(x=pd.Timestamp("2018-03-23"), y=1.03, yref="paper", text="Steel & aluminium tariffs",
                           showarrow=False, xanchor="left", font=dict(family="Oswald", color=TEAL, size=12))
        fig.update_layout(yaxis=dict(title="deal value, USD m (log scale)", tickvals=[100, 300, 1000, 3000, 10000, 30000], ticktext=["100", "300", "1,000", "3,000", "10,000", "30,000"]), xaxis=dict(title=""), legend_title_text="",
                          title=dict(text="EVERY DEAL ON ONE TIMELINE (BUBBLE = VALUE)",
                                     font=dict(family="Oswald", size=16, color=TEAL)))
        st.plotly_chart(style(fig, 520), width='stretch')

    c1, c2 = st.columns([1.3, 1])
    with c1:
        tm = v.dropna(subset=["val"]).assign(a=v["acquirer_country"].map(clean_country))
        if len(tm):
            fig = px.treemap(tm, path=[px.Constant("All priced deals"), "a", "acquirer_company"], values="val",
                             color="same_bloc", color_continuous_scale=[[0, ORANGE], [1, GOLD]], range_color=[0, 1])
            fig.update_traces(marker=dict(cornerradius=6), hovertemplate="%{label}<br>USD %{value:,.0f}m<extra></extra>",
                              textfont=dict(family="Oswald"))
            fig.update_layout(coloraxis_showscale=False, title=dict(text="WHO SPENT THE MOST (USD m)",
                              font=dict(family="Oswald", size=16, color=TEAL)), margin=dict(t=40, b=5, l=5, r=5))
            st.plotly_chart(style(fig, 460, legend=False), width='stretch')
    with c2:
        by = v.groupby(["year", "kind"]).size().reset_index(name="n")
        fig = px.bar(by, x="year", y="n", color="kind", color_discrete_map={"Regional": GOLD, "Cross-bloc": ORANGE})
        fig.update_layout(xaxis=dict(dtick=1, title=""), yaxis=dict(title="deals"), legend_title_text="",
                          title=dict(text="DEALS PER YEAR", font=dict(family="Oswald", size=16, color=TEAL)))
        st.plotly_chart(style(fig, 460), width='stretch')

    show = v[["deal_id", "acquirer_company", "acquirer_country", "target_name", "target_country", "announce_date",
              "deal_value_usd_m", "kind", "status", "regime", "period", "source", "source_url", "doubtful", "notes"]]
    st.dataframe(show, hide_index=True, width='stretch', height=420,
                 column_config={"source_url": st.column_config.LinkColumn("source", display_text="open ↗"),
                                "deal_value_usd_m": st.column_config.NumberColumn("USD m", format="%,.0f")})
    st.download_button("⬇ Download these deals (CSV)", show.to_csv(index=False).encode("utf-8-sig"),
                       "ibr2_deals_filtered.csv", "text/csv")

# ----------------------------------------------------------------- FRAME
if PAGE == 5:
    head("Sample", f"{N_FRAME} companies, {N_CTRY} countries",
         "Click a slice to zoom in: country → treated or control → Section 232 regime.")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fr = frame.assign(reg=frame["s232 regime"].map(REGIME_NAME).fillna(frame["s232 regime"]))
        fig = px.sunburst(fr, path=["Country", "Status", "reg"], color="Status",
                          color_discrete_map={"Treated": ORANGE, "Control": TEAL, "Unresolved": GOLD, "(?)": SAND})
        fig.update_traces(insidetextorientation="radial", marker=dict(line=dict(color="white", width=1.5)),
                          hovertemplate="%{label}: %{value} companies<extra></extra>")
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(style(fig, 600, legend=False), width='stretch')
    with c2:
        tr_ = frame[frame["Status"] == "Treated"]["s232 regime"].map(REGIME_NAME).value_counts()
        fig = go.Figure(go.Bar(x=tr_.values, y=tr_.index, orientation="h", text=tr_.values, textposition="outside",
                               marker=dict(color=tr_.values, colorscale=[[0, ORANGE_L], [1, ORANGE]]),
                               textfont=dict(family="Oswald", size=14)))
        fig.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, tr_.max() * 1.18]), title=dict(text=f"{N_TRE} TREATED BY REGIME",
                          font=dict(family="Oswald", size=16, color=TEAL)))
        st.plotly_chart(style(fig, 290, legend=False), width='stretch')
        if len(coverage):
            cv = coverage["coverage"].value_counts()
            fig = go.Figure(go.Pie(labels=cv.index, values=cv.values, hole=.62,
                                   marker=dict(colors=[GOLD, TEAL, "#9DB4BA", ORANGE], line=dict(color="white", width=3)),
                                   textinfo="value", textfont=dict(family="Oswald", size=14)))
            fig.update_layout(title=dict(text=f"DEAL SEARCH PROGRESS · {len(coverage)} COMPANIES",
                                         font=dict(family="Oswald", size=16, color=TEAL)),
                              )
            fig = style(fig, 330)
            fig.update_layout(legend=dict(orientation="v", x=1.02, xanchor="left", y=.5, yanchor="middle", font=dict(size=11)),
                              margin=dict(t=50, b=10, l=10, r=10))
            st.plotly_chart(fig, width='stretch')
    q = st.text_input("🔎 Search a company", placeholder="e.g. Siemens, BHP, Tata Steel")
    vf = frame[frame["Company"].str.contains(q, case=False, na=False)] if q else frame
    st.dataframe(vf, hide_index=True, width='stretch', height=380)

# ------------------------------------------------------------- WHAT'S NEW
if PAGE == 6:
    head("Since the window closed (30 June 2026)", "The story keeps moving",
         "Policy changes and deals after the study window. They are not in the test, but they are the first "
         "check of whether the pattern holds.")
    c1, c2 = st.columns([1, 1.25])
    with c1:
        st.markdown("### Policy, autumn 2026")
        late = macro[macro["Date / period"].astype(str).str.contains("2026") &
                     macro["Date / period"].astype(str).str.contains("September|October|November|December")]
        def _val(x):
            return "" if pd.isna(x) else f": <b>{x}%</b>"
        ev = "".join(f"<div class='e new'><div class='d'>{r['Date / period']}</div><div>{r['Measure']}"
                     f"{_val(r['Value (%)'])}</div>"
                     f"<div class='s'>{'' if pd.isna(r['Source']) else r['Source']}</div></div>"
                     for _, r in late.iterrows())
        st.markdown(f"<div class='tl'>{ev}</div>", unsafe_allow_html=True)
    with c2:
        st.markdown("### Deals announced since July 2026")
        if len(recent):
            cards = ""
            for _, r in recent.iterrows():
                stt = str(r.get("status", ""))
                badge = f"<span class='badge {'ok' if stt == 'completed' else 'pe'}'>{stt}</span>"
                val = "" if pd.isna(r.get("value")) else str(r["value"]).replace(" USD", "m USD").replace(" CAD", "m CAD")
                val = "price undisclosed" if val in ("", "CAD", "USD") else val
                cards += (f"<div class='dc'>{badge}<div class='b' style='margin-top:6px'>{r['company']}"
                          f" <span class='arrow'>→</span></div><div style='font-weight:600'>{r['target_name']}</div>"
                          f"<div class='small'>{r['target_country']} · announced {r['announce_date']} · {val}</div>"
                          f"<a href='{r['source_url']}' target='_blank'>source ↗</a></div>")
            st.markdown(f"<div class='dcards'>{cards}</div>", unsafe_allow_html=True)
            with st.expander("Notes on each deal"):
                st.dataframe(recent, hide_index=True, width='stretch',
                             column_config={"source_url": st.column_config.LinkColumn("source", display_text="open ↗")})

# ------------------------------------------------------------ ADD A DEAL
if PAGE == 7:
    head("Research tool", "Log a new deal",
         "Bloc coding is applied automatically from the two countries using the pre-registered rule. "
         "Download the CSV at the end of a session; the cloud app does not keep files.")
    if "added" not in st.session_state:
        st.session_state.added = pd.DataFrame()
    countries = sorted(set(LL) | {c for s in BLOCS.values() for c in s})
    with st.form("deal", clear_on_submit=True):
        r1 = st.columns(3)
        acq = r1[0].selectbox("Acquirer (from the frame)", [""] + sorted(frame["Company"].dropna().unique()))
        acq2 = r1[1].text_input("…or another acquirer")
        ac = r1[2].selectbox("Acquirer country", [""] + countries)
        r2 = st.columns([2, 1, 1])
        tgt = r2[0].text_input("Target")
        tc = r2[1].selectbox("Target country", [""] + countries)
        ann = r2[2].date_input("Announced", value=None)
        r3 = st.columns([1, 3])
        val = r3[0].number_input("Value (USD m)", min_value=0.0, step=10.0)
        url = r3[1].text_input("Source URL")
        ok = st.form_submit_button("Add deal", type="primary")
    if ok:
        a = acq2.strip() or acq
        if not (a and ac and tgt and tc and url):
            st.error("Acquirer, both countries, target and a source link are all needed.")
        else:
            T, lab, note = classify(ac, tc)
            if lab == "domestic":
                st.error(note)
            else:
                st.session_state.added = pd.concat([st.session_state.added, pd.DataFrame([dict(
                    acquirer_company=a, acquirer_country=ac, target_name=tgt, target_country=tc,
                    announce_date=ann.isoformat() if ann else "", deal_value_usd_m=val or "", same_bloc=T,
                    source_url=url, logged_at=dt.datetime.now().isoformat(timespec="seconds"))])], ignore_index=True)
                st.success(f"Logged **{a} → {tgt}** · coded **{lab}**. {note}")
                st.balloons()
    if len(st.session_state.added):
        st.dataframe(st.session_state.added, hide_index=True, width='stretch')
        st.download_button("⬇ Download new deals", st.session_state.added.to_csv(index=False).encode("utf-8-sig"),
                           "new_deals.csv", "text/csv")

# --------------------------------------------------------------- SOURCES
if PAGE == 8:
    head("Method", "Where every number comes from")
    c1, c2 = st.columns([1, 1.2])
    with c1:
        sv = deals["source"].fillna("Unspecified").replace({"News / trade press": "News"}).value_counts()
        fig = go.Figure(go.Bar(x=sv.values, y=sv.index, orientation="h", text=sv.values, textposition="outside",
                               marker=dict(color=TEAL), textfont=dict(family="Oswald")))
        fig.update_layout(yaxis=dict(autorange="reversed"), title=dict(text=f"SOURCE OF EACH OF THE {N_ALL} DEALS",
                          font=dict(family="Oswald", size=16, color=TEAL)))
        st.plotly_chart(style(fig, 420, legend=False), width='stretch')
    with c2:
        st.markdown("""
**Tariffs** — Section 232 rates and dates from presidential proclamations in the
[Federal Register](https://www.federalregister.gov/); rate lines from the [USITC HTS](https://hts.usitc.gov/).

**Effective tariff rates** — [Penn Wharton Budget Model](https://budgetmodel.wharton.upenn.edu/),
[Tax Foundation](https://taxfoundation.org/research/all/federal/trump-tariffs-trade-war/).

**Companies** — index constituent lists (S&P 500 and MidCap 400, Nifty, ASX 200, FTSE 100, JSE Top 40,
DAX, CAC 40, FTSE MIB, IBEX 35, AEX, OMX, BEL 20, OBX).

**Deals** — company press releases, [SEC EDGAR](https://www.sec.gov/edgar/search/) filings, regulator
notices and trade press. Each row links to its source in the Deal explorer.

**Currency** — non-USD values converted with [Federal Reserve G.5A](https://www.federalreserve.gov/releases/g5a/)
annual averages.

**Trade blocs** — USMCA; EU single market incl. Norway, Iceland, Liechtenstein; RCEP. A deal is *regional*
only if buyer and target share exactly one bloc.
""")
    st.markdown("### Tariff schedule")
    st.dataframe(sched, hide_index=True, width='stretch')
    st.markdown("### Sector → regime crosswalk")
    st.dataframe(cross, hide_index=True, width='stretch')
    st.markdown("### Macro context")
    st.dataframe(macro, hide_index=True, width='stretch')

st.markdown(f"<div class='small' style='text-align:center;margin-top:40px'>IBR2 · Gorla Durga Venu Shree Gopal · "
            f"S P Jain School of Global Management · data as at {DATA_AS_AT}</div>", unsafe_allow_html=True)
