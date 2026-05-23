import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IPL Winner Predictor",
    page_icon="🏏",
    layout="centered",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0a1a 0%, #0d1b2a 40%, #0a1628 70%, #12082a 100%) !important;
    min-height: 100vh;
}
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed; inset: 0;
    background:
        radial-gradient(ellipse 60% 50% at 20% 20%, rgba(99,60,255,0.18) 0%, transparent 70%),
        radial-gradient(ellipse 50% 60% at 80% 80%, rgba(255,140,0,0.12) 0%, transparent 70%),
        radial-gradient(ellipse 40% 40% at 60% 30%, rgba(0,200,150,0.09) 0%, transparent 70%);
    pointer-events: none; z-index: 0;
}
[data-testid="stHeader"], [data-testid="stToolbar"] { background: transparent !important; }
[data-testid="stSidebar"] { display: none; }
.block-container {
    padding: 2rem 1.5rem 4rem !important;
    max-width: 780px !important;
    position: relative; z-index: 1;
}
* { font-family: 'DM Sans', sans-serif !important; }
h1, h2, h3, .syne { font-family: 'Syne', sans-serif !important; }

/* ── hero ── */
.hero {
    text-align: center;
    padding: 2.5rem 2rem 2rem;
    margin-bottom: 1.5rem;
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(24px); -webkit-backdrop-filter: blur(24px);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 24px;
    position: relative; overflow: hidden;
}
.hero::before {
    content: ""; position: absolute; top: -40px; left: -40px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(99,60,255,0.25) 0%, transparent 70%);
    pointer-events: none;
}
.hero::after {
    content: ""; position: absolute; bottom: -40px; right: -40px;
    width: 180px; height: 180px;
    background: radial-gradient(circle, rgba(255,140,0,0.2) 0%, transparent 70%);
    pointer-events: none;
}
.hero h1 {
    font-size: 2.6rem !important; font-weight: 800 !important; letter-spacing: -0.5px;
    background: linear-gradient(135deg, #ffffff 0%, #c9b8ff 50%, #ff9c40 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    margin: 0 0 0.4rem !important; line-height: 1.15 !important;
}
.hero p {
    color: rgba(255,255,255,0.5) !important;
    font-size: 0.95rem !important; margin: 0 !important; letter-spacing: 0.5px;
}

/* ── section label ── */
.section-label {
    font-family: 'Syne', sans-serif !important;
    font-size: 0.7rem !important; font-weight: 600 !important;
    letter-spacing: 2.5px !important; text-transform: uppercase !important;
    color: rgba(180,160,255,0.7) !important; margin: 0 0 0.8rem !important;
}

/* ── cluster cards ── */
.cluster-card {
    border-radius: 20px;
    padding: 1.4rem 1.6rem 1.2rem;
    margin-bottom: 1rem;
    position: relative; overflow: hidden;
    backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
}
.cluster-card.elite       { background: rgba(255,200,0,0.06);  border: 1px solid rgba(255,200,0,0.25); }
.cluster-card.competitive { background: rgba(99,60,255,0.07);  border: 1px solid rgba(140,100,255,0.25); }
.cluster-card.weak        { background: rgba(255,80,80,0.06);  border: 1px solid rgba(255,100,100,0.2); }

/* glow orb top-right per card */
.cluster-card.elite::after {
    content:""; position:absolute; top:-30px; right:-30px; width:130px; height:130px;
    background: radial-gradient(circle, rgba(255,200,0,0.18) 0%, transparent 70%);
    pointer-events:none;
}
.cluster-card.competitive::after {
    content:""; position:absolute; top:-30px; right:-30px; width:130px; height:130px;
    background: radial-gradient(circle, rgba(99,60,255,0.22) 0%, transparent 70%);
    pointer-events:none;
}
.cluster-card.weak::after {
    content:""; position:absolute; top:-30px; right:-30px; width:130px; height:130px;
    background: radial-gradient(circle, rgba(255,80,80,0.15) 0%, transparent 70%);
    pointer-events:none;
}

/* cluster header row */
.cluster-head {
    display: flex; align-items: center; gap: 10px; margin-bottom: 0.9rem;
}
.cluster-emoji { font-size: 1.4rem; line-height: 1; }
.cluster-title {
    font-family: 'Syne', sans-serif !important;
    font-size: 1.05rem !important; font-weight: 700 !important; color: #fff !important;
}
.cluster-count {
    margin-left: auto;
    font-size: 0.72rem; color: rgba(255,255,255,0.35);
    letter-spacing: 0.5px;
}

/* team pills */
.pills { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-bottom: 1rem; }
.pill {
    display: inline-block;
    padding: 0.28rem 0.8rem;
    border-radius: 30px;
    font-size: 0.78rem; font-weight: 500;
    color: rgba(255,255,255,0.82);
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.13);
}

/* stat strip */
.stat-strip {
    display: flex; gap: 0.5rem; flex-wrap: wrap;
    padding-top: 0.85rem;
    border-top: 1px solid rgba(255,255,255,0.07);
}
.stat-box {
    flex: 1; min-width: 80px;
    background: rgba(255,255,255,0.04);
    border-radius: 10px;
    padding: 0.5rem 0.6rem;
    text-align: center;
}
.stat-val {
    font-family: 'Syne', sans-serif;
    font-size: 1rem; font-weight: 700; color: #fff; line-height: 1.2;
}
.stat-key {
    font-size: 0.65rem; color: rgba(255,255,255,0.35);
    letter-spacing: 0.4px; margin-top: 2px;
}

/* tier inline badge (used next to team names in predictor) */
.tier-pill {
    display: inline-block;
    font-size: 0.62rem; font-weight: 700;
    letter-spacing: 1.5px; text-transform: uppercase;
    padding: 0.18rem 0.55rem; border-radius: 20px;
    vertical-align: middle; margin-left: 6px;
}
.tier-elite       { background: rgba(255,200,0,0.18);  border: 1px solid rgba(255,200,0,0.4);   color: #ffd54f; }
.tier-competitive { background: rgba(99,60,255,0.18);  border: 1px solid rgba(140,100,255,0.4); color: #b49fff; }
.tier-weak        { background: rgba(255,80,80,0.15);  border: 1px solid rgba(255,100,100,0.35);color: #ff8a80; }

/* ── H2H badge ── */
.h2h-badge {
    display: inline-flex; align-items: center; gap: 10px;
    background: rgba(99,60,255,0.15);
    border: 1px solid rgba(140,100,255,0.3);
    border-radius: 40px; padding: 0.5rem 1.2rem;
    margin-top: 0.5rem; font-size: 0.88rem;
    color: rgba(200,185,255,0.95);
}
.h2h-badge .pct {
    font-family: 'Syne', sans-serif; font-size: 1.1rem;
    font-weight: 700; color: #b49fff;
}

/* ── widgets ── */
label, .stSelectbox label, .stSlider label, .stNumberInput label {
    color: rgba(255,255,255,0.65) !important; font-size: 0.82rem !important;
    font-weight: 500 !important; letter-spacing: 0.3px !important;
}
[data-testid="stSelectbox"] > div > div {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.14) !important;
    border-radius: 12px !important; color: #fff !important; font-size: 0.9rem !important;
}
[data-testid="stSelectbox"] > div > div:hover { border-color: rgba(140,100,255,0.5) !important; }
[data-testid="stNumberInput"] input {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.14) !important;
    border-radius: 12px !important; color: #fff !important; font-size: 0.9rem !important;
}
[data-testid="stNumberInput"] input:focus {
    border-color: rgba(140,100,255,0.6) !important;
    box-shadow: 0 0 0 3px rgba(99,60,255,0.15) !important;
}
[data-testid="stSlider"] > div > div > div > div {
    background: linear-gradient(90deg, #6b3cff, #ff9c40) !important;
}
[data-testid="stSlider"] [data-testid="stTickBar"] { color: rgba(255,255,255,0.3) !important; }

/* ── predict button ── */
[data-testid="stButton"] > button {
    width: 100% !important; padding: 0.9rem 2rem !important;
    background: linear-gradient(135deg, #6b3cff 0%, #9b59f5 50%, #ff7c20 100%) !important;
    border: none !important; border-radius: 14px !important; color: #fff !important;
    font-family: 'Syne', sans-serif !important; font-size: 1rem !important;
    font-weight: 700 !important; letter-spacing: 1px !important; text-transform: uppercase !important;
    cursor: pointer !important; transition: opacity 0.2s, transform 0.15s !important;
    box-shadow: 0 4px 30px rgba(107,60,255,0.4) !important; margin-top: 0.5rem !important;
}
[data-testid="stButton"] > button:hover {
    opacity: 0.9 !important; transform: translateY(-1px) !important;
    box-shadow: 0 8px 40px rgba(107,60,255,0.55) !important;
}
[data-testid="stButton"] > button:active { transform: translateY(0) !important; }

[data-testid="stAlert"] {
    background: rgba(255,255,255,0.05) !important;
    border-radius: 14px !important; border: 1px solid rgba(255,255,255,0.12) !important;
}

/* ── winner box ── */
.winner-box {
    text-align: center; padding: 2rem 1.5rem;
    background: linear-gradient(135deg, rgba(99,60,255,0.2), rgba(255,140,0,0.15));
    border: 1px solid rgba(180,150,255,0.3);
    border-radius: 22px; margin-top: 0.5rem; backdrop-filter: blur(20px);
}
.winner-box .trophy { font-size: 3rem; line-height: 1; margin-bottom: 0.5rem; }
.winner-box .label  {
    font-size: 0.7rem; letter-spacing: 3px; text-transform: uppercase;
    color: rgba(255,255,255,0.45); margin-bottom: 0.4rem;
}
.winner-box .team {
    font-family: 'Syne', sans-serif; font-size: 2rem; font-weight: 800;
    background: linear-gradient(135deg, #ffffff, #c9b8ff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}

hr {
    border: none !important;
    border-top: 1px solid rgba(255,255,255,0.08) !important;
    margin: 1.5rem 0 !important;
}
[data-testid="column"] { padding: 0 0.5rem !important; }
</style>
""", unsafe_allow_html=True)


# ── Load data, clusters & model ────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("ipl_dataset.csv", encoding="latin1", low_memory=False)

@st.cache_data
def load_clusters():
    return pd.read_csv("ipl_team_clusters.csv", encoding="latin1")

@st.cache_resource
def load_model():
    with open("ipl_model.pkl", "rb") as f:
        data = pickle.load(f)
    return data["model"], data["encoders"]

df         = load_data()
cluster_df = load_clusters()
model, encoders = load_model()


# ── Cluster config ─────────────────────────────────────────────────────────────
CLUSTERS = {
    2: {"label": "Elite Teams",       "css": "elite",       "tier": "tier-elite",       "emoji": "👑"},
    1: {"label": "Competitive Teams", "css": "competitive", "tier": "tier-competitive", "emoji": "⚡"},
    0: {"label": "Weak Teams",        "css": "weak",        "tier": "tier-weak",        "emoji": "🔧"},
}

# Stat columns to show as averages inside each cluster card
STATS = {
    "win_percentage":               ("Win %",     lambda v: f"{v:.1f}%"),
    "avg_score":                    ("Avg Score", lambda v: f"{v:.0f}"),
    "avg_NRR":                      ("Avg NRR",   lambda v: f"{v:+.3f}"),
    "playoff_percentage":           ("Playoff %", lambda v: f"{v:.0f}%"),
    "final_appearances_percentage": ("Finals %",  lambda v: f"{v:.0f}%"),
    "title_percentage":             ("Titles %",  lambda v: f"{v:.0f}%"),
}


# ── Helpers ────────────────────────────────────────────────────────────────────
def team_cluster(team_name):
    """Return cluster id for a team, or None if not found."""
    row = cluster_df[cluster_df["team"] == team_name]
    return int(row["group"].values[0]) if not row.empty else None

def tier_badge(team_name):
    """Return an inline HTML tier pill for a team name."""
    cid = team_cluster(team_name)
    if cid is None:
        return ""
    c = CLUSTERS[cid]
    return (f'<span class="tier-pill {c["tier"]}">'
            f'{c["emoji"]} {c["label"]}</span>')

def calculate_h2h(team_a, team_b):
    matches = df[
        ((df["team_a"] == team_a) & (df["team_b"] == team_b)) |
        ((df["team_a"] == team_b) & (df["team_b"] == team_a))
    ]
    if len(matches) == 0:
        return 50.0
    return round((matches["winner"] == team_a).sum() / len(matches) * 100, 2)

def predict_winner(team_a, team_b, venue, city, NRR_diff, last5_diff, h2h_win_pct):
    row = pd.DataFrame([{
        "team_a": team_a, "team_b": team_b, "venue": venue, "city": city,
        "NRR_diff": NRR_diff, "last5_diff": last5_diff, "h2h_win_pct": h2h_win_pct,
    }])
    row["team_a"] = encoders["team_a"].transform(row["team_a"])
    row["team_b"] = encoders["team_b"].transform(row["team_b"])
    row["venue"]  = encoders["venue"].transform(row["venue"])
    row["city"]   = encoders["city"].transform(row["city"])
    return model.predict(row)[0]


# ════════════════════════════════════════════════════════════════════════════════
# HERO
# ════════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
    <h1>🏏 IPL Winner Predictor</h1>
    <p>Machine-learning powered match outcome prediction</p>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# DASHBOARD — TEAM CLUSTERS
# ════════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-label">📊 Team Intelligence — Cluster Analysis</p>',
            unsafe_allow_html=True)

for gid in [2, 1, 0]:                          # Elite → Competitive → Weak
    cfg    = CLUSTERS[gid]
    subset = cluster_df[cluster_df["group"] == gid]
    if subset.empty:
        continue

    # team pills
    pills = "".join(f'<span class="pill">{r["team"]}</span>'
                    for _, r in subset.iterrows())

    # avg stat boxes (only columns that exist in the CSV)
    stat_boxes = ""
    for col, (label, fmt) in STATS.items():
        if col in subset.columns:
            stat_boxes += f"""
            <div class="stat-box">
                <div class="stat-val">{fmt(subset[col].mean())}</div>
                <div class="stat-key">{label}</div>
            </div>"""

    st.markdown(f"""
    <div class="cluster-card {cfg['css']}">
        <div class="cluster-head">
            <span class="cluster-emoji">{cfg['emoji']}</span>
            <span class="cluster-title">{cfg['label']}</span>
            <span class="cluster-count">{len(subset)} teams</span>
        </div>
        <div class="pills">{pills}</div>
        <div class="stat-strip">{stat_boxes}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# PREDICTOR
# ════════════════════════════════════════════════════════════════════════════════

# ── Teams ──────────────────────────────────────────────────────────────────────
st.markdown('<p class="section-label">Select Teams</p>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
team_a = col1.selectbox("🔵 Team A", df["team_a"].dropna().unique(), key="ta")
team_b = col2.selectbox("🔴 Team B", df["team_b"].dropna().unique(), key="tb")

if team_a == team_b:
    st.error("⚠️ Both teams cannot be the same. Please choose different teams.")
    st.stop()

# tier badges under the dropdowns
st.markdown(
    f'<div style="display:flex;gap:2rem;margin:0.3rem 0 0.6rem;padding:0 0.5rem;">'
    f'  <div><span style="font-size:0.78rem;color:rgba(255,255,255,0.45);">{team_a}</span>'
    f'      {tier_badge(team_a)}</div>'
    f'  <div><span style="font-size:0.78rem;color:rgba(255,255,255,0.45);">{team_b}</span>'
    f'      {tier_badge(team_b)}</div>'
    f'</div>',
    unsafe_allow_html=True
)

h2h = calculate_h2h(team_a, team_b)
st.markdown(f"""
<div class="h2h-badge">
    Head-to-Head &nbsp;·&nbsp; <strong>{team_a}</strong> win rate
    <span class="pct">{h2h}%</span>
</div>
""", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── Venue & City ───────────────────────────────────────────────────────────────
st.markdown('<p class="section-label">Match Venue</p>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
venue = col1.selectbox("🏟️ Stadium / Venue", df["venue"].dropna().unique())
city  = col2.selectbox("📍 City",            df["city"].dropna().unique())
st.markdown("<br>", unsafe_allow_html=True)

# ── Recent Form ────────────────────────────────────────────────────────────────
st.markdown('<p class="section-label">Recent Form  —  Last 5 Matches</p>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
a_wins = col1.slider(f"{team_a} wins", 0, 5, 3)
b_wins = col2.slider(f"{team_b} wins", 0, 5, 2)
st.markdown("<br>", unsafe_allow_html=True)

# ── NRR ───────────────────────────────────────────────────────────────────────
st.markdown('<p class="section-label">Net Run Rate</p>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
a_nrr = col1.number_input(f"{team_a} NRR", min_value=-5.0, max_value=5.0, value=0.0, step=0.01, format="%.2f")
b_nrr = col2.number_input(f"{team_b} NRR", min_value=-5.0, max_value=5.0, value=0.0, step=0.01, format="%.2f")
st.markdown("<br>", unsafe_allow_html=True)

# ── Predict ────────────────────────────────────────────────────────────────────
if st.button("⚡ Predict Winner", use_container_width=True):
    NRR_diff   = a_nrr - b_nrr
    last5_diff = (a_wins / 5) - (b_wins / 5)
    pred   = predict_winner(team_a, team_b, venue, city, NRR_diff, last5_diff, h2h / 100)
    winner = team_a if pred == 1 else team_b

    st.markdown(f"""
<div class="winner-box">
    <div class="trophy">🏆</div>
    <div class="label">Predicted Winner</div>
    <div class="team">{winner}</div>
    <div style="margin-top:0.7rem;">{tier_badge(winner)}</div>
</div>
""", unsafe_allow_html=True)