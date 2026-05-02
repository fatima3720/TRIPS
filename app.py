import streamlit as st
import pandas as pd
import pickle
import re
import altair as alt
from xai_shap import explain_trip, get_counterfactual
from generative_ai import generate_itinerary

st.set_page_config(
    page_title="TRIPS — Travel Risk Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

CITY_DATA = {
    "Islamabad": {"crime_index": 38.5, "peace_index": 2.45, "happiness_score": 4.5,
                  "tagline": "The Green Capital", "region": "Punjab / Federal"},
    "Lahore":    {"crime_index": 42.3, "peace_index": 2.45, "happiness_score": 4.5,
                  "tagline": "City of Gardens", "region": "Punjab"},
    "Karachi":   {"crime_index": 55.1, "peace_index": 2.45, "happiness_score": 4.5,
                  "tagline": "City of Lights", "region": "Sindh"},
    "Peshawar":  {"crime_index": 48.7, "peace_index": 2.45, "happiness_score": 4.5,
                  "tagline": "City of Flowers", "region": "Khyber Pakhtunkhwa"},
    "Quetta":    {"crime_index": 46.2, "peace_index": 2.45, "happiness_score": 4.5,
                  "tagline": "Fruit Garden of Pakistan", "region": "Balochistan"},
}

CITY_TEMP = {
    "Islamabad": {"Winter": 10, "Spring": 22, "Summer": 36, "Autumn": 24},
    "Lahore":    {"Winter": 14, "Spring": 28, "Summer": 40, "Autumn": 28},
    "Karachi":   {"Winter": 20, "Spring": 30, "Summer": 36, "Autumn": 30},
    "Peshawar":  {"Winter": 8,  "Spring": 26, "Summer": 40, "Autumn": 26},
    "Quetta":    {"Winter": 4,  "Spring": 20, "Summer": 34, "Autumn": 22},
}

CITY_PHOTOS = {
    "Islamabad": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1e/Faisal_Mosque_Backdrop.jpg/1280px-Faisal_Mosque_Backdrop.jpg",
    "Lahore":    "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Badshahi_Mosque_at_night.jpg/1280px-Badshahi_Mosque_at_night.jpg",
    "Karachi":   "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0d/Sea_View%2C_Karachi.jpg/1280px-Sea_View%2C_Karachi.jpg",
    "Peshawar":  "https://upload.wikimedia.org/wikipedia/commons/thumb/7/74/Peshawar_museum.jpg/1280px-Peshawar_museum.jpg",
    "Quetta":    "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8e/Quetta_City_View.jpg/1280px-Quetta_City_View.jpg",
}

CITY_GRADIENTS = {
    "Islamabad": "linear-gradient(135deg,#0b3d2e,#1a5c44,#0d1117)",
    "Lahore":    "linear-gradient(135deg,#3d1a0b,#7a3520,#0d1117)",
    "Karachi":   "linear-gradient(135deg,#0b2a3d,#1a4d6e,#0d1117)",
    "Peshawar":  "linear-gradient(135deg,#2a1a0b,#5c3a1a,#0d1117)",
    "Quetta":    "linear-gradient(135deg,#1a0b2a,#3d1f5c,#0d1117)",
}

SEASON_MI   = {"Winter": "ac_unit", "Spring": "local_florist", "Summer": "wb_sunny", "Autumn": "park"}
PURPOSE_MI  = {"Tourism": "photo_camera", "Business": "business_center", "Education": "school"}

st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,300;0,9..144,600;0,9..144,700;0,9..144,800;1,9..144,400&family=Sora:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@24,300,0,0" rel="stylesheet">

<style>
:root {
  --navy:      #0b1120;
  --gold:      #c9a84c;
  --gold-lt:   #e8c96e;
  --gold-dk:   #a07828;
  --cream:     #faf8f4;
  --paper:     #ffffff;
  --ink:       #111827;
  --slate:     #374151;
  --muted:     #6b7280;
  --ghost:     #9ca3af;
  --line:      #e5e7eb;
  --risk-r:    #b91c1c;
  --risk-r-bg: #fef2f2;
  --risk-r-bd: #fecaca;
  --risk-y:    #92400e;
  --risk-y-bg: #fffbeb;
  --risk-y-bd: #fde68a;
  --risk-g:    #14532d;
  --risk-g-bg: #f0fdf4;
  --risk-g-bd: #bbf7d0;
}
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] {
  font-family: 'Sora', sans-serif;
  color: var(--ink);
  background: var(--cream);
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2rem 5rem !important; max-width: 1440px !important; }

.ms {
  font-family: 'Material Symbols Outlined';
  font-size: inherit; font-style: normal;
  font-weight: normal; line-height: 1;
  display: inline-block; vertical-align: middle;
  user-select: none;
  font-variation-settings: 'FILL' 0,'wght' 300,'GRAD' 0,'opsz' 24;
}
.ms-fill { font-variation-settings: 'FILL' 1,'wght' 400,'GRAD' 0,'opsz' 24; }

.hero {
  background: var(--navy);
  margin: -1rem -2rem 2.8rem;
  padding: 52px 56px 48px;
  position: relative; overflow: hidden;
}
.hero::before {
  content: '';
  position: absolute; inset: 0;
  background-image:
    linear-gradient(rgba(201,168,76,0.04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(201,168,76,0.04) 1px, transparent 1px);
  background-size: 48px 48px;
}
.hero::after {
  content: '';
  position: absolute; top: -120px; right: -80px;
  width: 480px; height: 480px; border-radius: 50%;
  background: radial-gradient(circle, rgba(201,168,76,0.12) 0%, transparent 65%);
}
.hero-inner { position: relative; z-index: 1; }
.hero-top { display: flex; align-items: center; gap: 18px; margin-bottom: 14px; }
.hero-badge {
  width: 54px; height: 54px;
  background: linear-gradient(135deg, var(--gold-dk), var(--gold));
  border-radius: 15px;
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 0 0 1px rgba(201,168,76,0.3), 0 12px 28px rgba(201,168,76,0.2);
}
.hero-badge .ms { font-size: 26px; color: var(--navy); }
.hero-wordmark {
  font-family: 'Fraunces', serif;
  font-size: 40px; font-weight: 800;
  color: white; letter-spacing: 4px; line-height: 1;
}
.hero-wordmark span {
  background: linear-gradient(90deg, var(--gold), var(--gold-lt));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.hero-sub {
  font-size: 13px; font-weight: 300;
  color: rgba(255,255,255,0.45);
  letter-spacing: 0.3px; margin-bottom: 22px;
}
.hero-tags { display: flex; flex-wrap: wrap; gap: 8px; }
.htag {
  display: inline-flex; align-items: center; gap: 6px;
  border: 1px solid rgba(201,168,76,0.2);
  border-radius: 100px; padding: 5px 14px 5px 10px;
  font-size: 11.5px; font-weight: 500;
  color: rgba(255,255,255,0.55);
  background: rgba(201,168,76,0.06);
}
.htag .ms { font-size: 13px; color: var(--gold); }

div[data-testid="stSidebar"] {
  background: linear-gradient(180deg,#0d1117,#161d2a,#0d1117) !important;
  border-right: 1px solid rgba(201,168,76,0.18) !important;
}
div[data-testid="stSidebar"] label {
  color: rgba(255,255,255,0.55) !important;
  font-size: 10.5px !important; font-weight: 700 !important;
  letter-spacing: 1.4px !important; text-transform: uppercase !important;
}
div[data-testid="stSidebar"] .stSelectbox > div > div {
  background: rgba(255,255,255,0.07) !important;
  border: 1px solid rgba(201,168,76,0.2) !important;
  border-radius: 10px !important;
  font-size: 14px !important;
}
div[data-testid="stSidebar"] .stSelectbox > div > div:hover {
  border-color: rgba(201,168,76,0.45) !important;
}

.sb-label {
  font-size: 9.5px !important; font-weight: 700 !important;
  letter-spacing: 2px !important; text-transform: uppercase !important;
  color: var(--gold) !important; padding: 6px 0 8px; display: block;
}
.sb-hr { border: none; border-top: 1px solid rgba(201,168,76,0.12); margin: 14px 0; }

.sb-panel {
  background: rgba(201,168,76,0.08);
  border: 1px solid rgba(201,168,76,0.35);
  border-radius: 14px; padding: 18px 16px; margin: 10px 0;
  box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}
.sb-city-name {
  font-family: 'Fraunces', serif;
  font-size: 17px !important; font-weight: 700 !important;
  color: #ffffff !important;
  display: flex; align-items: center; gap: 8px;
  margin-bottom: 14px;
  text-transform: none !important; letter-spacing: 0 !important;
}
.sb-city-name .ms { font-size: 17px; color: var(--gold) !important; }
.sb-row {
  display: flex; justify-content: space-between; align-items: center;
  padding: 8px 0; border-bottom: 1px solid rgba(255,255,255,0.08);
}
.sb-row:last-child { border-bottom: none; }
.sb-key {
  display: flex; align-items: center; gap: 6px;
  font-size: 12px !important; color: #a0aec0 !important;
  font-weight: 500 !important;
  text-transform: none !important; letter-spacing: 0 !important;
}
.sb-key .ms { font-size: 15px; color: var(--gold) !important; }
.sb-val {
  font-size: 14px !important; font-weight: 700 !important;
  color: #ffffff !important;
  text-transform: none !important; letter-spacing: 0 !important;
}
.sb-foot {
  font-size: 10.5px !important; color: rgba(255,255,255,0.3) !important;
  text-align: center; line-height: 1.8;
  text-transform: none !important; letter-spacing: 0 !important;
}

.stButton > button {
  background: linear-gradient(135deg, var(--gold-dk), var(--gold)) !important;
  color: var(--navy) !important; border: none !important;
  border-radius: 10px !important; padding: 13px 20px !important;
  font-family: 'Sora', sans-serif !important;
  font-size: 13px !important; font-weight: 700 !important;
  width: 100% !important;
  box-shadow: 0 4px 18px rgba(160,120,40,0.35) !important;
}
.stButton > button:hover {
  box-shadow: 0 8px 28px rgba(160,120,40,0.5) !important;
  transform: translateY(-1px) !important;
}

.feat-wrap {
  display: grid; grid-template-columns: repeat(3,1fr);
  gap: 20px; margin-bottom: 24px;
}
.feat-card {
  background: var(--paper); border: 1px solid var(--line);
  border-radius: 20px; padding: 30px 26px 26px;
  position: relative; overflow: hidden;
  box-shadow: 0 2px 16px rgba(0,0,0,0.05);
  transition: transform 0.2s, box-shadow 0.2s;
}
.feat-card:hover { transform: translateY(-4px); box-shadow: 0 12px 40px rgba(0,0,0,0.09); }
.feat-card::after {
  content: ''; position: absolute;
  bottom: 0; left: 0; right: 0; height: 3px;
  border-radius: 0 0 20px 20px;
  background: linear-gradient(90deg, var(--gold-dk), var(--gold));
}
.feat-icon {
  width: 48px; height: 48px; border-radius: 13px;
  display: flex; align-items: center; justify-content: center;
  margin-bottom: 18px; background: #f9f6ef;
  border: 1px solid rgba(201,168,76,0.2);
}
.feat-icon .ms { font-size: 22px; color: var(--gold-dk); }
.feat-title {
  font-family: 'Fraunces', serif;
  font-size: 18px; font-weight: 700; color: var(--ink); margin-bottom: 10px;
}
.feat-body { font-size: 13px; color: var(--muted); line-height: 1.7; }

.howto {
  background: var(--paper); border: 1px solid var(--line);
  border-radius: 20px; padding: 36px;
  box-shadow: 0 2px 16px rgba(0,0,0,0.05);
}
.howto-title {
  font-family: 'Fraunces', serif;
  font-size: 24px; font-weight: 700; color: var(--ink);
  text-align: center; margin-bottom: 32px;
}
.steps { display: grid; grid-template-columns: repeat(5,1fr); gap: 14px; }
.step { text-align: center; }
.step-circle {
  width: 38px; height: 38px; border-radius: 50%;
  border: 2px solid var(--gold);
  color: var(--gold-dk);
  font-family: 'Fraunces', serif;
  font-size: 16px; font-weight: 700;
  display: flex; align-items: center; justify-content: center;
  margin: 0 auto 10px;
}
.step .ms { font-size: 22px; color: var(--ghost); margin-bottom: 8px; display: block; }
.step-label { font-size: 12px; color: var(--muted); line-height: 1.55; }

.city-banner {
  border-radius: 22px; overflow: hidden;
  height: 220px; position: relative;
  margin-bottom: 22px;
  box-shadow: 0 10px 48px rgba(0,0,0,0.28);
  background: var(--navy);
}
.city-banner img { width: 100%; height: 100%; object-fit: cover; opacity: 0.75; }
.city-banner-overlay {
  position: absolute; inset: 0;
  background: linear-gradient(90deg,rgba(11,17,32,0.92) 0%,rgba(11,17,32,0.55) 60%,rgba(11,17,32,0.2) 100%);
  padding: 30px 36px;
  display: flex; flex-direction: column; justify-content: flex-end;
}
.city-banner-name {
  font-family: 'Fraunces', serif;
  font-size: 34px; font-weight: 800; color: white; line-height: 1.1;
}
.city-banner-meta { display: flex; align-items: center; gap: 14px; margin-top: 6px; }
.city-banner-meta span {
  font-size: 12px; color: rgba(255,255,255,0.55);
  display: flex; align-items: center; gap: 4px;
}
.city-banner-meta .ms { font-size: 13px; color: var(--gold); }

.risk-bar {
  border-radius: 18px; padding: 26px 30px;
  margin-bottom: 22px;
  display: flex; align-items: center; gap: 22px;
}
.risk-bar.hi { background: var(--risk-r-bg); border: 1px solid var(--risk-r-bd); }
.risk-bar.md { background: var(--risk-y-bg); border: 1px solid var(--risk-y-bd); }
.risk-bar.lo { background: var(--risk-g-bg); border: 1px solid var(--risk-g-bd); }
.risk-icon-box {
  width: 62px; height: 62px; border-radius: 15px;
  display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.risk-bar.hi .risk-icon-box { background: rgba(185,28,28,0.1); }
.risk-bar.md .risk-icon-box { background: rgba(146,64,14,0.1); }
.risk-bar.lo .risk-icon-box { background: rgba(20,83,45,0.1); }
.risk-icon-box .ms { font-size: 30px; }
.risk-bar.hi .risk-icon-box .ms { color: var(--risk-r); }
.risk-bar.md .risk-icon-box .ms { color: var(--risk-y); }
.risk-bar.lo .risk-icon-box .ms { color: var(--risk-g); }
.risk-eyebrow {
  font-size: 9.5px; font-weight: 700;
  letter-spacing: 1.8px; text-transform: uppercase; margin-bottom: 3px;
}
.risk-bar.hi .risk-eyebrow { color: var(--risk-r); }
.risk-bar.md .risk-eyebrow { color: var(--risk-y); }
.risk-bar.lo .risk-eyebrow { color: var(--risk-g); }
.risk-headline {
  font-family: 'Fraunces', serif;
  font-size: 26px; font-weight: 800; color: var(--ink); line-height: 1.1; margin-bottom: 4px;
}
.risk-desc { font-size: 13px; color: var(--muted); line-height: 1.65; }

.stat-strip {
  display: grid; grid-template-columns: repeat(4,1fr);
  gap: 14px; margin-bottom: 22px;
}
.stat-chip {
  background: var(--paper); border: 1px solid var(--line);
  border-radius: 16px; padding: 20px 14px;
  display: flex; flex-direction: column;
  align-items: center; gap: 8px;
  box-shadow: 0 2px 10px rgba(0,0,0,0.04);
}
.stat-chip .ms { font-size: 22px; color: var(--gold-dk); }
.stat-val {
  font-family: 'Fraunces', serif;
  font-size: 21px; font-weight: 700; color: var(--ink);
}
.stat-lbl { font-size: 10px; color: var(--ghost); text-transform: uppercase; letter-spacing: 0.8px; font-weight: 600; }

.sc {
  background: var(--paper); border: 1px solid var(--line);
  border-radius: 20px; padding: 28px 30px; margin-bottom: 20px;
  box-shadow: 0 2px 16px rgba(0,0,0,0.04);
}
.sc-hd { display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }
.sc-hd .ms { font-size: 20px; color: var(--gold-dk); }
.sc-title { font-family: 'Fraunces', serif; font-size: 19px; font-weight: 700; color: var(--ink); }
.sc-sub { font-size: 12px; color: var(--ghost); margin-bottom: 20px; padding-left: 30px; }

.tip-box {
  background: #faf8f0; border: 1px solid rgba(201,168,76,0.25);
  border-left: 4px solid var(--gold); border-radius: 12px;
  padding: 18px 22px; display: flex; gap: 14px; align-items: flex-start;
  font-size: 13.5px; line-height: 1.75; color: var(--slate);
}
.tip-box .ms { font-size: 20px; color: var(--gold-dk); flex-shrink: 0; margin-top: 2px; }

.itin-day {
  background: var(--cream); border: 1px solid var(--line);
  border-left: 4px solid var(--gold);
  border-radius: 12px; padding: 20px 24px; margin-bottom: 14px;
}
.itin-day-title {
  font-family: 'Fraunces', serif;
  font-size: 17px; font-weight: 700; color: var(--ink);
  margin-bottom: 12px;
  display: flex; align-items: center; gap: 10px;
}
.itin-day-title::before {
  content: "";
  display: inline-block; width: 8px; height: 8px;
  border-radius: 50%; background: var(--gold); flex-shrink: 0;
}
.itin-list { margin: 0; padding: 0; list-style: none; }
.itin-list li {
  position: relative; padding: 6px 0 6px 22px;
  font-size: 13.5px; line-height: 1.75; color: var(--slate);
  border-bottom: 1px solid rgba(0,0,0,0.04);
}
.itin-list li:last-child { border-bottom: none; }
.itin-list li::before {
  content: ""; position: absolute; left: 0; top: 14px;
  width: 6px; height: 6px; border-radius: 50%;
  background: rgba(201,168,76,0.6);
}

.back-wrap .stButton > button {
  background: var(--navy) !important;
  color: white !important;
}

.footer {
  text-align: center; padding: 36px 0 16px;
  border-top: 1px solid var(--line); margin-top: 12px;
}
.footer-logo {
  font-family: 'Fraunces', serif;
  font-size: 15px; font-weight: 800; letter-spacing: 3px;
  background: linear-gradient(90deg, var(--gold-dk), var(--gold));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text; margin-bottom: 6px;
}
.footer-copy { font-size: 11px; color: var(--ghost); line-height: 1.7; }
</style>
""", unsafe_allow_html=True)

model    = pickle.load(open("models/trips_model.pkl",     "rb"))
le_city  = pickle.load(open("models/le_city.pkl",         "rb"))
scaler   = pickle.load(open("models/scaler.pkl",          "rb"))
features = pickle.load(open("models/feature_columns.pkl", "rb"))

if "page" not in st.session_state:
    st.session_state.page = "home"

st.markdown("""
<div class="hero">
  <div class="hero-inner">
    <div class="hero-top">
      <div class="hero-badge"><span class="ms ms-fill">travel_explore</span></div>
      <div class="hero-wordmark">TR<span>IPS</span></div>
    </div>
    <div class="hero-sub">Travel Risk Intelligence &amp; Planning System &nbsp;·&nbsp; Pakistan</div>
    <div class="hero-tags">
      <span class="htag"><span class="ms">hub</span> XGBoost · Random Forest · Logistic Regression</span>
      <span class="htag"><span class="ms">query_stats</span> SHAP Explainability</span>
      <span class="htag"><span class="ms">auto_awesome</span> LLaMA 3 via Groq</span>
      <span class="htag"><span class="ms">location_on</span> 5 Major Pakistani Cities</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

if st.session_state.page == "home":
    with st.sidebar:
        st.markdown('<span class="sb-label">Trip Configuration</span>', unsafe_allow_html=True)
        city           = st.selectbox("Destination City",  list(CITY_DATA.keys()))
        season         = st.selectbox("Travel Season",     ["Winter","Spring","Summer","Autumn"])
        travel_purpose = st.selectbox("Purpose of Travel", ["Tourism","Business","Education"])
        avg_temp    = CITY_TEMP[city][season]
        crime_index = CITY_DATA[city]["crime_index"]
        st.markdown('<hr class="sb-hr">', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="sb-panel">
          <div class="sb-city-name"><span class="ms ms-fill">location_city</span>{city}</div>
          <div class="sb-row">
            <span class="sb-key"><span class="ms">{SEASON_MI[season]}</span>Season</span>
            <span class="sb-val">{season}</span>
          </div>
          <div class="sb-row">
            <span class="sb-key"><span class="ms">device_thermostat</span>Temperature</span>
            <span class="sb-val">{avg_temp}&deg;C</span>
          </div>
          <div class="sb-row">
            <span class="sb-key"><span class="ms">shield</span>Crime Index</span>
            <span class="sb-val">{crime_index}</span>
          </div>
          <div class="sb-row">
            <span class="sb-key"><span class="ms">{PURPOSE_MI[travel_purpose]}</span>Purpose</span>
            <span class="sb-val">{travel_purpose}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('<hr class="sb-hr">', unsafe_allow_html=True)
        analyze = st.button("Analyze My Trip")
        st.markdown('<hr class="sb-hr">', unsafe_allow_html=True)
        st.markdown('<div class="sb-foot">TRIPS v1.0 · AI-Powered Travel Safety<br>XGBoost · SHAP · Groq LLaMA 3</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="feat-wrap">
      <div class="feat-card">
        <div class="feat-icon"><span class="ms">hub</span></div>
        <div class="feat-title">Ensemble AI Models</div>
        <div class="feat-body">XGBoost, Random Forest and Logistic Regression run in parallel delivering maximum accuracy on risk classification across five cities.</div>
      </div>
      <div class="feat-card">
        <div class="feat-icon"><span class="ms">query_stats</span></div>
        <div class="feat-title">SHAP Explainability</div>
        <div class="feat-body">Every prediction is backed by SHAP force plots — see precisely which features elevated or reduced your risk score.</div>
      </div>
      <div class="feat-card">
        <div class="feat-icon"><span class="ms">map</span></div>
        <div class="feat-title">LLaMA 3 Itineraries</div>
        <div class="feat-body">Meta LLaMA 3 via Groq generates a tailored 5-day itinerary calibrated to your city, season, purpose and predicted risk level.</div>
      </div>
    </div>
    <div class="howto">
      <div class="howto-title">How to Use TRIPS</div>
      <div class="steps">
        <div class="step">
          <div class="step-circle">1</div>
          <span class="ms">location_on</span>
          <div class="step-label">Select your <strong>destination city</strong> from the sidebar</div>
        </div>
        <div class="step">
          <div class="step-circle">2</div>
          <span class="ms">event_note</span>
          <div class="step-label">Pick your <strong>travel season</strong> and purpose of visit</div>
        </div>
        <div class="step">
          <div class="step-circle">3</div>
          <span class="ms">sync</span>
          <div class="step-label">Climate and crime data loads <strong>automatically</strong></div>
        </div>
        <div class="step">
          <div class="step-circle">4</div>
          <span class="ms">manage_search</span>
          <div class="step-label">Click <strong>Analyze My Trip</strong> for your AI risk report</div>
        </div>
        <div class="step">
          <div class="step-circle">5</div>
          <span class="ms">flight_takeoff</span>
          <div class="step-label">Receive a <strong>personalized 5-day itinerary</strong> from LLaMA 3</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if analyze:
        st.session_state.city           = city
        st.session_state.season         = season
        st.session_state.travel_purpose = travel_purpose
        st.session_state.avg_temp       = avg_temp
        st.session_state.crime_index    = crime_index
        st.session_state.page           = "results"
        st.rerun()

if st.session_state.page == "results":
    city           = st.session_state.city
    season         = st.session_state.season
    travel_purpose = st.session_state.travel_purpose
    avg_temp       = st.session_state.avg_temp
    crime_index    = st.session_state.crime_index

    city_encoded   = le_city.transform([city])[0]
    numeric_vals   = pd.DataFrame(
        [[CITY_DATA[city]["peace_index"], crime_index, CITY_DATA[city]["happiness_score"], avg_temp]],
        columns=["peace_index","crime_index","happiness_score","avg_temp"]
    )
    numeric_scaled = scaler.transform(numeric_vals)
    row = {
        "city":                    city_encoded,
        "peace_index":             numeric_scaled[0][0],
        "crime_index":             numeric_scaled[0][1],
        "happiness_score":         numeric_scaled[0][2],
        "avg_temp":                numeric_scaled[0][3],
        "season_Autumn":           season == "Autumn",
        "season_Spring":           season == "Spring",
        "season_Summer":           season == "Summer",
        "season_Winter":           season == "Winter",
        "travel_purpose_Business": travel_purpose == "Business",
        "travel_purpose_Education":travel_purpose == "Education",
        "travel_purpose_Tourism":  travel_purpose == "Tourism",
    }
    user_df    = pd.DataFrame([row])[features]
    risk_code  = model.predict(user_df)[0]
    risk_label = ["High","Low","Medium"][risk_code]
    proba      = model.predict_proba(user_df)[0]

    RCFG = {
        "High":   {"ms":"warning",      "cls":"hi",
                   "desc":"Elevated safety concerns detected. Enhanced vigilance and precautions are strongly recommended."},
        "Medium": {"ms":"error_outline","cls":"md",
                   "desc":"Moderate risk detected. Travel is feasible with situational awareness and safety protocols."},
        "Low":    {"ms":"verified_user","cls":"lo",
                   "desc":"This destination presents a relatively safe profile. Enjoy your trip with standard precautions."},
    }
    cfg = RCFG[risk_label]

    with st.sidebar:
        st.markdown('<span class="sb-label">Current Analysis</span>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="sb-panel">
          <div class="sb-city-name"><span class="ms ms-fill">location_city</span>{city}</div>
          <div class="sb-row">
            <span class="sb-key"><span class="ms">{SEASON_MI[season]}</span>Season</span>
            <span class="sb-val">{season}</span>
          </div>
          <div class="sb-row">
            <span class="sb-key"><span class="ms">device_thermostat</span>Temperature</span>
            <span class="sb-val">{avg_temp}&deg;C</span>
          </div>
          <div class="sb-row">
            <span class="sb-key"><span class="ms">shield</span>Crime Index</span>
            <span class="sb-val">{crime_index}</span>
          </div>
          <div class="sb-row">
            <span class="sb-key"><span class="ms">{PURPOSE_MI[travel_purpose]}</span>Purpose</span>
            <span class="sb-val">{travel_purpose}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('<hr class="sb-hr">', unsafe_allow_html=True)
        st.markdown('<div class="back-wrap">', unsafe_allow_html=True)
        if st.button("Plan Another Trip"):
            st.session_state.page = "home"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="city-banner" style="background:{CITY_GRADIENTS[city]};">
      <img src="{CITY_PHOTOS[city]}" alt="{city}" onerror="this.style.display='none'">
      <div class="city-banner-overlay">
        <div class="city-banner-name">{city}</div>
        <div class="city-banner-meta">
          <span><span class="ms">location_on</span>{CITY_DATA[city]['region']}</span>
          <span><span class="ms">calendar_today</span>{season}</span>
          <span><span class="ms">{PURPOSE_MI[travel_purpose]}</span>{travel_purpose}</span>
          <span><span class="ms">info</span>{CITY_DATA[city]['tagline']}</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="risk-bar {cfg['cls']}">
      <div class="risk-icon-box"><span class="ms ms-fill">{cfg['ms']}</span></div>
      <div>
        <div class="risk-eyebrow">AI Risk Assessment</div>
        <div class="risk-headline">{risk_label} Risk Level</div>
        <div class="risk-desc">{cfg['desc']}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="stat-strip">
      <div class="stat-chip"><span class="ms ms-fill">location_city</span>
        <div class="stat-val">{city}</div><div class="stat-lbl">Destination</div></div>
      <div class="stat-chip"><span class="ms ms-fill">wb_cloudy</span>
        <div class="stat-val">{season}</div><div class="stat-lbl">Season</div></div>
      <div class="stat-chip"><span class="ms ms-fill">device_thermostat</span>
        <div class="stat-val">{avg_temp}&deg;C</div><div class="stat-lbl">Temperature</div></div>
      <div class="stat-chip"><span class="ms ms-fill">security</span>
        <div class="stat-val">{crime_index}</div><div class="stat-lbl">Crime Index</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""<div class="sc">
      <div class="sc-hd"><span class="ms">donut_large</span><span class="sc-title">Risk Probability Breakdown</span></div>
      <div class="sc-sub">Ensemble model confidence scores</div>
    """, unsafe_allow_html=True)

    risk_order = ["High","Medium","Low"]
    pct_vals   = [round(proba[0]*100,1), round(proba[2]*100,1), round(proba[1]*100,1)]
    bar_colors = ["#b91c1c","#92400e","#15803d"]
    bar_light  = ["#fee2e2","#fef3c7","#dcfce7"]
    pdf = pd.DataFrame({
        "Risk":     risk_order,
        "Pct":      pct_vals,
        "PctLabel": [f"{int(round(v))}%" for v in pct_vals],
    })
    col_bar, col_bullet = st.columns([3,2])
    with col_bar:
        vbars = alt.Chart(pdf).mark_bar(cornerRadiusTopLeft=8,cornerRadiusTopRight=8,size=58).encode(
            x=alt.X("Risk:N",sort=risk_order,axis=alt.Axis(title=None,labelFont="Sora",labelFontSize=13,labelAngle=0,tickOpacity=0,domainColor="#e5e7eb")),
            y=alt.Y("Pct:Q",scale=alt.Scale(domain=[0,100]),axis=alt.Axis(title="Confidence (%)",titleFont="Sora",titleFontSize=11,titleColor="#9ca3af",labelFont="Sora",labelFontSize=11,labelColor="#9ca3af",gridColor="#f3f4f6",gridDash=[3,3],domainOpacity=0,tickOpacity=0,values=[0,25,50,75,100])),
            color=alt.Color("Risk:N",scale=alt.Scale(domain=risk_order,range=bar_colors),legend=None),
            tooltip=[alt.Tooltip("Risk:N",title="Risk Level"),alt.Tooltip("Pct:Q",title="Confidence (%)",format=".1f")]
        )
        vlabels = alt.Chart(pdf).mark_text(dy=-14,font="Sora",fontSize=15,fontWeight=700).encode(
            x=alt.X("Risk:N",sort=risk_order),
            y=alt.Y("Pct:Q",scale=alt.Scale(domain=[0,100])),
            text=alt.Text("PctLabel:N"),
            color=alt.Color("Risk:N",scale=alt.Scale(domain=risk_order,range=bar_colors),legend=None)
        )
        st.altair_chart((vbars+vlabels).properties(height=280).configure_view(strokeWidth=0,fill="#ffffff"), use_container_width=True)

    with col_bullet:
        hbg = alt.Chart(pdf).transform_calculate(Max="100").mark_bar(cornerRadiusTopRight=8,cornerRadiusBottomRight=8,size=28,opacity=1).encode(
            y=alt.Y("Risk:N",sort=risk_order,axis=alt.Axis(title=None,labelFont="Sora",labelFontSize=13,labelFontWeight=500,tickOpacity=0,domainOpacity=0)),
            x=alt.X("Max:Q",scale=alt.Scale(domain=[0,100]),axis=None),
            color=alt.Color("Risk:N",scale=alt.Scale(domain=risk_order,range=bar_light),legend=None)
        )
        hfg = alt.Chart(pdf).mark_bar(cornerRadiusTopRight=8,cornerRadiusBottomRight=8,size=28).encode(
            y=alt.Y("Risk:N",sort=risk_order),
            x=alt.X("Pct:Q",scale=alt.Scale(domain=[0,100]),axis=alt.Axis(title="Confidence (%)",titleFont="Sora",titleFontSize=11,titleColor="#9ca3af",labelFont="Sora",labelFontSize=11,labelColor="#9ca3af",gridColor="#f3f4f6",gridDash=[3,3],domainOpacity=0,tickOpacity=0)),
            color=alt.Color("Risk:N",scale=alt.Scale(domain=risk_order,range=bar_colors),legend=None),
            tooltip=[alt.Tooltip("Risk:N",title="Risk"),alt.Tooltip("Pct:Q",title="Confidence (%)",format=".1f")]
        )
        hlabels = alt.Chart(pdf).mark_text(align="left",dx=7,font="Sora",fontSize=12,fontWeight=600).encode(
            y=alt.Y("Risk:N",sort=risk_order),
            x=alt.X("Pct:Q"),
            text=alt.Text("PctLabel:N"),
            color=alt.Color("Risk:N",scale=alt.Scale(domain=risk_order,range=bar_colors),legend=None)
        )
        st.altair_chart((hbg+hfg+hlabels).properties(height=280).configure_view(strokeWidth=0,fill="#ffffff"), use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""<div class="sc">
      <div class="sc-hd"><span class="ms">psychology</span><span class="sc-title">Why This Risk Score?</span></div>
      <div class="sc-sub">SHAP local explanation — features that pushed this prediction up or down</div>
    """, unsafe_allow_html=True)
    explain_trip(user_df)
    st.image("shap_local.png", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    tip = get_counterfactual(user_df.iloc[0])
    st.markdown(f"""<div class="sc">
      <div class="sc-hd"><span class="ms">tips_and_updates</span><span class="sc-title">How to Reduce Your Risk</span></div>
      <div class="sc-sub">Counterfactual guidance — what changes would improve your risk classification</div>
      <div class="tip-box"><span class="ms ms-fill">lightbulb</span><div>{tip}</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown("""<div class="sc">
      <div class="sc-hd"><span class="ms">map</span><span class="sc-title">Your Personalized 5-Day Itinerary</span></div>
      <div class="sc-sub">Generated by Meta LLaMA 3 via Groq · calibrated to your city, season, purpose and risk level</div>
    """, unsafe_allow_html=True)

    with st.spinner("Generating your itinerary with LLaMA 3..."):
        itinerary_raw = generate_itinerary(city, risk_label, str(crime_index), travel_purpose)

    clean = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', itinerary_raw)
    clean = re.sub(r'\*(.*?)\*',     r'<em>\1</em>',         clean)
    days  = re.split(r'(?=\bDay\s+\d+)', clean, flags=re.IGNORECASE)
    days  = [d.strip() for d in days if d.strip() and re.match(r'Day\s+\d+', d.strip(), re.IGNORECASE)]

    itin_html = ""
    for day in days:
        lines = [l.strip() for l in day.splitlines() if l.strip()]
        if not lines:
            continue
        title = re.sub(r'[\*#]','', lines[0]).strip()
        bullets = ""
        for line in lines[1:]:
            line = re.sub(r'^[-•*·]+\s*', '', line).strip()
            if line:
                bullets += f"<li>{line}</li>"
        itin_html += f"""
        <div class="itin-day">
          <div class="itin-day-title">{title}</div>
          <ul class="itin-list">{bullets}</ul>
        </div>"""

    if not itin_html:
        itin_html = f"<p style='font-size:14px;color:var(--slate);line-height:1.8;'>{itinerary_raw}</p>"

    st.markdown(itin_html, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""<div class="sc">
      <div class="sc-hd"><span class="ms">bar_chart</span><span class="sc-title">Global Feature Importance</span></div>
      <div class="sc-sub">SHAP summary — most influential features across the entire training dataset</div>
    """, unsafe_allow_html=True)
    st.image("shap_global.png", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("""
<div class="footer">
  <div class="footer-logo">TRIPS</div>
  <div class="footer-copy">Travel Risk Intelligence &amp; Planning System &nbsp;·&nbsp; XGBoost · SHAP · Groq LLaMA 3 · Pakistan · v1.0</div>
</div>
""", unsafe_allow_html=True)