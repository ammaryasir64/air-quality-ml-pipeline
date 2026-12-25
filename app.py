import json, os, time
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from airpulse.data import fetch, POLLUTANTS
from airpulse.predict import forecast
from airpulse.train import MODEL, METRICS

PKT = pd.Timedelta(hours=5)
ORDER = ["Lahore", "Islamabad", "Rawalpindi", "Karachi", "Quetta", "Multan", "Faisalabad", "Peshawar"]
BANDS = [(50, "Good", "#22c55e", "Great day to be outside."),
         (100, "Moderate", "#eab308", "Sensitive people should watch for symptoms."),
         (150, "Unhealthy for sensitive groups", "#f97316", "Children and asthma patients should limit long outdoor activity."),
         (200, "Unhealthy", "#ef4444", "Limit outdoor exertion and consider a mask."),
         (300, "Very unhealthy", "#a855f7", "Stay indoors where possible and keep windows closed."),
         (500, "Hazardous", "#f43f5e", "Avoid going outside.")]
def band(v): return next(b[1:] for b in BANDS if v <= b[0])
def utc_now(): return pd.Timestamp.now(tz="UTC").tz_localize(None)

st.set_page_config(page_title="AIRPULSE", page_icon="🌬️", layout="wide")
st.markdown("""<style>
.stApp {background:radial-gradient(circle at 15% 0%,#12315a 0,#060d1f 45%)}
header[data-testid="stHeader"] {background:transparent}
[data-testid="stStatusWidget"] {display:none}
.block-container {max-width:1100px}
.hero {padding:22px 28px;border-radius:22px;background:linear-gradient(120deg,#0f2a4a,#0b3b37);border:1px solid #1f4a63;margin-bottom:14px}
.hero h1 {margin:0;padding:0;font-size:2.2rem;letter-spacing:3px}
.card {border-radius:20px;padding:18px 20px;background:rgba(20,34,62,.75);border:1px solid var(--c);box-shadow:0 0 24px -10px var(--c);min-height:148px;margin-bottom:8px;animation:up .6s ease;transition:transform .2s}
.card:hover {transform:translateY(-6px);box-shadow:0 8px 30px -8px var(--c)}
.card b {display:block;font-size:2.8rem;line-height:1.2;color:var(--c)}
.card small {color:#9fb0cc}
@keyframes up {from {opacity:0;transform:translateY(18px)} to {opacity:1}}
.stButton button {border-radius:999px}
button[kind="primary"] {background:linear-gradient(90deg,#16a34a,#0891b2);border:0}
.loader {display:flex;flex-direction:column;align-items:center;padding:50px}
.ring {width:90px;height:90px;border-radius:50%;border:6px solid #1e2b45;border-top-color:#22d3ee;border-right-color:#22c55e;animation:spin .9s linear infinite}
.wind {font-size:2rem;margin-top:-62px;margin-bottom:34px;animation:beat 1s ease-in-out infinite alternate}
@keyframes spin {to {transform:rotate(360deg)}}
@keyframes beat {to {transform:scale(1.3)}}
/* forecast button: hover par bara aur chamakta hai */
button[kind="primary"] {padding:.8rem 1rem;transition:transform .25s cubic-bezier(.3,1.8,.5,1),box-shadow .25s;animation:pulse 2s infinite}
button[kind="primary"]:hover {transform:scale(1.12);box-shadow:0 0 30px #22d3ee}
button[kind="primary"]:active {transform:scale(.95)}
@keyframes pulse {0% {box-shadow:0 0 0 0 #16a34a99} 100% {box-shadow:0 0 0 14px #16a34a00}}
/* slider card */
.st-key-hours {background:rgba(20,34,62,.75);border:1px solid #1f4a63;border-radius:20px;padding:14px 26px 18px;box-shadow:0 0 24px -12px #22d3ee}
.st-key-hours [data-baseweb="slider"] > div > div {height:10px;border-radius:10px}
.st-key-hours [role="slider"] {width:24px;height:24px;background:#fff;border:5px solid #22d3ee;box-shadow:0 0 14px #22d3ee;transition:transform .2s}
.st-key-hours [role="slider"]:hover {transform:scale(1.25)}
</style>""", unsafe_allow_html=True)