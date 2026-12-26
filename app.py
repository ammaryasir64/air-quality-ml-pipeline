import json, os, time
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from airpulse.data import fetch, POLLUTANTS
from airpulse.predict import forecast
from airpulse.train import MODEL, METRICS

PKT = pd.Timedelta(0)  # time pehle se Pakistan time hai
ORDER = ["Lahore", "Islamabad", "Rawalpindi", "Karachi", "Quetta", "Multan", "Faisalabad", "Peshawar"]
BANDS = [(50, "Good", "#22c55e", "Great day to be outside."),
         (100, "Moderate", "#eab308", "Sensitive people should watch for symptoms."),
         (150, "Unhealthy for sensitive groups", "#f97316", "Children and asthma patients should limit long outdoor activity."),
         (200, "Unhealthy", "#ef4444", "Limit outdoor exertion and consider a mask."),
         (300, "Very unhealthy", "#a855f7", "Stay indoors where possible and keep windows closed."),
         (500, "Hazardous", "#f43f5e", "Avoid going outside.")]
def band(v): return next(b[1:] for b in BANDS if v <= b[0])
def utc_now(): return pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)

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

def loader(slot, text):
    slot.markdown(f"<div class='loader'><div class='ring'></div><div class='wind'>🌬️</div><b>{text}</b></div>",
                  unsafe_allow_html=True)

def card(col, icon, label, value, note, color="#38bdf8"):
    col.markdown(f"<div class='card' style='--c:{color}'><small>{icon} {label}</small><b>{value}</b><small>{note}</small></div>",
                 unsafe_allow_html=True)

def style(fig, height=340):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h"))
    return fig

def secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name)

@st.cache_data(ttl=900, show_spinner=False)
def load_data():
    return fetch(secret("SUPABASE_URL"), secret("SUPABASE_KEY"))

@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL), json.loads(METRICS.read_text())

@st.dialog("✨ Forecast ready")
def summary(city, fc):
    peak = fc.loc[fc.prediction.idxmax()]
    name, color, advice = band(peak.prediction)
    card(st, "📍", f"Highest forecast in {city}", f"{peak.prediction:.0f}", f"{name}, {peak.local:%d %b %H:%M}", color)
    st.info(advice)
    if st.button("See full forecast", type="primary", width="stretch"):
        st.rerun()

@st.dialog("🩺 Health advice")
def health(value):
    name, color, advice = band(value)
    card(st, "😷", "Current AQI", f"{value:.0f}", name, color)
    st.write(advice)

@st.dialog("🧪 Pollutants", width="large")
def pollutants(d, now):
    cols = st.columns(3)
    for i, p in enumerate(POLLUTANTS):
        card(cols[i % 3], "•", p.replace("_", " ").upper(), "—" if pd.isna(now[p]) else f"{now[p]:.1f}", "µg/m³")
    st.plotly_chart(style(px.area(d.tail(168), x="local", y="pm2_5", title="PM2.5, last 7 days")))
    st.plotly_chart(style(px.line(d.tail(168), x="local", y="pm10", title="PM10, last 7 days")))

@st.dialog("🏙️ City comparison", width="large")
def cities(df):
    last = df.dropna(subset=["us_aqi_calc"]).groupby("city").tail(1).sort_values("us_aqi_calc")
    last = last.assign(updated=last.time + PKT)
    st.plotly_chart(style(px.bar(last, x="us_aqi_calc", y="city", orientation="h", color="us_aqi_calc",
                                 color_continuous_scale="Turbo", hover_data=["updated"]), 420))

st.markdown("<div class='hero'><h1>🌬️ AIRPULSE</h1>Predict tomorrow's air quality, hour by hour</div>",
            unsafe_allow_html=True)

slot = st.empty()
loader(slot, "Reading the air...")
try:
    df = load_data()
    ready = MODEL.exists() and METRICS.exists()
    if ready:
        load_model()
except Exception as e:
    slot.empty()
    st.error(f"Data is unavailable: {e}")
    st.stop()
slot.empty()

left, right = st.columns([3, 1], vertical_alignment="bottom")
city = left.selectbox("📍 Select your city", [c for c in ORDER if c in set(df.city)])
clicked = right.button("⚡ Forecast 24 hours", type="primary", width="stretch",
                       help="Click to predict the next 24 hours of AQI")
d = df[df.city == city].assign(local=lambda x: x.time + PKT)
valid = d.dropna(subset=["us_aqi_calc"])
if valid.empty:
    st.warning("No AQI readings for this city.")
    st.stop()
now = valid.iloc[-1]
age = (utc_now() - now.time).total_seconds() / 3600
name, color, advice = band(now.us_aqi_calc)

popup = None
if clicked:
    st.session_state.pop("result", None)
    if not ready:
        st.error("No trained model. Run: python -m airpulse.train")
    elif age > 24:
        st.error("The latest reading is over 24 hours old. Run your fetch script, then try again.")
    else:
        busy = st.empty()
        loader(busy, f"Forecasting {city}...")
        model, metrics = load_model()
        fc = forecast(df, city, model, metrics["columns"])
        fc["local"] = fc.target_time + PKT
        time.sleep(1)  # lets the animation be seen
        busy.empty()
        st.session_state["result"] = (city, fc)
        st.toast(f"Forecast ready for {city}", icon="🎉")
        popup = lambda: summary(city, fc)

saved = st.session_state.get("result")
fc = saved[1] if saved and saved[0] == city else None
st.caption(f"Latest reading: {now.local:%d %b, %H:%M} Pakistan time ({age:.0f} hours ago)")
if age > 6:
    st.warning("This data is out of date.")

a, b, c = st.columns(3)
card(a, "🌫️", "Current AQI", f"{now.us_aqi_calc:.0f}", name, color)
if a.button("Health advice", width="stretch"):
    popup = lambda: health(now.us_aqi_calc)
if fc is None:
    card(b, "🔮", "Predicted AQI", "—", "Press the forecast button")
    card(c, "🏔️", "24-hour peak", "—", "Press the forecast button")
else:
    hour = st.container(key="hours").select_slider("⏱️ Hours ahead", list(range(1, 25)), 1,
                                                   format_func=lambda h: f"+{h} h")
    point, peak = fc.iloc[hour - 1], fc.loc[fc.prediction.idxmax()]
    card(b, "🔮", f"Predicted AQI, +{hour} h", f"{point.prediction:.0f}",
         f"{band(point.prediction)[0]}, {point.local:%H:%M}", band(point.prediction)[1])
    card(c, "🏔️", "24-hour peak", f"{peak.prediction:.0f}", f"at {peak.local:%d %b %H:%M}", band(peak.prediction)[1])

    chart, gauge = st.columns([2, 1])
    past = valid.tail(48)
    fig = go.Figure()
    fig.add_scatter(x=past.local, y=past.us_aqi_calc, name="Actual", line=dict(color="#e2e8f0", width=3))
    fig.add_scatter(x=fc.local, y=fc.prediction, name="Predicted", mode="lines+markers",
                    line=dict(color="#22d3ee", dash="dash"))
    chart.plotly_chart(style(fig.update_layout(title="Actual and predicted AQI")))
    g = go.Figure(go.Indicator(mode="gauge+number", value=float(point.prediction), title={"text": "Forecast gauge"},
        gauge={"axis": {"range": [0, 500]}, "bar": {"color": "white"},
               "steps": [{"range": [lo, x[0]], "color": x[2]} for lo, x in zip([0] + [x[0] for x in BANDS], BANDS)]}))
    gauge.plotly_chart(style(g))
    with st.expander("📋 Hourly prediction table"):
        st.dataframe(pd.DataFrame({"Ahead": "+" + fc.horizon.astype(str) + " h",
                                   "Time": fc.local.dt.strftime("%d %b %H:%M"),
                                   "Predicted AQI": fc.prediction.astype(int)}), hide_index=True)
    ahead = fc[(fc.target_time > utc_now()) & (fc.prediction > 150)]
    if len(ahead):
        st.error(f"⚠️ Unhealthy air expected from {ahead.local.iloc[0]:%d %b, %H:%M}.")

st.subheader("Explore")
p_col, c_col = st.columns(2)
if p_col.button("🧪 Pollutants", width="stretch"):
    popup = lambda: pollutants(d, now)
if c_col.button("🏙️ Cities", width="stretch"):
    popup = lambda: cities(df)
if popup:
    popup()
st.caption("OpenWeather data. Forecasts are estimates, not ground-station measurements.")