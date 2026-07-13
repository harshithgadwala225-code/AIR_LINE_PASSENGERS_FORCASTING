import time

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import DataLoader
from src.forecast import Forecaster
from src.evaluate import Evaluator

# ------------------------------------------------
# Page Configuration
# ------------------------------------------------

st.set_page_config(
    page_title="AeroTrend | Passenger Forecasting AI",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------
# Design Tokens & Global Theme
# Palette: sky glass background, deep navy flight-deck text,
# teal runway accent, gold horizon accent.
# ------------------------------------------------

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --sky-100: #eaf6fb;
        --sky-200: #d7edf7;
        --navy-900: #071a33;
        --navy-800: #0b2545;
        --navy-600: #24405f;
        --teal-500: #12b3a8;
        --teal-600: #0d9488;
        --gold-400: #ffb703;
        --glass: rgba(255, 255, 255, 0.62);
        --glass-border: rgba(255, 255, 255, 0.9);
        --grid-line: #dbeef5;
    }

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp {
        background:
            radial-gradient(circle at 88% 6%, rgba(255,183,3,0.25) 0%, rgba(255,183,3,0) 32%),
            linear-gradient(180deg, var(--sky-100) 0%, var(--sky-200) 55%, #f5fbfd 100%);
    }

    h1, h2, h3, h4 {
        color: var(--navy-900) !important;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        letter-spacing: -0.01em;
    }

    /* ---------- Decorative drifting clouds ---------- */
    .cloud-layer {
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 260px;
        overflow: hidden;
        pointer-events: none;
        z-index: 0;
    }
    .cloud {
        position: absolute;
        background: #ffffff;
        border-radius: 999px;
        opacity: 0.65;
        filter: blur(0.5px);
        animation: drift linear infinite;
    }
    @keyframes drift {
        from { transform: translateX(-10%); }
        to   { transform: translateX(110%); }
    }

    /* ---------- Hero ---------- */
    .hero-wrap {
        position: relative;
        border-radius: 22px;
        padding: 46px 50px 40px 50px;
        margin-bottom: 34px;
        background: linear-gradient(120deg, #0b2545 0%, #123a63 55%, #0d5c56 100%);
        overflow: hidden;
        box-shadow: 0 18px 40px rgba(11, 37, 69, 0.25);
    }
    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        color: #7fe7db;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.78rem;
        letter-spacing: 3px;
        text-transform: uppercase;
        border: 1px solid rgba(127,231,219,0.4);
        padding: 6px 14px;
        border-radius: 999px;
        margin-bottom: 18px;
    }
    .hero-title {
        color: #ffffff !important;
        font-size: 3rem;
        line-height: 1.08;
        margin: 0 0 12px 0;
    }
    .hero-title span { color: var(--gold-400) !important; }
    .hero-sub {
        color: #cfe3f2;
        font-size: 1.08rem;
        max-width: 560px;
        margin: 0;
    }
    .hero-flightline {
        position: absolute;
        right: -30px;
        top: 20px;
        width: 46%;
        opacity: 0.9;
    }
    .runway-tag {
        display: inline-block;
        margin-top: 22px;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.85rem;
        color: #0b2545;
        background: var(--gold-400);
        padding: 8px 16px;
        border-radius: 8px;
        font-weight: 700;
    }

    /* ---------- Glass section headers ---------- */
    .section-eyebrow {
        font-family: 'Space Grotesk', sans-serif;
        color: var(--teal-600);
        letter-spacing: 2px;
        text-transform: uppercase;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 2px;
    }
    .section-sub { color: #4b6079; margin-top: -6px; }

    /* ---------- Metric cards ---------- */
    div[data-testid="stMetric"] {
        background: var(--glass);
        backdrop-filter: blur(10px);
        border: 1px solid var(--glass-border);
        padding: 20px 24px;
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(11, 37, 69, 0.08);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(13, 148, 136, 0.18);
    }
    div[data-testid="stMetric"] label { color: var(--navy-600) !important; font-size: 0.8rem !important; text-transform: uppercase; letter-spacing: 0.6px; }
    div[data-testid="stMetricValue"] { color: var(--navy-900) !important; font-family: 'Space Grotesk', sans-serif; font-weight: 700; }

    /* ---------- Buttons ---------- */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, var(--teal-500) 0%, var(--navy-800) 130%);
        color: white;
        width: 100%;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        letter-spacing: 0.3px;
        box-shadow: 0 8px 18px rgba(13, 148, 136, 0.28);
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 24px rgba(13, 148, 136, 0.4);
    }
    div.stDownloadButton > button:first-child {
        background: #ffffff;
        color: var(--navy-900);
        border: 1.5px solid var(--teal-500);
        border-radius: 10px;
        width: 100%;
        font-weight: 600;
    }
    div.stDownloadButton > button:first-child:hover {
        background: #ecfbf9;
    }

    /* ---------- Tabs ---------- */
    button[data-baseweb="tab"] {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.98rem !important;
        font-weight: 600 !important;
        color: var(--navy-600) !important;
    }
    button[aria-selected="true"] { color: var(--teal-600) !important; }
    div[data-baseweb="tab-highlight"] { background-color: var(--teal-500) !important; }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b2545 0%, #0d3357 100%);
    }
    section[data-testid="stSidebar"] * { color: #dfeefb !important; }
    section[data-testid="stSidebar"] .stSlider label { color: #a9d8f0 !important; }

    /* ---------- Panels ---------- */
    .glass-panel {
        background: var(--glass);
        backdrop-filter: blur(10px);
        border: 1px solid var(--glass-border);
        border-radius: 18px;
        padding: 22px 26px;
        box-shadow: 0 10px 26px rgba(11, 37, 69, 0.08);
    }

    /* ---------- Footer ---------- */
    .runway-footer {
        margin-top: 50px;
        text-align: center;
        color: var(--navy-600);
        font-family: 'Space Grotesk', sans-serif;
        letter-spacing: 1px;
        font-size: 0.85rem;
        padding: 18px 0 6px 0;
        border-top: 1px dashed #b9d7e6;
    }

    /* ---------- Launch-pad: plays while the forecast engine runs ---------- */
    .launch-pad {
        position: relative;
        height: 104px;
        border-radius: 16px;
        margin: 6px 0 22px 0;
        background: linear-gradient(100deg, #0b2545 0%, #123a63 60%, #0d5c56 100%);
        overflow: hidden;
        box-shadow: 0 10px 26px rgba(11, 37, 69, 0.22);
    }
    .runway-track {
        position: absolute;
        left: 0; right: 0; bottom: 20px;
        height: 3px;
        background: repeating-linear-gradient(90deg, rgba(255,183,3,0.75) 0 22px, transparent 22px 42px);
    }
    .launch-caption {
        position: absolute;
        left: 18px; top: 12px;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.7rem;
        letter-spacing: 1.5px;
        color: #a9e8df;
        text-transform: uppercase;
        z-index: 2;
    }
    .jet-launch {
        position: absolute;
        bottom: 16px;
        left: -10%;
        width: 74px; height: 46px;
        animation: takeoff-roll 2.4s cubic-bezier(0.45,0,0.4,1) infinite;
        filter: drop-shadow(0 5px 8px rgba(0,0,0,0.32));
    }
    @keyframes takeoff-roll {
        0%   { left: -10%; bottom: 16px; transform: rotate(-6deg); }
        55%  { left: 52%;  bottom: 16px; transform: rotate(-6deg); }
        80%  { left: 76%;  bottom: 50px; transform: rotate(6deg); }
        100% { left: 108%; bottom: 84px; transform: rotate(14deg); }
    }
    .launch-pad.landed {
        background: linear-gradient(100deg, #0d5c56 0%, #123a63 60%, #0b2545 100%);
    }
    .launch-pad.landed .launch-caption { color: #ffd27a; }
    .jet-launch.parked {
        animation: none;
        left: 42%;
        bottom: 16px;
        transform: rotate(-6deg);
    }
    </style>
""", unsafe_allow_html=True)

JET_SVG = """
<svg viewBox="-35 0 260 135" xmlns="http://www.w3.org/2000/svg" width="100%" height="100%">
  <g stroke="#14213d" stroke-width="7" stroke-linejoin="round" stroke-linecap="round">
    <line x1="4" y1="106" x2="15" y2="100" stroke-width="7"/>
    <line x1="-11" y1="115" x2="-2" y2="110" stroke-width="6"/>
    <line x1="-24" y1="122" x2="-17" y2="119" stroke-width="5"/>
    <path d="M40,97 L17,87 L60,91 Z" fill="#bfe4f0"/>
    <path d="M105,60 L118,18 L129,49 Z" fill="#bfe4f0"/>
    <path d="M20,100 C65,55 150,32 210,45 C175,75 85,108 20,100 Z" fill="#bfe4f0"/>
    <path d="M85,68 L74,4 L121,50 Z" fill="#f4c95d"/>
    <circle cx="204" cy="47" r="5.5" fill="#14213d" stroke="none"/>
  </g>
</svg>
"""

# ------------------------------------------------
# Sidebar
# ------------------------------------------------

with st.sidebar:
    st.markdown("""
        <div style='display: flex; align-items: center; gap: 12px; margin-bottom: 6px;'>
            <span style='font-size: 30px;'>🛰️</span>
            <h2 style='margin: 0; font-size: 21px; color: #ffffff !important;'>AeroTrend AI</h2>
        </div>
        <p style='color:#9fc3dc; font-size:0.82rem; margin-top:0;'>Flight-path forecasting console</p>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ⚙️ Engine Settings")
    future_months = st.slider("Forecast Horizon (Months)", 1, 24, 12)
    st.caption("Sets how many months ahead the network extrapolates the passenger trend.")

    st.markdown("---")
    st.markdown("### 📡 Model Architecture")
    st.info("**Model Type:** Stacked LSTM/RNN\n\n**Sequence Length:** 12 Months\n\n**Optimized For:** Seasonal Passenger Spikes")

# ------------------------------------------------
# Hero
# ------------------------------------------------

st.markdown("""
    <div class="hero-wrap">
        <div class="cloud-layer">
            <div class="cloud" style="width:120px; height:34px; top:20px; left:10%; animation-duration:38s;"></div>
            <div class="cloud" style="width:90px; height:26px; top:60px; left:40%; animation-duration:52s; animation-delay:-10s;"></div>
            <div class="cloud" style="width:150px; height:40px; top:110px; left:65%; animation-duration:46s; animation-delay:-22s;"></div>
        </div>
        <span class="hero-eyebrow">✈ Aviation Intelligence Platform</span>
        <h1 class="hero-title">Ready to forecast<br>the skies <span>ahead?</span></h1>
        <p class="hero-sub">AeroTrend AI charts historical passenger traffic and lets a stacked LSTM/RNN
        chart the runway ahead — fire up the forecasting engine below and watch the flight
        take off, cruise, and land on your prediction.</p>
        <div class="runway-tag">LIVE ROUTE · HYD → FORECAST</div>
    </div>
""", unsafe_allow_html=True)

# ------------------------------------------------
# Data & Core Logic Loading
# ------------------------------------------------

loader = DataLoader("data/airline_passengers.csv")
df = loader.load_data()

# ------------------------------------------------
# Interactive Workspace Tabs
# ------------------------------------------------

tab1, tab2 = st.tabs(["📊 Model Diagnostics", "📈 Exploratory Data Analysis"])

with tab1:
    st.markdown('<p class="section-eyebrow">Flight Recorder</p>', unsafe_allow_html=True)
    st.markdown("### Model Accuracy Metrics")
    st.markdown('<p class="section-sub">Validation loss summaries evaluated against backtested timelines.</p>', unsafe_allow_html=True)

    mae, mse, rmse = Evaluator().evaluate()

    m1, m2, m3 = st.columns(3)
    m1.metric("Mean Absolute Error (MAE)", f"{mae:.2f}")
    m2.metric("Mean Squared Error (MSE)", f"{mse:.2f}")
    m3.metric("Root Mean Squared Error (RMSE)", f"{rmse:.2f}")

with tab2:
    col_a, col_b = st.columns([2, 3])

    with col_a:
        st.markdown('<p class="section-eyebrow">Cargo Manifest</p>', unsafe_allow_html=True)
        st.markdown("### Raw Historical Dataset")
        display_df = df.copy().reset_index()
        display_df["month"] = pd.to_datetime(display_df["month"]).dt.strftime("%b %Y")
        display_df.columns = ["Timeline Month", "Passenger Volume (Thousands)"]

        st.dataframe(display_df, height=380, use_container_width=True)

    with col_b:
        st.markdown('<p class="section-eyebrow">Altitude Trace</p>', unsafe_allow_html=True)
        st.markdown("### Historical Passenger Growth")
        fig = px.line(
            df,
            x=df.index,
            y="passengers",
            labels={"passengers": "Passengers (k)", "index": "Date"},
            template="plotly_white",
            color_discrete_sequence=['#0d9488']
        )
        fig.update_traces(line=dict(width=2.8))
        fig.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            height=380,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=True, gridcolor='#e4f1f6'),
            yaxis=dict(showgrid=True, gridcolor='#e4f1f6')
        )
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------
# Forecasting Section
# ------------------------------------------------

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<p class="section-eyebrow">Flight Plan</p>', unsafe_allow_html=True)
st.markdown("## 🔮 Generate Predictive Projections")
st.markdown('<p class="section-sub">Initialize the RNN computation node to calculate sequential probabilities for upcoming months.</p>', unsafe_allow_html=True)

launch_pad = st.empty()

if st.button("🛫 Run Forecasting Engine"):
    launch_pad.markdown(f"""
        <div class="launch-pad">
            <span class="launch-caption">Takeoff roll · climbing to cruise altitude</span>
            <div class="runway-track"></div>
            <div class="jet-launch">{JET_SVG}</div>
        </div>
    """, unsafe_allow_html=True)

    with st.spinner("Climbing through high-dimensional temporal patterns..."):
        forecaster = Forecaster()
        future = forecaster.forecast(future_months)

        last_date = df.index[-1]
        future_dates = pd.date_range(
            start=last_date + pd.DateOffset(months=1),
            periods=future_months,
            freq="MS"
        )

        forecast_df = pd.DataFrame({
            "Month": future_dates,
            "Predicted Passengers": future.flatten()
        })

        # Let the takeoff animation play through a full cycle so it
        # actually reads as motion, even when the model resolves instantly.
        time.sleep(1.4)

    launch_pad.markdown(f"""
        <div class="launch-pad landed">
            <span class="launch-caption">✅ Cleared for landing · forecast ready</span>
            <div class="runway-track"></div>
            <div class="jet-launch parked">{JET_SVG}</div>
        </div>
    """, unsafe_allow_html=True)

    st.success(f"Flight plan filed — {future_months}-month forward forecast projection generated.")

    res_col1, res_col2 = st.columns([2, 3])

    with res_col1:
        st.markdown("### Forecast Outputs")

        formatted_forecast_df = forecast_df.copy()
        formatted_forecast_df["Month"] = formatted_forecast_df["Month"].dt.strftime("%b %Y")

        st.dataframe(formatted_forecast_df, height=350, use_container_width=True)

        csv = forecast_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Projection Dataset (CSV)",
            data=csv,
            file_name=f"airline_forecast_{future_months}m.csv",
            mime="text/csv"
        )

    with res_col2:
        st.markdown("### Complete Horizon Target Projection")

        fig_combined = go.Figure()

        fig_combined.add_trace(go.Scatter(
            x=df.index, y=df["passengers"],
            name="Verified Historical",
            line=dict(color="#94a3b8", width=2)
        ))

        fig_combined.add_trace(go.Scatter(
            x=forecast_df["Month"], y=forecast_df["Predicted Passengers"],
            name="RNN Predictive Runway",
            line=dict(color="#ffb703", width=3, dash='dash')
        ))

        fig_combined.update_layout(
            template="plotly_white",
            hovermode="x unified",
            height=420,
            margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(showgrid=True, gridcolor='#e4f1f6'),
            yaxis=dict(showgrid=True, gridcolor='#e4f1f6')
        )
        st.plotly_chart(fig_combined, use_container_width=True)

st.markdown('<div class="runway-footer">AEROTREND AI · FLIGHT-PATH FORECASTING · CLEARED FOR LANDING</div>', unsafe_allow_html=True)