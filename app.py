import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Append src folder to path so we can import modules
sys.path.append(os.path.abspath('src'))

try:
    from features import preprocess_single_input, STATUS_MAP, REV_STATUS_MAP
    from predict import predict_startup_outcome
    PIPELINE_READY = True
except ImportError:
    PIPELINE_READY = False

# Set page config for a premium dashboard feel
st.set_page_config(
    page_title="Startup Survival Predictor",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Sleek CSS for Dark Mode/Premium look
st.markdown("""
<style>
    .main-title {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        font-size: 2.8rem;
        background: linear-gradient(90deg, #FF4B4B, #FF8F8F);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #888888;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #1e2130;
        border-radius: 12px;
        padding: 20px;
        border-left: 5px solid #FF4B4B;
        margin-bottom: 1.5rem;
    }
    .badge {
        font-weight: bold;
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 0.9rem;
        display: inline-block;
    }
    .badge-success { background-color: #2e7d32; color: white; }
    .badge-warning { background-color: #f57c00; color: white; }
    .badge-danger { background-color: #c62828; color: white; }
    .badge-info { background-color: #1565c0; color: white; }
</style>
""", unsafe_allow_html=True)

# App Header
st.markdown('<div class="main-title">Startup Survival & Outcome Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered early warning dashboard for investors, founders, and stakeholders.</div>', unsafe_allow_html=True)

# Check if model has been trained
model_path = os.path.join('models', 'xgboost_classifier.joblib')
if not os.path.exists(model_path) or not PIPELINE_READY:
    st.error("⚠️ Prediction pipeline is not ready!")
    st.info("Make sure you have run the training script to export the models first. Run in your terminal: `python src/train.py`")
    st.stop()

# Dropdown options from the dataset counts
DOMAINS = ['Generative AI', 'HealthTech', 'FinTech', 'ClimateTech', 'Robotics', 'Cybersecurity', 'Web3/Crypto', 'SpaceTech', 'Autonomous Vehicles', 'EdTech']
COUNTRIES = ['USA', 'China', 'India', 'UK', 'Israel', 'Germany', 'Canada', 'France', 'Singapore', 'Japan']
STAGES = ['Seed', 'Series A', 'Series B', 'Series C+', 'Pre-IPO', 'Post-IPO']
INVESTORS = ['Tier 3 (Angel/Seed)', 'Tier 2 (Mid-size VC)', 'Corporate VC (e.g. Google Ventures)', 'Tier 1 (e.g. Sequoia, a16z)', 'Bootstrapped']
AI_LEVELS = ['High', 'Medium', 'Low', 'None']

# --- SIDEBAR INPUTS ---
st.sidebar.header("🏢 Startup Identity & Profile")

domain = st.sidebar.selectbox("Industry Domain", DOMAINS)
country = st.sidebar.selectbox("Country of Origin", COUNTRIES)
founding_year = st.sidebar.slider("Founding Year", 2012, 2026, 2021)
funding_stage = st.sidebar.selectbox("Current Funding Stage", STAGES)
investor_tier = st.sidebar.selectbox("Lead Investor Tier", INVESTORS)
ai_adoption = st.sidebar.selectbox("AI Adoption Level", AI_LEVELS)

# --- MAIN PANEL ---
col_left, col_right = st.columns([1, 1.1])

with col_left:
    st.subheader("📊 Operational & Financial Inputs")
    
    st.markdown("##### Financial Metrics")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        total_funding = st.number_input("Total Funding Raised ($ Millions)", min_value=0.0, max_value=8000.0, value=15.0, step=1.0)
        valuation = st.number_input("Current Valuation ($ Millions)", min_value=0.0, max_value=40000.0, value=120.0, step=5.0)
    with col_f2:
        revenue = st.number_input("Annual Recurring Revenue (ARR) ($ Millions)", min_value=0.0, max_value=5000.0, value=12.0, step=1.0)
        burn_rate = st.number_input("Monthly Burn Rate ($ Millions)", min_value=0.0, max_value=200.0, value=0.4, step=0.05)
        
    runway = st.slider("Cash Runway remaining (Months)", min_value=0.0, max_value=72.0, value=30.0, step=0.5)

    st.write("---")
    st.markdown("##### Headcount Dynamics")
    col_h1, col_h2 = st.columns(2)
    with col_h1:
        peak_headcount = st.number_input("Peak Headcount (2023)", min_value=1, max_value=30000, value=60)
    with col_h2:
        layoffs = st.number_input("Layoffs (2024-2025)", min_value=0, max_value=30000, value=0)
        
    current_headcount = st.number_input("Current Headcount (2026)", min_value=0, max_value=30000, value=60)

    # Compile startup dict
    startup_profile = {
        'Domain': domain,
        'Founding_Year': founding_year,
        'Country': country,
        'City': 'Unknown', # Standard placeholder
        'Funding_Stage': funding_stage,
        'Total_Funding_USD_Millions': total_funding,
        'Valuation_USD_Millions': valuation,
        'Revenue_ARR_Millions': revenue,
        'Monthly_Burn_Rate_Millions': burn_rate,
        'Runway_Months_2024': runway,
        'Peak_Headcount_2023': peak_headcount,
        'Layoffs_2024_2025': layoffs,
        'Current_Headcount_2026': current_headcount,
        'Investor_Tier': investor_tier,
        'AI_Adoption_Level': ai_adoption
    }

# Run Prediction
try:
    predicted_status, probs = predict_startup_outcome(startup_profile, 'models')
except Exception as e:
    st.error(f"Error during prediction: {e}")
    st.stop()

# --- RIGHT PANEL (DASHBOARD OUTPUT) ---
with col_right:
    st.subheader("🔮 Predictive Analytics & Verdict")
    
    # Verdict Card
    badge_style = "badge-info"
    verdict_desc = ""
    
    if predicted_status == "Independent":
        badge_style = "badge-success"
        verdict_desc = "This startup exhibits strong, sustainable metrics, solid ARR-to-funding ratios, and is likely to remain actively operating or bootstrap to success."
    elif predicted_status == "IPO":
        badge_style = "badge-success"
        verdict_desc = "Excellent metrics! This company matches the high-growth profiles of successful IPO candidates in terms of ARR scaling and investor backing."
    elif predicted_status == "Acquired":
        badge_style = "badge-info"
        verdict_desc = "This startup has a highly premium profile that aligns with strategic acquisitions by larger companies."
    elif predicted_status == "Acquired (Fire Sale)":
        badge_style = "badge-warning"
        verdict_desc = "⚠️ Warning: The combination of cash burn and headcount drop suggests a distressed transaction or fire sale acquisition in the near future."
    elif predicted_status == "Closed":
        badge_style = "badge-danger"
        verdict_desc = "🚨 Critical: Severe financial distress, negative headcount trends, and short cash runway indicate a high risk of shutdown or bankruptcy."

    st.markdown(f"""
    <div class="metric-card">
        <h4>VERDICT</h4>
        <span class="badge {badge_style}" style="font-size: 1.3rem; padding: 10px 20px;">{predicted_status}</span>
        <p style="margin-top: 15px; color: #e0e0e0; font-size: 1.05rem;">{verdict_desc}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 1. Probability Chart
    st.markdown("##### Outcome Probability Distribution")
    
    # Convert probabilities to numerical floats for sorting/displaying
    names = list(probs.keys())
    values = [float(val.replace('%', '')) for val in probs.values()]
    
    fig = go.Figure(go.Bar(
        x=values,
        y=names,
        orientation='h',
        marker=dict(
            color=values,
            colorscale='Viridis',
            line=dict(color='rgba(255, 255, 255, 0.5)', width=1)
        ),
    ))
    
    fig.update_layout(
        xaxis_title="Probability (%)",
        yaxis_title="Potential Outcome",
        margin=dict(l=20, r=20, t=10, b=10),
        height=260,
        template="plotly_dark",
        xaxis=dict(range=[0, 100])
    )
    st.plotly_chart(fig, use_container_width=True)

    # 2. Risk Indicators
    st.markdown("##### 🚨 Diagnostic Flags")
    
    # Calculate ratios inline for diagnostics
    headcount_drop = (peak_headcount - current_headcount) / (peak_headcount + 1e-5)
    burn_to_funding = burn_rate / (total_funding + 1e-5)
    
    warnings = 0
    if runway < 3.0:
        st.warning(f"🔴 **Critical Runway**: Cash runway is only {runway} months. Extreme danger of immediate shutdown.")
        warnings += 1
    elif runway < 12.0:
        st.info(f"🟡 **Short Runway**: Cash runway is {runway} months. Needs to raise capital soon.")
        warnings += 1
        
    if headcount_drop > 0.30:
        st.warning(f"🔴 **Significant Downsizing**: Headcount dropped by {headcount_drop*100:.1f}% from peak. High risk of operational instability.")
        warnings += 1
        
    if burn_to_funding > 0.15:
        st.info(f"🟡 **Aggressive Burn**: Monthly burn rate is {burn_to_funding*100:.1f}% of total funding raised. High capital depletion rate.")
        warnings += 1
        
    if warnings == 0:
        st.success("🟢 **Operational Health**: No diagnostic warning flags triggered. Metrics look stable!")
