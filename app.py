import streamlit as st
import numpy as np
import pandas as pd
import joblib

# 1. Page configuration
st.set_page_config(
    page_title="CareCost AI | Medical Insurance Estimator",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. Custom CSS for a modern healthcare fintech aesthetic
st.markdown("""
<style>
    /* Main background & font polish */
    .stApp {
        background-color: #F8FAFC;
    }
    
    /* Hide default Streamlit top bar decoration & footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {background: transparent !important;}

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F766E 0%, #0D9488 50%, #115E59 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.75rem;
        box-shadow: 0 10px 25px -5px rgba(15, 118, 110, 0.25);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 0.6rem;
        text-transform: uppercase;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        line-height: 1.2;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #CCFBF1;
        margin: 0;
        max-width: 720px;
    }

    /* Section headers inside cards */
    .card-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .card-sub {
        font-size: 0.88rem;
        color: #64748B;
        margin-bottom: 1rem;
    }

    /* Prediction Hero Result Card */
    .result-card {
        background: linear-gradient(145deg, #FFFFFF 0%, #F0FDFA 100%);
        border: 2px solid #14B8A6;
        border-radius: 16px;
        padding: 1.75rem;
        text-align: center;
        box-shadow: 0 10px 20px -5px rgba(20, 184, 166, 0.15);
        margin-bottom: 1rem;
    }
    .result-label {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #0F766E;
        margin-bottom: 0.4rem;
    }
    .result-amount {
        font-size: 2.8rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.1;
        margin: 0.2rem 0;
    }
    .result-monthly {
        font-size: 1rem;
        font-weight: 600;
        color: #0D9488;
        background: #CCFBF1;
        display: inline-block;
        padding: 0.3rem 0.9rem;
        border-radius: 999px;
        margin-top: 0.6rem;
    }

    /* Placeholder card before clicking predict */
    .placeholder-card {
        background: #FFFFFF;
        border: 2px dashed #CBD5E1;
        border-radius: 16px;
        padding: 2.2rem 1.5rem;
        text-align: center;
        color: #64748B;
        margin-bottom: 1rem;
    }

    /* Primary Button Styling */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%);
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.5rem;
        font-weight: 700;
        font-size: 1rem;
        letter-spacing: 0.3px;
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.3);
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #115E59 0%, #0F766E 100%);
        box-shadow: 0 6px 16px rgba(13, 148, 136, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# 3. Load saved artifacts with caching
@st.cache_resource
def load_artifacts():
    model = joblib.load('medical_insurance_cost_prediction.pkl')
    scaler = joblib.load('insurance_scaler.pkl')
    cols = joblib.load('model_columns.pkl')
    return model, scaler, cols

loaded_model, loaded_scaler, feature_cols = load_artifacts()

# Helper function for BMI classification
def get_bmi_status(bmi_val):
    if bmi_val < 18.5:
        return "Underweight", "🔵"
    elif bmi_val < 25.0:
        return "Healthy Weight", "🟢"
    elif bmi_val < 30.0:
        return "Overweight", "🟡"
    else:
        return "Obese Range", "🟠"

# 4. Hero Header
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">AI-Powered Healthcare Analytics</div>
    <div class="hero-title">🏥 CareCost AI: Medical Insurance Cost Predictor</div>
    <p class="hero-subtitle">
        Adjust your demographic and lifestyle profile below to generate an instant, machine-learning estimate of annual and monthly healthcare charges.
    </p>
</div>
""", unsafe_allow_html=True)

# 5. Main Two-Column Dashboard Layout
left_col, right_col = st.columns([1.35, 1], gap="large")

with left_col:
    with st.container(border=True):
        st.markdown('<div class="card-header">👤 Personal & Family Details</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-sub">Enter age, biological sex, dependents, and residential US region.</div>', unsafe_allow_html=True)
        
        c1, c2 = st.columns(2)
        with c1:
            age = st.slider("Age (Years)", 18, 100, 30)
            children = st.slider("Number of Children", 0, 5, 0)
        with c2:
            sex = st.radio("Sex", ["Male", "Female"], index=1, horizontal=True)
            region = st.selectbox("US Region", ["Northeast", "Northwest", "Southeast", "Southwest"])

    with st.container(border=True):
        st.markdown('<div class="card-header">🩺 Health & Lifestyle Factors</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-sub">BMI and smoking status are the strongest predictors of annual medical costs.</div>', unsafe_allow_html=True)
        
        c3, c4 = st.columns(2)
        with c3:
            bmi = st.slider("Body Mass Index (BMI)", 15.0, 60.0, 25.0, 0.1)
            bmi_label, bmi_icon = get_bmi_status(bmi)
            st.caption(f"BMI Category: {bmi_icon} **{bmi_label}**")
        with c4:
            smoker = st.radio("Current Smoker?", ["Yes", "No"], index=1, horizontal=True)
            if smoker == "Yes":
                st.caption("⚠️ Smoking significantly increases predicted premiums.")
            else:
                st.caption("✅ Non-smoker rate applied.")

    predict_clicked = st.button("✨ Calculate Insurance Estimate", type="primary", use_container_width=True)

with right_col:
    # Live Profile Snapshot
    with st.container(border=True):
        st.markdown('<div class="card-header">📋 Selected Profile Summary</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Age", f"{age} yrs")
        m2.metric("BMI", f"{bmi:.1f}")
        m3.metric("Dependents", f"{children}")
        
        st.divider()
        st.markdown(f"**Region:** {region} &nbsp;|&nbsp; **Sex:** {sex} &nbsp;|&nbsp; **Smoker:** {smoker}")

    # Prediction Result Area
    if predict_clicked:
        # Structure raw input into a DataFrame (exact logic preserved)
        input_data = pd.DataFrame(
            [[age, sex.lower(), bmi, children, smoker.lower(), region.lower()]],
            columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region']
        )

        # One-hot encode using pandas
        input_encoded = pd.get_dummies(input_data, columns=['sex', 'smoker', 'region'])

        # Dynamically align input columns with saved training columns
        for col in feature_cols:
            if col not in input_encoded.columns:
                input_encoded[col] = 0

        # Order columns exactly as expected by the model
        input_encoded = input_encoded[feature_cols]

        # Scale continuous features
        input_encoded[['age', 'bmi', 'children']] = loaded_scaler.transform(
            input_encoded[['age', 'bmi', 'children']]
        )

        # Predict
        prediction = loaded_model.predict(input_encoded)[0]
        monthly_cost = prediction / 12

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Estimated Annual Medical Cost</div>
            <div class="result-amount">${prediction:,.2f}</div>
            <div class="result-monthly">≈ ${monthly_cost:,.2f} / month</div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("💡 Key Cost Drivers & Insights", expanded=True):
            if smoker == "Yes":
                st.warning("**High Impact Factor:** Tobacco use is typically the single largest multiplier in medical insurance pricing.")
            if bmi >= 30.0:
                st.info("**BMI Factor:** A BMI of 30.0 or higher is associated with higher expected healthcare utilization.")
            if smoker == "No" and bmi < 30.0:
                st.success("**Favorable Risk Profile:** Non-smoking status and moderate BMI help keep estimated charges lower.")
    else:
        st.markdown("""
        <div class="placeholder-card">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">📊</div>
            <div style="font-weight: 700; color: #334155; font-size: 1.05rem; margin-bottom: 0.3rem;">
                Ready to Estimate Your Costs
            </div>
            <div style="font-size: 0.9rem;">
                Adjust the sliders and options on the left, then click <b>Calculate Insurance Estimate</b> to view your personalized annual and monthly breakdown.
            </div>
        </div>
        """, unsafe_allow_html=True)
