import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# 1. Page Configuration MUST be the first Streamlit command
st.set_page_config(
    page_title="CRM Intelligence Dashboard", 
    page_icon="🌌", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS for Premium Design
custom_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main Background Gradient */
    .stApp {
        background: radial-gradient(circle at top left, #1e1b4b, #0f172a, #000000);
        color: #e2e8f0;
    }
    
    /* Header styling */
    h1, h2, h3 {
        background: -webkit-linear-gradient(45deg, #a855f7, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    
    /* Glassmorphism Cards */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        border: 1px solid rgba(168, 85, 247, 0.4);
    }
    
    /* Custom Button */
    div[data-testid="stButton"] > button {
        background: linear-gradient(90deg, #8b5cf6, #3b82f6);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s;
        width: 100%;
    }
    div[data-testid="stButton"] > button:hover {
        background: linear-gradient(90deg, #7c3aed, #2563eb);
        box-shadow: 0 0 15px rgba(59, 130, 246, 0.5);
        border: none;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.8) !important;
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# 3. Configure Matplotlib for Dark Theme
plt.style.use('dark_background')
plt.rcParams.update({
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "axes.edgecolor": "#475569",
    "text.color": "#e2e8f0",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
})

# 4. Load Models
@st.cache_resource
def load_models():
    preprocessor = joblib.load('models/preprocessor.joblib')
    conversion_model = joblib.load('models/conversion_model.joblib')
    sales_model = joblib.load('models/sales_model.joblib')
    return preprocessor, conversion_model, sales_model

try:
    preprocessor, conversion_model, sales_model = load_models()
    models_loaded = True
except Exception as e:
    st.error(f"Error loading models: {e}. Please ensure you have run the training script.")
    models_loaded = False

if models_loaded:
    st.markdown("<h1>🌌 NexaCRM Intelligence Engine</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8; font-size: 1.1rem; margin-bottom: 2rem;'>Predictive analytics powered by advanced machine learning models.</p>", unsafe_allow_html=True)

    # Tabs for organization
    tab1, tab2 = st.tabs(["🎯 Live Prediction", "📊 Model Insights"])

    # --- SIDEBAR INPUTS ---
    with st.sidebar:
        st.markdown("<h3>👤 Lead Profile</h3>", unsafe_allow_html=True)
        age = st.slider("Age", 18, 100, 35)
        income = st.number_input("Annual Income ($)", 20000, 500000, 75000, step=5000)
        location = st.selectbox("Geographic Location", ['Urban', 'Suburban', 'Rural'])
        
        st.markdown("<br><h3>🔗 Engagement History</h3>", unsafe_allow_html=True)
        lead_source = st.selectbox("Acquisition Channel", ['Organic Search', 'Paid Ads', 'Referrals', 'Social Media', 'Cold Call'])
        website_visits = st.slider("Website Visits", 0, 100, 12)
        email_opens = st.slider("Email Opens", 0, 50, 4)
        calls_made = st.slider("Sales Calls Made", 0, 20, 1)

        predict_btn = st.button("Generate Insights ✨")

    # Construct input dataframe
    input_data = pd.DataFrame({
        'Age': [age],
        'Income': [income],
        'Location': [location],
        'LeadSource': [lead_source],
        'WebsiteVisits': [website_visits],
        'EmailOpens': [email_opens],
        'CallsMade': [calls_made],
        'DealSize': [0] # Dummy value
    })

    # --- TAB 1: PREDICTION ---
    with tab1:
        if predict_btn:
            with st.spinner("Running inference engine..."):
                # Preprocess
                processed_data = preprocessor.transform(input_data)
                cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
                cat_feature_names = cat_encoder.get_feature_names_out(['Location', 'LeadSource'])
                feature_names = ['Age', 'Income', 'WebsiteVisits', 'EmailOpens', 'CallsMade', 'DealSize'] + list(cat_feature_names)
                processed_df = pd.DataFrame(processed_data, columns=feature_names)
                
                # Drop DealSize for Classification
                X_class = processed_df.drop(['DealSize'], axis=1)

                # Predict
                prob = conversion_model.predict_proba(X_class)[0][1]
                pred = conversion_model.predict(X_class)[0]

                # Top-level metrics
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    status = "High Intent" if pred == 1 else "Low Intent"
                    color = "normal" if pred == 1 else "inverse"
                    st.metric(label="Lead Classification", value=status, delta=f"{prob*100:.1f}% Win Prob", delta_color=color)
                
                with col2:
                    if pred == 1:
                        expected_value = sales_model.predict(X_class)[0]
                        st.metric(label="Expected Deal Value", value=f"${expected_value:,.0f}", delta="Predicted Revenue")
                    else:
                        st.metric(label="Expected Deal Value", value="N/A", delta="Lead unlikely to convert", delta_color="off")
                
                with col3:
                    score_tier = "Tier 1 (Hot)" if prob > 0.8 else "Tier 2 (Warm)" if prob > 0.4 else "Tier 3 (Cold)"
                    st.metric(label="Lead Priority", value=score_tier, delta="Based on behavior")

                st.markdown("<br><h3>🧠 Explainable AI (SHAP)</h3>", unsafe_allow_html=True)
                st.markdown("<p style='color: #94a3b8;'>Visualizing the driving forces behind this specific prediction. Red bars push the probability higher, blue bars push it lower.</p>", unsafe_allow_html=True)
                
                # SHAP Analysis
                explainer = shap.TreeExplainer(conversion_model)
                shap_values = explainer.shap_values(X_class)
                
                if isinstance(shap_values, list):
                    shap_values_class1 = shap_values[1]
                elif len(shap_values.shape) == 3:
                    shap_values_class1 = shap_values[:,:,1]
                else:
                    shap_values_class1 = shap_values
                    
                fig, ax = plt.subplots(figsize=(12, 6))
                shap.plots.waterfall(shap.Explanation(
                    values=shap_values_class1[0], 
                    base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value, 
                    data=X_class.iloc[0], 
                    feature_names=X_class.columns
                ), show=False)
                
                st.pyplot(fig, transparent=True)
        else:
            # Welcome State
            st.info("👈 Adjust the lead parameters in the sidebar and click **Generate Insights** to see the magic.")
            
            # Show a placeholder graphic using standard st components
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Global Conversion Rate", "63.5%", "+2.1% this week")
            with col2:
                st.metric("Avg Deal Size", "$7,842", "+$420 this month")
            with col3:
                st.metric("Active Leads", "2,401", "142 require attention")

    # --- TAB 2: MODEL INSIGHTS ---
    with tab2:
        st.markdown("<h3>⚙️ System Architecture</h3>", unsafe_allow_html=True)
        st.write("The CRM Intelligence Engine relies on an ensemble of optimized Scikit-Learn models trained on 10,000 historical interactions.")
        
        st.markdown("""
        * **Lead Conversion:** `RandomForestClassifier` optimized for ROC-AUC score.
        * **Sales Forecasting:** `RandomForestRegressor` for Deal Size prediction.
        * **Explainability:** Utilizing `SHAP` (SHapley Additive exPlanations) for model transparency and trust.
        """)
