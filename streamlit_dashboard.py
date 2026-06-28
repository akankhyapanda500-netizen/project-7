import os
import re
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import joblib

# Set page configuration
st.set_page_config(
    page_title="💰 Financial Risk Assessment Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        border-left: 5px solid #d9534f;
    }
    </style>
""", unsafe_allow_html=True)

# Helper function to clean currency columns
def clean_currency(val):
    if pd.isna(val) or val == "" or str(val).strip() == "nan":
        return 0.0
    cleaned = re.sub(r"[₹,\s]", "", str(val))
    return float(cleaned) if cleaned else 0.0

@st.cache_data
def load_data():
    # Load raw data for unscaled values and categories
    raw_df = pd.read_csv("data/financial_data.csv")
    raw_df["outstanding_balance_clean"] = raw_df["outstanding_balance"].apply(clean_currency)
    
    # Load risk scores
    scores_df = pd.read_csv("outputs/account_risk_scores.csv")
    
    # Load model comparisons
    comparison_df = pd.read_csv("outputs/model_comparison_results.csv")
    
    # Merge raw data with risk scores
    merged_df = pd.merge(raw_df, scores_df, on="account_id")
    
    return raw_df, scores_df, comparison_df, merged_df

raw_df, scores_df, comparison_df, merged_df = load_data()

# Load best model to find top risk drivers
@st.cache_resource
def load_best_model():
    if os.path.exists("models/best_model.pkl"):
        return joblib.load("models/best_model.pkl")
    return None

best_model = load_best_model()

# Calculate Risk Summary metrics
overall_default_rate = (merged_df["defaulted"].astype(str).str.strip().str.lower().isin(["yes", "default", "1", "1.0", "true"]).mean()) * 100
best_model_row = comparison_df.loc[comparison_df["ROC-AUC"].idxmax()]
best_model_name = best_model_row["Model"]
best_model_auc = best_model_row["ROC-AUC"]

high_risk_df = merged_df[merged_df["risk_tier"] == "High"]
num_high_risk = len(high_risk_df)
total_exposure_high_risk = high_risk_df["outstanding_balance_clean"].sum()

# Highest risk segment by region & account type
segment_risk = merged_df.groupby(["region", "account_type"])["risk_probability"].mean().reset_index()
highest_segment_row = segment_risk.loc[segment_risk["risk_probability"].idxmax()]
highest_risk_segment_name = f"{highest_segment_row['region']} - {highest_segment_row['account_type']}"

# Get top 3 risk drivers from model
top3_drivers = ["Missed Payment Streak", "Credit Utilization", "Outstanding Balance"] # Fallbacks
if best_model:
    feature_names = [
        "account_type", "loan_purpose", "region", "outstanding_balance", "repayment_amount", 
        "monthly_income", "credit_score", "is_missed_payment", "credit_limit", 
        "debt_to_income_ratio", "credit_utilization", "missed_payment_streak", 
        "volatility_30d", "repayment_consistency"
    ]
    if hasattr(best_model, "coef_"):
        importances = np.abs(best_model.coef_[0])
        indices = np.argsort(importances)[::-1][:3]
        top3_drivers = [feature_names[i].replace("_", " ").title() for i in indices]
    elif hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1][:3]
        top3_drivers = [feature_names[i].replace("_", " ").title() for i in indices]

# SIDEBAR FILTERS
st.sidebar.title("🔍 Filter Portfolio")
selected_account_types = st.sidebar.multiselect(
    "Account Type",
    options=merged_df["account_type"].unique(),
    default=merged_df["account_type"].unique()
)
selected_regions = st.sidebar.multiselect(
    "Region",
    options=merged_df["region"].unique(),
    default=merged_df["region"].unique()
)
selected_tiers = st.sidebar.multiselect(
    "Risk Tier",
    options=["High", "Medium", "Low"],
    default=["High", "Medium", "Low"]
)

# Apply filters
filtered_df = merged_df[
    (merged_df["account_type"].isin(selected_account_types)) &
    (merged_df["region"].isin(selected_regions)) &
    (merged_df["risk_tier"].isin(selected_tiers))
]

# DASHBOARD HEADER
st.title("💰 Financial Risk Assessment Dashboard")
st.markdown("Interactive portfolio risk analysis, performance monitoring, and credit scoring reports.")

# KPI CARDS AT TOP (Using wide layout columns)
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(label="Overall Default Rate", value=f"{overall_default_rate:.2f}%")
with col2:
    st.metric(label="High-Risk Accounts", value=f"{num_high_risk:,}")
with col3:
    st.metric(label="Exposure at Risk (High)", value=f"₹{total_exposure_high_risk:,.2f}")
with col4:
    st.metric(label="Highest-Risk Segment", value=highest_risk_segment_name)

# TABS LAYOUT
tab1, tab2, tab3, tab4 = st.tabs([
    "⚠️ Risk Overview", 
    "📊 Model Performance", 
    "📉 Trend & Volatility", 
    "🔍 Account Risk Lookup"
])

# TAB 1: RISK OVERVIEW
with tab1:
    st.subheader("Portfolio Risk Distribution")
    
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        # Plotly Histogram of Risk Probabilities
        fig_dist = px.histogram(
            filtered_df, 
            x="risk_probability", 
            color="risk_tier",
            color_discrete_map={"High": "#d9534f", "Medium": "#f0ad4e", "Low": "#5cb85c"},
            nbins=30,
            title="Distribution of Account Risk Probabilities",
            labels={"risk_probability": "Risk Probability (0-1)", "count": "Number of Accounts"}
        )
        fig_dist.update_layout(bargap=0.05)
        st.plotly_chart(fig_dist, use_container_width=True)
        
    with col_chart2:
        # Pie chart of risk tiers
        tier_counts = filtered_df["risk_tier"].value_counts().reset_index()
        tier_counts.columns = ["risk_tier", "count"]
        fig_pie = px.pie(
            tier_counts, 
            names="risk_tier", 
            values="count",
            color="risk_tier",
            color_discrete_map={"High": "#d9534f", "Medium": "#f0ad4e", "Low": "#5cb85c"},
            title="Portfolio Composition by Risk Tier"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

# TAB 2: MODEL PERFORMANCE
with tab2:
    st.subheader("Model Performance & Diagnostics")
    
    st.dataframe(comparison_df.style.highlight_max(axis=0, subset=["Precision", "Recall", "F1", "ROC-AUC"], color="#f8d7da"))
    
    st.markdown(f"**Selected Champion Model:** `{best_model_name}` (ROC-AUC: `{best_model_auc:.4f}`)")
    
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        if os.path.exists("outputs/confusion_matrix.png"):
            st.image("outputs/confusion_matrix.png", caption="Confusion Matrix - Test Set", use_container_width=True)
    with col_img2:
        if os.path.exists("outputs/roc_curve.png"):
            st.image("outputs/roc_curve.png", caption="Receiver Operating Characteristic (ROC) Curve", use_container_width=True)
            
    if os.path.exists("outputs/feature_importance.png"):
        st.image("outputs/feature_importance.png", caption="Model Feature Importance", use_container_width=True)

# TAB 3: TREND & VOLATILITY
with tab3:
    st.subheader("Portfolio Volatility and Peak Drawdowns")
    
    if os.path.exists("outputs/portfolio_drawdown_chart.png"):
        st.image("outputs/portfolio_drawdown_chart.png", caption="Portfolio Value Trend & Drawdown Periods (Red Shading)", use_container_width=True)
    if os.path.exists("outputs/rolling_volatility_chart.png"):
        st.image("outputs/rolling_volatility_chart.png", caption="30-Day and 90-Day Rolling Portfolio Volatility", use_container_width=True)

# TAB 4: ACCOUNT RISK LOOKUP
with tab4:
    st.subheader("Account Risk Scoring Database")
    
    # Search input
    search_query = st.text_input("🔍 Search by Account ID (e.g. ACC0001)")
    
    lookup_df = filtered_df[["account_id", "account_type", "region", "outstanding_balance", "credit_score", "risk_probability", "risk_tier"]]
    
    if search_query:
        lookup_df = lookup_df[lookup_df["account_id"].str.contains(search_query, case=False, na=False)]
        
    st.dataframe(lookup_df, use_container_width=True)
    
    # Report Export Button
    st.subheader("📥 Export Risk Summary Report")
    
    summary_report = pd.DataFrame([{
        "Overall Default Rate (%)": f"{overall_default_rate:.2f}%",
        "Champion Model": best_model_name,
        "Champion ROC-AUC": f"{best_model_auc:.4f}",
        "High-Risk Accounts Count": num_high_risk,
        "Total Exposure at High Risk (INR)": f"{total_exposure_high_risk:,.2f}",
        "Highest Risk Segment": highest_risk_segment_name,
        "Top Risk Driver 1": top3_drivers[0],
        "Top Risk Driver 2": top3_drivers[1],
        "Top Risk Driver 3": top3_drivers[2]
    }])
    
    csv_data = summary_report.to_csv(index=False).encode('utf-8')
    
    st.download_button(
        label="Download Risk Summary Report (CSV)",
        data=csv_data,
        file_name="financial_risk_summary_report.csv",
        mime="text/csv"
    )
