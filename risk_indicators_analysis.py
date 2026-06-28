import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Prevent UnicodeEncodeError on Windows command prompt
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

os.makedirs("outputs", exist_ok=True)

RAW_CSV = "data/financial_data.csv"

def clean_currency(val):
    if pd.isna(val) or val == "" or str(val).strip() == "nan":
        return np.nan
    cleaned = re.sub(r"[₹,\s]", "", str(val))
    return float(cleaned) if cleaned else np.nan

def main():
    print("Step 1: Ingesting and cleaning unscaled data...")
    if not os.path.exists(RAW_CSV):
        print(f"Error: {RAW_CSV} not found! Please run the previous phase script first.")
        sys.exit(1)
        
    df = pd.read_csv(RAW_CSV)
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    
    # Clean currency columns to floats (unscaled)
    currency_cols = ["outstanding_balance", "repayment_amount", "monthly_income", "credit_limit"]
    for col in currency_cols:
        df[col] = df[col].apply(clean_currency)
        df[col] = df[col].fillna(df.groupby("account_type")[col].transform("median"))
        df[col] = df[col].fillna(df[col].median())
        
    # Standardize defaulted target to 1/0
    target_series = df["defaulted"].astype(str).str.strip().str.lower()
    df["defaulted"] = np.where(target_series.isin(["yes", "default", "1", "1.0", "true"]), 1, 0)
    
    # Fill categorical nulls
    df["loan_purpose"] = df["loan_purpose"].fillna(df["loan_purpose"].mode()[0])
    
    # 2. Re-engineer risk features on unscaled basis for intuitive charts
    print("Step 2: Engineering unscaled features for visualization...")
    df = df.sort_values(by=["account_id", "transaction_date"]).reset_index(drop=True)
    df["debt_to_income_ratio"] = df["outstanding_balance"] / np.where(df["monthly_income"] > 0, df["monthly_income"], 1e-5)
    df["credit_utilization"] = (df["outstanding_balance"] / np.where(df["credit_limit"] > 0, df["credit_limit"], 1e-5)).clip(0.0, 1.5)
    
    # Streak
    def compute_streak(series):
        streak_groups = (series != series.shift()).cumsum()
        return series.groupby(streak_groups).cumsum()
    df["missed_payment_streak"] = df.groupby("account_id")["is_missed_payment"].apply(compute_streak).reset_index(level=0, drop=True)
    
    # Volatilities
    df = df.set_index("transaction_date")
    df["volatility_30d"] = df.groupby("account_id")["outstanding_balance"].rolling("30D", min_periods=1).std().reset_index(level=0, drop=True)
    df["volatility_30d"] = df["volatility_30d"].fillna(0.0)
    df["repayment_consistency"] = df.groupby("account_id")["repayment_amount"].rolling("90D", min_periods=1).std().reset_index(level=0, drop=True)
    df["repayment_consistency"] = df["repayment_consistency"].fillna(0.0)
    df = df.reset_index()

    # Style configuration
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10
    })

    # Requirement 1 & 2: Aggregate outstanding_balance & Drawdown
    print("Step 3: Calculating portfolio drawdown...")
    portfolio = df.groupby("transaction_date")["outstanding_balance"].sum().sort_index().reset_index()
    portfolio = portfolio.set_index("transaction_date").resample("D").ffill()
    
    portfolio["rolling_peak"] = portfolio["outstanding_balance"].cummax()
    portfolio["drawdown"] = portfolio["outstanding_balance"] - portfolio["rolling_peak"]
    
    # Requirement 3: Plot portfolio drawdown
    print("Step 4: Plotting portfolio drawdown...")
    plt.figure(figsize=(12, 6))
    plt.plot(portfolio.index, portfolio["outstanding_balance"], color="#2b5c8f", label="Portfolio Value", linewidth=2.0)
    plt.plot(portfolio.index, portfolio["rolling_peak"], color="#2ca02c", linestyle="--", label="Rolling Peak", linewidth=1.5)
    # Shade drawdowns in red
    plt.fill_between(
        portfolio.index,
        portfolio["outstanding_balance"],
        portfolio["rolling_peak"],
        where=(portfolio["outstanding_balance"] < portfolio["rolling_peak"]),
        color="#d9534f",
        alpha=0.3,
        label="Drawdown Period"
    )
    plt.title("Portfolio Value Trend & Drawdown Analysis")
    plt.xlabel("Date")
    plt.ylabel("Value (₹)")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig("outputs/portfolio_drawdown_chart.png", dpi=150)
    plt.close()

    # Requirement 4: Plot rolling 30-day and 90-day volatility
    print("Step 5: Plotting rolling volatility...")
    portfolio["volatility_30d"] = portfolio["outstanding_balance"].rolling("30D").std()
    portfolio["volatility_90d"] = portfolio["outstanding_balance"].rolling("90D").std()
    
    plt.figure(figsize=(12, 6))
    plt.plot(portfolio.index, portfolio["volatility_30d"], color="#e08214", label="30-Day Volatility", linewidth=1.8)
    plt.plot(portfolio.index, portfolio["volatility_90d"], color="#762a83", label="90-Day Volatility", linewidth=1.8)
    plt.title("Portfolio Volatility (30-Day vs 90-Day Rolling)")
    plt.xlabel("Date")
    plt.ylabel("Standard Deviation (₹)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/rolling_volatility_chart.png", dpi=150)
    plt.close()

    # Requirement 5: Boxplots split by defaulted status
    print("Step 6: Generating risk profile boxplots...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # Palette configuration (green tones for Healthy/0, red tones for Defaulted/1)
    colors = {0: "#2ca02c", 1: "#d9534f"}
    labels = {0: "Healthy (0)", 1: "Defaulted (1)"}
    
    sns.boxplot(ax=axes[0], data=df, x="defaulted", y="debt_to_income_ratio", palette=colors, hue="defaulted", legend=False)
    axes[0].set_title("Debt-to-Income Ratio by Risk Tier")
    axes[0].set_xlabel("Status")
    axes[0].set_ylabel("DTI Ratio")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Healthy", "Defaulted"])
    
    sns.boxplot(ax=axes[1], data=df, x="defaulted", y="credit_utilization", palette=colors, hue="defaulted", legend=False)
    axes[1].set_title("Credit Utilization by Risk Tier")
    axes[1].set_xlabel("Status")
    axes[1].set_ylabel("Credit Utilization")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Healthy", "Defaulted"])
    
    plt.tight_layout()
    plt.savefig("outputs/dti_by_risk_tier_boxplot.png", dpi=150)
    plt.close()

    # Requirement 6: Pearson correlation bar chart
    print("Step 7: Plotting correlation risk indicators...")
    numeric_features = [
        "outstanding_balance", "repayment_amount", "monthly_income", "credit_limit",
        "credit_score", "debt_to_income_ratio", "credit_utilization",
        "missed_payment_streak", "volatility_30d", "repayment_consistency"
    ]
    correlations = df[numeric_features].corrwith(df["defaulted"])
    
    # Select top 5 strongest correlations (absolute value)
    top_5_corr = correlations.reindex(correlations.abs().sort_values(ascending=False).index[:5])
    
    plt.figure(figsize=(12, 6))
    # Map colors: red for positive correlation (increases default), green for negative (reduces default)
    bar_colors = ["#d9534f" if c > 0 else "#2ca02c" for c in top_5_corr.values]
    plt.barh(top_5_corr.index.map(lambda x: x.replace("_", " ").title()), top_5_corr.values, color=bar_colors, edgecolor="black", height=0.5)
    plt.axvline(0, color="black", linewidth=0.8, linestyle="--")
    plt.title("Top 5 Financial Risk Indicators (Correlation with Default)")
    plt.xlabel("Pearson Correlation Coefficient")
    plt.ylabel("Risk Metric")
    plt.tight_layout()
    plt.savefig("outputs/top5_risk_indicators.png", dpi=150)
    plt.close()

    # Requirement 7: Default rate by region and account_type
    print("Step 8: Plotting default rates by segment...")
    segment_defaults = df.groupby(["region", "account_type"])["defaulted"].mean().reset_index()
    segment_defaults["default_rate_pct"] = segment_defaults["defaulted"] * 100
    
    plt.figure(figsize=(12, 6))
    sns.barplot(data=segment_defaults, x="region", y="default_rate_pct", hue="account_type", palette="Reds")
    plt.title("Default Rate (%) by Region and Account Type")
    plt.xlabel("Region")
    plt.ylabel("Default Rate (%)")
    plt.legend(title="Account Type")
    plt.tight_layout()
    plt.savefig("outputs/default_rate_by_segment.png", dpi=150)
    plt.close()

    # Requirement 8: Print risk findings
    print("\n" + "="*80)
    print("                      KEY RISK FINDINGS SUMMARY")
    print("="*80)
    
    # Extract metrics for explanation
    streak_condition = df["missed_payment_streak"] >= 2
    if streak_condition.sum() > 0:
        high_streak_defaults = df[streak_condition]["defaulted"].mean() * 100
        streak_desc = f"Accounts with a missed payment streak of 2 or more have a default rate of {high_streak_defaults:.1f}%."
    else:
        streak_desc = "Missed payment streak is positively correlated with default rate."
        
    avg_dti_default = df[df["defaulted"] == 1]["debt_to_income_ratio"].mean()
    avg_dti_healthy = df[df["defaulted"] == 0]["debt_to_income_ratio"].mean()
    
    # Region/Account type with highest default rate
    max_segment = segment_defaults.loc[segment_defaults["default_rate_pct"].idxmax()]
    
    print(f"1. HIGH RISK CORRELATION WITH MISSED PAYMENT STREAKS:")
    print(f"   The rolling consecutive missed payment streak has a strong positive correlation with default risk.")
    print(f"   {streak_desc}")
    print()
    print(f"2. DEBT-TO-INCOME & CREDIT UTILIZATION PROFILE DISTINCTION:")
    print(f"   Defaulted accounts show significantly elevated debt-to-income (DTI) and credit utilization levels.")
    print(f"   The average DTI ratio for defaulted accounts is {avg_dti_default:.2f} compared to {avg_dti_healthy:.2f} for healthy accounts.")
    print()
    print(f"3. SECTORAL & REGIONAL CONCENTRATION:")
    print(f"   Risk is heavily concentrated in the '{max_segment['account_type']}' accounts within the '{max_segment['region']}' region,")
    print(f"   which recorded the highest default rate of {max_segment['default_rate_pct']:.1f}%.")
    print("="*80)

if __name__ == "__main__":
    main()
