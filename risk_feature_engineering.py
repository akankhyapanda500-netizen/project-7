import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Prevent UnicodeEncodeError on Windows command prompt
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Ensure directories exist
os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

RAW_CSV = "data/financial_data.csv"
PROCESSED_CSV = "data/processed_financial_data.csv"

def setup_data_directory():
    """Sets up the data directory and creates the dataset with Phase 2 requirements if missing."""
    print("Step 1: Setting up data directory...")
    # If the file exists in the root but not in data/, move/copy it
    if not os.path.exists(RAW_CSV) and os.path.exists("financial_data.csv"):
        print("Moving existing financial_data.csv to data/ directory...")
        df = pd.read_csv("financial_data.csv")
        # Add credit_limit if not present
        if "credit_limit" not in df.columns:
            np.random.seed(42)
            # Create a credit limit based on monthly income or credit score
            # First clean any currency columns to compute realistic credit limits
            def clean_currency(val):
                if pd.isna(val) or val == "" or str(val).strip() == "nan":
                    return np.nan
                cleaned = re.sub(r"[₹,\s]", "", str(val))
                return float(cleaned) if cleaned else np.nan
            
            incomes = df["monthly_income"].apply(clean_currency).fillna(60000)
            df["credit_limit"] = (incomes * np.random.uniform(3, 10, size=len(df))).round(-3)
            # Format credit_limit as currency string
            df["credit_limit"] = df["credit_limit"].apply(lambda x: f"₹{int(x):,}")
            
            # Map defaulted to Yes/No strings to satisfy defaulted parsing requirement
            df["defaulted"] = df["defaulted"].map({1: "Default", 0: "Healthy"})
            
        df.to_csv(RAW_CSV, index=False)
        print("Data directory setup complete.")
    elif not os.path.exists(RAW_CSV):
        # Generate complete mock dataset with all columns
        print("Generating a new raw mock dataset with Phase 2 columns...")
        np.random.seed(42)
        n_samples = 1000
        
        account_ids = [f"ACC{i:04d}" for i in range(1, n_samples + 1)]
        account_types = np.random.choice(["Savings", "Current", "Salary"], size=n_samples)
        loan_purposes = np.random.choice(["Home Loan", "Auto Loan", "Personal Loan", "Education Loan", "None"], size=n_samples)
        regions = np.random.choice(["North", "South", "East", "West", "Central"], size=n_samples)
        
        # Multiple transactions per account to allow rolling features
        repeated_accounts = np.repeat(account_ids, 5)  # 5 records per account
        n_total = len(repeated_accounts)
        
        # Transaction dates over time
        dates = []
        for acc in account_ids:
            start_date = pd.to_datetime("2025-01-01")
            acc_dates = [start_date + pd.Timedelta(days=int(i*20 + np.random.randint(-5, 5))) for i in range(5)]
            dates.extend(acc_dates)
            
        credit_scores = np.repeat(np.random.randint(300, 850, size=n_samples), 5)
        
        # Base default flag (Yes / No string representation)
        default_probs = 1 / (1 + np.exp((credit_scores - 580) / 50))
        defaulted_flags = np.random.binomial(1, default_probs)
        defaulted = np.where(defaulted_flags == 1, "Default", "Healthy")
        
        is_missed_payment = np.random.binomial(1, 0.6 * defaulted_flags + 0.1)
        
        base_incomes = np.repeat(np.random.normal(60000, 20000, size=n_samples).clip(15000, 250000), 5)
        outstanding_balances = np.random.normal(120000, 80000, size=n_total).clip(0, 500000)
        repayment_amounts = outstanding_balances * np.random.uniform(0.05, 0.2, size=n_total)
        credit_limits = base_incomes * np.random.uniform(3, 8, size=n_total)
        
        # Formatting helper
        def format_rupee(val):
            return f"₹{int(val):,}" if not pd.isna(val) else ""

        df = pd.DataFrame({
            "account_id": repeated_accounts,
            "account_type": np.repeat(account_types, 5),
            "loan_purpose": np.repeat(loan_purposes, 5),
            "region": np.repeat(regions, 5),
            "transaction_date": [str(d.date()) for d in dates],
            "outstanding_balance": [format_rupee(x) for x in outstanding_balances],
            "repayment_amount": [format_rupee(x) for x in repayment_amounts],
            "monthly_income": [format_rupee(x) for x in base_incomes],
            "credit_limit": [format_rupee(x) for x in credit_limits],
            "credit_score": credit_scores,
            "is_missed_payment": is_missed_payment,
            "defaulted": defaulted
        })
        
        # Inject some null values for cleaning demonstration
        for col in ["monthly_income", "outstanding_balance", "loan_purpose"]:
            null_indices = np.random.choice(n_total, size=20, replace=False)
            df.loc[null_indices, col] = np.nan
            
        df.to_csv(RAW_CSV, index=False)
        print(f"Mock data created and saved to {RAW_CSV}\n")


def handle_nulls(df):
    """Handles missing values in numeric and categorical columns."""
    print("Executing handle_nulls()...")
    df = df.copy()
    
    # First clean any currency columns if they are strings
    currency_cols = ["outstanding_balance", "repayment_amount", "monthly_income", "credit_limit"]
    for col in currency_cols:
        if col in df.columns:
            # Convert to string and clean, then explicitly convert to float
            df[col] = df[col].apply(
                lambda val: float(re.sub(r"[₹,\s]", "", str(val))) if pd.notna(val) and str(val).strip() not in ["", "nan", "None", "<NA>"] else np.nan
            )
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    # Numeric columns null handling (median grouped by account_type)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            # Grouped median
            grouped_medians = df.groupby("account_type")[col].transform("median")
            df[col] = df[col].fillna(grouped_medians)
            # Fill any remaining overall if a whole group is null
            df[col] = df[col].fillna(df[col].median())
            print(f"  Filled {null_count} nulls in numeric column '{col}' with grouped median.")
            
    # Categorical columns null handling (mode)
    # Explicitly include 'object' and 'category' and exclude numeric
    categorical_cols = df.select_dtypes(include=[object, 'category']).columns.tolist()
    # Remove account_id and transaction_date from standard mode filling
    for col in ["account_id", "transaction_date"]:
        if col in categorical_cols:
            categorical_cols.remove(col)
            
    for col in categorical_cols:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"  Filled {null_count} nulls in categorical column '{col}' with mode: '{mode_val}'.")
            
    return df


def encode_categoricals(df):
    """Encodes categorical columns and standardizes target variable."""
    print("Executing encode_categoricals()...")
    df = df.copy()
    
    # Label encode features
    le = LabelEncoder()
    for col in ["account_type", "loan_purpose", "region"]:
        df[col] = le.fit_transform(df[col].astype(str))
        print(f"  Label encoded '{col}'. Classes: {le.classes_}")
        
    # Standardize defaulted target to 1/0
    if "defaulted" in df.columns:
        # Standardize strings to lowercase stripped comparison
        target_series = df["defaulted"].astype(str).str.strip().str.lower()
        df["defaulted"] = np.where(target_series.isin(["yes", "default", "1", "1.0", "true"]), 1, 0)
        print("  Encoded target variable 'defaulted' to 1 (Default) and 0 (Healthy).")
        
    return df


def engineer_risk_features(df):
    """Engineers risk and behavior features using groupby and rolling windows."""
    print("Executing engineer_risk_features()...")
    df = df.copy()
    
    # Sort dataframe by account_id and date ascending
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    df = df.sort_values(by=["account_id", "transaction_date"]).reset_index(drop=True)
    
    # 1. Debt to Income Ratio (safe-divide)
    df["debt_to_income_ratio"] = df["outstanding_balance"] / np.where(df["monthly_income"] > 0, df["monthly_income"], 1e-5)
    print("  Engineered 'debt_to_income_ratio'.")
    
    # 2. Credit Utilization (safe-divide, clipped at 0-1.5)
    df["credit_utilization"] = (df["outstanding_balance"] / np.where(df["credit_limit"] > 0, df["credit_limit"], 1e-5)).clip(0.0, 1.5)
    print("  Engineered 'credit_utilization'.")
    
    # Temporarily set transaction_date as index for rolling windows
    df = df.set_index("transaction_date")
    
    # 3. Missed payment streak: Consecutive is_missed_payment == 1
    # We can group by account_id and use a cumulative sum on changes
    def compute_streak(series):
        # Identify streak segments (whenever the missed payment status changes)
        streak_groups = (series != series.shift()).cumsum()
        # Cumsum the missed payments within each group (resets to 0 on 0s)
        return series.groupby(streak_groups).cumsum()

    df["missed_payment_streak"] = df.groupby("account_id")["is_missed_payment"].apply(compute_streak).reset_index(level=0, drop=True)
    print("  Engineered 'missed_payment_streak'.")
    
    # 4. Volatility 30d: rolling 30-day standard deviation of outstanding_balance
    df["volatility_30d"] = df.groupby("account_id")["outstanding_balance"].rolling("30D", min_periods=1).std().reset_index(level=0, drop=True)
    df["volatility_30d"] = df["volatility_30d"].fillna(0.0)
    print("  Engineered 'volatility_30d'.")
    
    # 5. Repayment consistency: rolling 90-day standard deviation of repayment_amount
    df["repayment_consistency"] = df.groupby("account_id")["repayment_amount"].rolling("90D", min_periods=1).std().reset_index(level=0, drop=True)
    df["repayment_consistency"] = df["repayment_consistency"].fillna(0.0)
    print("  Engineered 'repayment_consistency'.")
    
    # Reset index to bring transaction_date back as a column
    df = df.reset_index()
    return df


def scale_features(df, feature_cols):
    """Applies StandardScaler to numerical feature columns."""
    print("Executing scale_features()...")
    df = df.copy()
    
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    print(f"  Scaled numerical features: {feature_cols}")
    
    return df


def main():
    # 1. Setup raw data
    setup_data_directory()
    
    # 2. Ingest
    print("Ingesting raw data...")
    df = pd.read_csv(RAW_CSV)
    
    # 3. Clean and process
    df = handle_nulls(df)
    df = encode_categoricals(df)
    df = engineer_risk_features(df)
    
    # Define features to scale
    features_to_scale = [
        "outstanding_balance", "repayment_amount", "monthly_income", "credit_limit",
        "credit_score", "debt_to_income_ratio", "credit_utilization",
        "missed_payment_streak", "volatility_30d", "repayment_consistency"
    ]
    
    # 4. Scale features
    df = scale_features(df, features_to_scale)
    
    # 5. Plot Heatmap of all engineered risk features against defaulted
    print("Generating risk feature correlation heatmap...")
    engineered_cols = [
        "debt_to_income_ratio", "credit_utilization", "missed_payment_streak",
        "volatility_30d", "repayment_consistency", "defaulted"
    ]
    
    plt.figure(figsize=(8, 6))
    corr_matrix = df[engineered_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, vmin=-1, vmax=1)
    plt.title("Risk Features Correlation Heatmap")
    plt.tight_layout()
    heatmap_path = "outputs/risk_feature_correlation_heatmap.png"
    plt.savefig(heatmap_path, dpi=150)
    plt.close()
    print(f"  Saved heatmap to {heatmap_path}")
    
    # 6. Export
    df.to_csv(PROCESSED_CSV, index=False)
    print(f"  Saved processed dataset to {PROCESSED_CSV}")
    
    print(f"✅ Feature engineering complete. Shape: {df.shape}")

if __name__ == "__main__":
    main()
