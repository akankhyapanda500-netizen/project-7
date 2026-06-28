import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Prevent UnicodeEncodeError on Windows when printing Rupee symbol
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Ensure outputs directory exists
os.makedirs("outputs", exist_ok=True)

CSV_FILE = "financial_data.csv"

def generate_synthetic_data(filepath):
    """Generates a realistic mock dataset for verification purposes."""
    print("Generating synthetic financial data...")
    np.random.seed(42)
    n_samples = 1000
    
    account_ids = [f"ACC{i:04d}" for i in range(1, n_samples + 1)]
    account_types = np.random.choice(["Savings", "Current", "Salary"], size=n_samples, p=[0.4, 0.3, 0.3])
    loan_purposes = np.random.choice(["Home Loan", "Auto Loan", "Personal Loan", "Education Loan", "None"], size=n_samples, p=[0.2, 0.2, 0.3, 0.1, 0.2])
    regions = np.random.choice(["North", "South", "East", "West", "Central"], size=n_samples)
    
    # Dates over the last year
    date_range = pd.date_range(start="2025-01-01", end="2025-12-31", periods=n_samples)
    transaction_dates = np.random.choice(date_range, size=n_samples).astype(str)
    
    # Generate numerical parameters
    credit_scores = np.random.randint(300, 850, size=n_samples)
    
    # Probability of default increases as credit score decreases
    default_probs = 1 / (1 + np.exp((credit_scores - 580) / 50))
    defaulted = np.random.binomial(1, default_probs)
    
    # Missed payments correlate with default and lower credit scores
    missed_prob = 0.7 * defaulted + 0.1 * (1 - defaulted)
    is_missed_payment = np.random.binomial(1, missed_prob)
    
    # Outstanding balance and income
    base_incomes = np.random.normal(60000, 20000, size=n_samples).clip(15000, 250000)
    outstanding_balances = np.random.normal(120000, 80000, size=n_samples).clip(0, 500000)
    # Zero out balance for "None" loan purpose sometimes
    outstanding_balances = np.where(loan_purposes == "None", outstanding_balances * 0.1, outstanding_balances)
    repayment_amounts = outstanding_balances * np.random.uniform(0.05, 0.2, size=n_samples)
    
    # Format as currency strings (e.g. "₹1,82,000") to match requirements
    def format_rupee(val):
        return f"₹{int(val):,}"

    monthly_income_str = [format_rupee(x) for x in base_incomes]
    outstanding_balance_str = [format_rupee(x) for x in outstanding_balances]
    repayment_amount_str = [format_rupee(x) for x in repayment_amounts]
    
    # Introduce a few null values to test handling
    for idx in np.random.choice(n_samples, size=15, replace=False):
        monthly_income_str[idx] = ""
    
    df = pd.DataFrame({
        "account_id": account_ids,
        "account_type": account_types,
        "loan_purpose": loan_purposes,
        "region": regions,
        "transaction_date": transaction_dates,
        "outstanding_balance": outstanding_balance_str,
        "repayment_amount": repayment_amount_str,
        "monthly_income": monthly_income_str,
        "credit_score": credit_scores,
        "is_missed_payment": is_missed_payment,
        "defaulted": defaulted
    })
    
    df.to_csv(filepath, index=False)
    print(f"Synthetic data saved to {filepath}\n")

# 1. Ingest Data (and generate if not present)
if not os.path.exists(CSV_FILE):
    generate_synthetic_data(CSV_FILE)

print("Step 1 & 2: Loading dataset and parsing transaction_date...")
df = pd.read_csv(CSV_FILE, parse_dates=["transaction_date"])
print("Dataset successfully loaded.")

# Inspect data types and nulls
print("\n--- Columns and Data Types ---")
print(df.dtypes)

print("\n--- Null Value Check ---")
print(df.isnull().sum())

# 3. Clean currency-formatted string columns
print("\nStep 3: Cleaning currency columns...")
currency_cols = ["outstanding_balance", "repayment_amount", "monthly_income"]

def clean_currency(val):
    if pd.isna(val) or val == "" or str(val).strip() == "nan":
        return np.nan
    # Remove currency symbol, commas, and whitespace
    cleaned = re.sub(r"[₹,\s]", "", str(val))
    return float(cleaned) if cleaned else np.nan

for col in currency_cols:
    df[col] = df[col].apply(clean_currency)
    # Fill nulls with column median for clean statistics
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)
    print(f"Cleaned and imputed column: {col}")

print("\nPost-cleaning data types:")
print(df[currency_cols].dtypes)

# 4. Use NumPy to compute statistical metrics
print("\nStep 4: Computing statistical metrics using NumPy...")
stats = {}
numeric_metrics = ["outstanding_balance", "monthly_income", "credit_score"]

for col in numeric_metrics:
    data_array = df[col].to_numpy()
    stats[col] = {
        "Mean": np.mean(data_array),
        "Std Dev": np.std(data_array),
        "Min": np.min(data_array),
        "Max": np.max(data_array)
    }

# Display Stats Table
stats_df = pd.DataFrame(stats).T
print(stats_df.round(2).to_string())

# 5. Compute overall default rate
print("\nStep 5: Computing default rate...")
defaulted_array = df["defaulted"].to_numpy()
total_accounts = len(defaulted_array)
default_rate = np.mean(defaulted_array) * 100
print(f"Overall Default Rate: {default_rate:.2f}%")

# Configure Plot Styles
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "axes.titlesize": 14,
    "axes.labelsize": 12
})

# 6. Matplotlib Plots
print("\nStep 6: Generating Matplotlib plots...")

# 6a. Default vs Non-default account count
plt.figure()
default_counts = df["defaulted"].value_counts()
colors = ["#2b5c8f", "#d9534f"]
plt.bar(default_counts.index.map({0: "Non-Default (0)", 1: "Default (1)"}), default_counts.values, color=colors, edgecolor="black", width=0.5)
plt.title("Account Count by Default Status")
plt.xlabel("Default Status")
plt.ylabel("Number of Accounts")
for i, val in enumerate(default_counts.values):
    plt.text(i, val + 15, f"{val}", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/default_rate_overview.png", dpi=150)
plt.close()
print("Saved outputs/default_rate_overview.png")

# 6b. Outstanding balance distribution
plt.figure()
plt.hist(df["outstanding_balance"], bins=30, color="#4b86b4", edgecolor="black", alpha=0.8)
plt.title("Distribution of Outstanding Balances")
plt.xlabel("Outstanding Balance (₹)")
plt.ylabel("Frequency")
plt.axvline(np.mean(df["outstanding_balance"]), color="red", linestyle="dashed", linewidth=1.5, label=f"Mean: ₹{np.mean(df['outstanding_balance']):,.2f}")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/balance_distribution.png", dpi=150)
plt.close()
print("Saved outputs/balance_distribution.png")

# 7. Seaborn Plots
print("\nStep 7: Generating Seaborn plots...")

plt.figure()
sns.kdeplot(data=df, x="credit_score", hue="defaulted", fill=True, palette={0: "#2b5c8f", 1: "#d9534f"}, common_norm=False, alpha=0.5)
plt.title("Credit Score Distribution split by Defaulted Status")
plt.xlabel("Credit Score")
plt.ylabel("Density")
plt.tight_layout()
plt.savefig("outputs/credit_score_by_default.png", dpi=150)
plt.close()
print("Saved outputs/credit_score_by_default.png")

# 8. Summary Table
print("\nStep 8: Final Summary Table:")
summary_table = pd.DataFrame({
    "Metric": [
        "Total Accounts",
        "Overall Default Rate (%)",
        "Average Balance (₹)",
        "Average Credit Score"
    ],
    "Value": [
        f"{total_accounts:,}",
        f"{default_rate:.2f}%",
        f"₹{np.mean(df['outstanding_balance']):,.2f}",
        f"{np.mean(df['credit_score']):.2f}"
    ]
})
print("=" * 50)
print(summary_table.to_string(index=False))
print("=" * 50)
print("\nAll steps completed successfully!")
