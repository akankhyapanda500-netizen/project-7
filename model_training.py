import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

# Prevent UnicodeEncodeError on Windows command prompt
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Ensure directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

PROCESSED_CSV = "data/processed_financial_data.csv"

def main():
    print("Step 1: Loading processed dataset...")
    if not os.path.exists(PROCESSED_CSV):
        print(f"Error: {PROCESSED_CSV} not found! Please run the previous phases first.")
        sys.exit(1)
        
    df = pd.read_csv(PROCESSED_CSV)
    
    # 1. Define X and y
    # Drop target and identifier columns
    drop_cols = ["defaulted", "account_id", "transaction_date"]
    feature_cols = [col for col in df.columns if col not in drop_cols]
    
    X = df[feature_cols]
    y = df["defaulted"]
    
    print(f"  Features shape: {X.shape}, Target shape: {y.shape}")
    print(f"  Features used: {list(X.columns)}")
    
    # 2. Train-Test Split (stratified, 80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    
    # 4. Train the 3 models
    print("\nStep 2: Training candidate models...")
    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42)
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Predict on test set
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # 5. Compute metrics (specifically for class 1)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        
        results.append({
            "Model": name,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC-AUC": roc_auc
        })
        
    # 6. Print comparison table
    print("\nStep 3: Model Comparison Table:")
    comparison_df = pd.DataFrame(results)
    print("=" * 65)
    print(comparison_df.to_string(index=False))
    print("=" * 65)
    
    # Export comparisons
    comparison_df.to_csv("outputs/model_comparison_results.csv", index=False)
    print("  Exported model comparison results to outputs/model_comparison_results.csv")
    
    # 7. Select the best model based on ROC-AUC
    best_row = comparison_df.loc[comparison_df["ROC-AUC"].idxmax()]
    best_model_name = best_row["Model"]
    best_model = trained_models[best_model_name]
    print(f"\nBest Model Selected (based on ROC-AUC): {best_model_name}")
    print(f"  ROC-AUC: {best_row['ROC-AUC']:.4f} | Recall: {best_row['Recall']:.4f}")
    print("  *Note: Recall is highly prioritized in risk assessment to minimize undetected defaults.")
    
    # 8. Plot for the best model
    print("\nStep 4: Generating performance plots for the best model...")
    y_test_pred = best_model.predict(X_test)
    y_test_prob = best_model.predict_proba(X_test)[:, 1]
    
    # Style plots
    sns.set_theme(style="white")
    
    # 8a. Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, y_test_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", xticklabels=["Healthy", "Defaulted"], yticklabels=["Healthy", "Defaulted"])
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close()
    print("  Saved outputs/confusion_matrix.png")
    
    # 8b. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="#d9534f", lw=2, label=f"ROC curve (AUC = {best_row['ROC-AUC']:.4f})")
    plt.plot([0, 1], [0, 1], color="#2b5c8f", lw=1.5, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Receiver Operating Characteristic (ROC) - {best_model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("outputs/roc_curve.png", dpi=150)
    plt.close()
    print("  Saved outputs/roc_curve.png")
    
    # 8c. Feature Importance (top 10 features)
    plt.figure(figsize=(10, 6))
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        importances = np.abs(best_model.coef_[0])
    else:
        importances = np.zeros(len(feature_cols))
        
    indices = np.argsort(importances)[::-1][:10]
    top_features = [feature_cols[i] for i in indices]
    top_importances = importances[indices]
    
    # Format labels
    formatted_features = [f.replace("_", " ").title() for f in top_features]
    
    plt.barh(formatted_features[::-1], top_importances[::-1], color="#d9534f", edgecolor="black", height=0.5)
    plt.title(f"Top 10 Feature Importances - {best_model_name}")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()
    print("  Saved outputs/feature_importance.png")
    
    # 9. Generate risk probabilities for the entire dataset
    print("\nStep 5: Scoring all accounts in the dataset...")
    all_probs = best_model.predict_proba(X)[:, 1]
    
    # Define risk tier categorization
    def get_risk_tier(prob):
        if prob > 0.6:
            return "High"
        elif prob >= 0.3:
            return "Medium"
        else:
            return "Low"
            
    scores_df = pd.DataFrame({
        "account_id": df["account_id"],
        "risk_probability": all_probs,
        "risk_tier": [get_risk_tier(p) for p in all_probs]
    })
    
    # Export scores
    scores_df.to_csv("outputs/account_risk_scores.csv", index=False)
    print("  Exported account risk scores to outputs/account_risk_scores.csv")
    print(scores_df["risk_tier"].value_counts().to_string())
    
    # 10. Save the best model
    joblib.dump(best_model, "models/best_model.pkl")
    print("\nStep 6: Model successfully saved to models/best_model.pkl")
    
    print("\n✅ Model training, evaluation, and scoring pipeline complete!")

if __name__ == "__main__":
    main()
