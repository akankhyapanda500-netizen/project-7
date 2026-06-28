# Financial Risk Assessment & Analytics Dashboard

An end-to-end Python pipeline for financial data ingestion, EDA, feature engineering, predictive risk scoring, and interactive reporting.

## Project Structure
- `eda_analysis.py`: Ingestion & Exploratory Data Analysis.
- `risk_feature_engineering.py`: Cleaning, handling nulls, label encoding, and rolling risk metrics.
- `risk_indicators_analysis.py`: Portfolio-level aggregation, volatility, and categorical risk analysis.
- `model_training.py`: Model training, evaluation, and scoring.
- `streamlit_dashboard.py`: Interactive visualization reporting dashboard.

## Installation & Setup

1. Install the required dependencies:
   ```bash
   pip install streamlit plotly pandas numpy matplotlib seaborn scikit-learn joblib
   ```

2. Run the pipeline stages (if starting from scratch):
   ```bash
   python eda_analysis.py
   python risk_feature_engineering.py
   python risk_indicators_analysis.py
   python model_training.py
   ```

3. Launch the reporting dashboard:
   ```bash
   streamlit run streamlit_dashboard.py
   ```
