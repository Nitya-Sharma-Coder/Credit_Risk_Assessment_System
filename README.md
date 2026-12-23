# Credit Risk Assessment System

An end-to-end Machine Learning project that predicts the probability of loan default using customer financial and credit-related information.

## Features

- Data Cleaning and Exploratory Data Analysis (EDA)
- Missing Value Handling and Feature Preprocessing
- Logistic Regression, Random Forest and XGBoost
- XGBoost Hyperparameter Tuning
- Probability Calibration using Sigmoid Method
- Decision Threshold Optimization
- SHAP Model Explainability
- Interactive Streamlit Web Application

## Dataset

- Dataset: Credit Risk Dataset
- Records: 32,581
- Target Column: `loan_status`
- 0 = Non-Default
- 1 = Default

*Note: Dataset contains US-style loan data with monetary values in USD.*

## Model Performance

Final Calibrated XGBoost Model (Threshold: 0.60)

| Metric | Score |
|---|---:|
| Accuracy | 93.97% |
| Precision | 95.32% |
| Recall | 76.16% |
| F1-Score | 84.67% |

## Technologies Used

Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn, Streamlit and Joblib.

## Installation & Run

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
cd YOUR_REPOSITORY_NAME
pip install -r requirements.txt
streamlit run app.py
```

## Project Workflow

Data Collection → Data Cleaning → EDA → Preprocessing → Model Training → Hyperparameter Tuning → Calibration → Prediction → SHAP Explainability.

## Disclaimer

This project is developed for educational purposes. Predictions are estimates based on historical data and are not guaranteed financial outcomes.