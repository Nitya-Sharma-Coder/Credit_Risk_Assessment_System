import streamlit as st 
import pandas as pd
import shap
import matplotlib.pyplot as plt 
import joblib

st.set_page_config(
    page_title="Credit Risk Assessment",
    page_icon="🏦",
    layout="wide"
)

loaded_model = joblib.load("credit_risk_final_model.pkl")

st.title("🏦 Credit Risk Assessment System")


st.write(
    "An ML-powered application to predict "
    "the probability of loan default."
)
st.divider()

st.subheader("Customer Information")
st.subheader("Enter Customer Details")
col1, col2 = st.columns(2)
with col1:
    person_age = st.number_input(
        "Customer Age",
        min_value=18,
        max_value=100,
        value=25
    )

    person_income = st.number_input(
        "Annual Income ($)",
        min_value=1,
        value=45000
    )

    person_home_ownership = st.selectbox(
        "Home Ownership",
        ["RENT", "OWN", "MORTGAGE", "OTHER"]
    )

    person_emp_length = st.number_input(
        "Employment Length (Years)",
        min_value=0.0,
        max_value=60.0,
        value=3.0
    )

    loan_intent = st.selectbox(
        "Loan Intent",
        ["PERSONAL", "EDUCATION", "MEDICAL",
         "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    )

    loan_grade = st.selectbox(
        "Loan Grade",
        ["A", "B", "C", "D", "E", "F", "G"]
    )

with col2:
    loan_amnt = st.number_input(
        "Loan Amount ($)",
        min_value=1,
        value=10000
    )

    loan_int_rate = st.number_input(
        "Interest Rate (%)",
        min_value=0.0,
        max_value=100.0,
        value=11.5
    )

    # loan_percent_income = st.number_input(
    #     "Loan Percent Income",
    #     min_value=0.0,
    #     max_value=10.0,
    #     value=0.22
    # )
    loan_percent_income = loan_amnt / person_income

    cb_person_default_on_file = st.selectbox(
        "Previous Default on File",
        ["N", "Y"]
    )

    cb_person_cred_hist_length = st.number_input(
        "Credit History Length (Years)",
        min_value=0,
        max_value=100,
        value=4
    )
st.divider()

def generate_risk_report(shap_values, feature_names):
    results = pd.DataFrame({
        "Feature": feature_names,
        "Impact": shap_values
    })
    results["Feature"] = (
        results["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
        .str.replace("_", " ")
        .str.title()
    )
    increasing = results[results["Impact"] > 0].sort_values(
        "Impact", ascending=False
    )
    reducing = results[results["Impact"] < 0].sort_values(
        "Impact", ascending=True
    )
    return results, increasing, reducing

if st.button("Predict Loan Risk", use_container_width=True):
    new_customer = pd.DataFrame([{
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": cb_person_cred_hist_length
    }])

    default_probability = loaded_model["model"].predict_proba(
        new_customer
    )[0][1]

    threshold = loaded_model["threshold"]

    if default_probability >= threshold:
        st.error("High Risk: Default Predicted")
    else:
        st.success("Low Risk: Non-Default Predicted")

    st.metric(
        "Default Probability",
        f"{default_probability * 100:.2f}%"
    )

     # 4. Calculate SHAP values
    X_customer_processed = loaded_model["base_model"].named_steps["preprocessor"].transform(new_customer)

    explainer = shap.TreeExplainer(
        loaded_model["base_model"].named_steps["model"]
    )

    customer_shap_values = explainer(X_customer_processed)

        # Risk Analysis Report

    results, increasing, reducing = generate_risk_report(
        customer_shap_values.values[0],
        loaded_model["feature_names"]
    )

    st.divider()
    st.subheader("📊 Customer Risk Analysis Report")

    # Generate simple explanation

    if len(increasing) > 0:
        top_risk = increasing.iloc[0]["Feature"]
        risk_message = (
            f"The feature contributing most towards the "
            f"default prediction is **{top_risk}**."
        )
    else:
        risk_message = (
            "No feature is pushing the prediction towards default."
        )

    if len(reducing) > 0:
        top_safe = reducing.iloc[0]["Feature"]
        safe_message = (
            f"The strongest contribution away from default "
            f"comes from **{top_safe}**."
        )
    else:
        safe_message = (
            "No feature is pushing the prediction away from default."
        )

    st.markdown(
        f"""
        **Prediction Analysis**

        {risk_message}

        {safe_message}

        These factors influence the model's prediction together.
        They do not establish the actual cause of future loan repayment.
        """
    )

    # Visual SHAP Analysis
    st.subheader("Feature Impact Visualization")
    top_features = results.reindex(
        results["Impact"].abs().sort_values(
            ascending=False
        ).index
    ).head(10).sort_values("Impact")

    fig, ax = plt.subplots(figsize=(9, 5))

    colors = [
        "red" if value > 0 else "green"
        for value in top_features["Impact"]
    ]

    ax.barh(
        top_features["Feature"],
        top_features["Impact"],
        color=colors
    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlabel("SHAP Impact on Default Prediction")
    ax.set_title("Top 10 Factors Influencing Prediction")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Red = pushes prediction towards Default. "
        "Green = pushes prediction away from Default."
    )

    



