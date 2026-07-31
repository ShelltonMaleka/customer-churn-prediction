import streamlit as st
import pandas as pd
import joblib

# -------------------------------------------------

# PAGE SETTINGS

# -------------------------------------------------

st.set_page_config(
page_title="Customer Churn Predictor",
page_icon="📊",
layout="centered"
)

# -------------------------------------------------

# LOAD THE TRAINED PIPELINE

# -------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(
"customer_churn_pipeline.joblib"
)

model = load_model()

# -------------------------------------------------

# APP TITLE

# -------------------------------------------------

st.title("📊 Customer Churn Predictor")

st.write(
"Enter the customer's information below "
"to predict whether they are likely "
"to leave the bank."
)

# -------------------------------------------------

# CUSTOMER INPUTS

# -------------------------------------------------

credit_score = st.number_input(
"Credit Score",
min_value=300,
max_value=900,
value=600
)

geography = st.selectbox(
"Geography",
["France", "Germany", "Spain"]
)

gender = st.selectbox(
"Gender",
["Female", "Male"]
)

age = st.number_input(
"Age",
min_value=18,
max_value=100,
value=40
)

tenure = st.number_input(
"Tenure",
min_value=0,
max_value=10,
value=5
)

balance = st.number_input(
"Account Balance",
min_value=0.0,
value=50000.0
)

number_of_products = st.selectbox(
"Number of Products",
[1, 2, 3, 4]
)

has_credit_card = st.selectbox(
"Has a Credit Card?",
["Yes", "No"]
)

is_active_member = st.selectbox(
"Is an Active Member?",
["Yes", "No"]
)

estimated_salary = st.number_input(
"Estimated Salary",
min_value=0.0,
value=70000.0
)

# -------------------------------------------------

# PREDICTION BUTTON

# -------------------------------------------------

if st.button("Predict Churn"):

    # Convert Yes/No into the 1/0 values
    # used by the machine-learning model
    has_credit_card_value = (
        1 if has_credit_card == "Yes" else 0
    )

    is_active_member_value = (
        1 if is_active_member == "Yes" else 0
    )

    # Create a DataFrame for the customer
    customer_data = pd.DataFrame({
        "CreditScore": [credit_score],
        "Geography": [geography],
        "Gender": [gender],
        "Age": [age],
        "Tenure": [tenure],
        "Balance": [balance],
        "NumOfProducts": [number_of_products],
        "HasCrCard": [has_credit_card_value],
        "IsActiveMember": [is_active_member_value],
        "EstimatedSalary": [estimated_salary]
    })

    # Make the prediction
    prediction = model.predict(customer_data)[0]

    # Get the probability of churn
    churn_probability = (
        model.predict_proba(customer_data)[0][1]
    )

    # Display the result
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(
            "⚠️ The customer is predicted "
            "to leave the bank."
        )
    else:
        st.success(
            "✅ The customer is predicted "
            "to stay with the bank."
        )

    st.write(
        f"**Estimated churn probability:** "
        f"{churn_probability:.2%}"
    )
