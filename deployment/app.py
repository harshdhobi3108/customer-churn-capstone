"""
Streamlit Deployment App
"""

import streamlit as st
from src.prediction import Predictor

st.set_page_config(page_title="Customer Churn Predictor", layout="centered")

st.title("📊 Customer Churn Prediction System")

st.write("Enter customer details to predict churn:")

# Inputs
tenure = st.slider("Tenure (Months)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges", 0.0, 500.0, 50.0)
total_charges = st.number_input("Total Charges", 0.0, 10000.0, 500.0)

# Load model
predictor = Predictor("model.pkl")

if st.button("Predict Churn"):
    input_data = [tenure, monthly_charges, total_charges]

    prediction, probability = predictor.predict(input_data)

    if prediction == 1:
        st.error(f"⚠️ High Risk of Churn ({probability:.2f})")
        st.write("👉 Recommendation: Offer discounts or engagement strategies.")
    else:
        st.success(f"✅ Low Risk of Churn ({probability:.2f})")
        st.write("👉 Recommendation: Maintain customer satisfaction.")