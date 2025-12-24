import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

st.title("🏦 Loan Approval Predictor")

st.write("Enter applicant details to predict loan approval.")

# Load data
data = pd.read_csv("loan_data.csv")

# Encode target
encoder = LabelEncoder()
data["approved"] = encoder.fit_transform(data["approved"])

X = data[["income", "credit_score", "loan_amount"]]
y = data["approved"]

# Train model
model = LogisticRegression()
model.fit(X, y)

# User inputs
income = st.number_input("Monthly Income (UGX)", min_value=50000, value=300000)
credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
loan_amount = st.number_input("Loan Amount (UGX)", min_value=50000, value=400000)

if st.button("Check Loan Status"):
    prediction = model.predict([[income, credit_score, loan_amount]])

    if prediction[0] == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")
