import streamlit as st
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest

# Load trained NLP model
model = joblib.load("expense_classifier.pkl")

st.title("AI Expense Categorizer & Anomaly Detector")
st.write("Enter transaction details or upload a bank statement CSV to auto-categorize expenses.")

# --- Section 1: Single Transaction Test ---
st.subheader("1. Test a Single Transaction")
desc = st.text_input("Transaction Description", "UPI-ZOMATO-ORDER-4521")
if st.button("Predict Category"):
    pred = model.predict([desc])[0]
    prob = max(model.predict_proba([desc])[0]) * 100
    st.success(f"**Category:** {pred} (Confidence: {prob:.1f}%)")

# --- Section 2: Batch Categorization & Anomaly Detection ---
st.subheader("2. Batch Analysis & Outlier Detection")
sample_transactions = pd.DataFrame({
    "description": [
        "SWIGGY INSTAMART", "UBER TRIP", "AMAZON PAY", 
        "AIRTEL BILL", "UNKNOWN MERCHANT INTL", "APOLLO MEDS"
    ],
    "amount_inr": [450, 320, 2400, 999, 48500, 650]
})

# Predict categories
sample_transactions["Predicted_Category"] = model.predict(sample_transactions["description"])

# Detect unusual spending amounts using Isolation Forest
iso_forest = IsolationForest(contamination=0.15, random_state=42)
sample_transactions["Anomaly"] = iso_forest.fit_predict(sample_transactions[["amount_inr"]])
sample_transactions["Flag"] = sample_transactions["Anomaly"].apply(
    lambda x: "⚠️ Unusual High Amount" if x == -1 else "✅ Normal"
)

st.dataframe(sample_transactions[["description", "amount_inr", "Predicted_Category", "Flag"]])