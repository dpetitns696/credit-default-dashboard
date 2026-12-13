import pandas as pd
import streamlit as st
from joblib import load

model = load("credit_default_model.joblib")
scaler = load("credit_default_scaler.joblib")
defaults = load("defaults.joblib")
columns = load("columns.joblib")

st.title("Credit Default Risk Dashboard")

pay_labels = {
    -2: "No credit use that month",
    -1: "Paid in full",
    0: "Revolving balance (minimum payment made)",
    1: "1 month late",
    2: "2 months late",
    3: "3 months late",
    4: "4 months late",
    5: "5 months late",
    6: "6 months late",
    7: "7 months late",
    8: "8 or more months late",
}

pay_0 = st.selectbox(
    "Most recent payment status",
    options=list(pay_labels.keys()),
    format_func=lambda x: pay_labels[x],
    index=2,
)
limit_bal = st.slider("Credit limit (NT dollars)", 10000, 780000, 140000, step=10000)
pay_amt1 = st.slider("Most recent payment (NT dollars)", 0, 50000, 2100)
bill_amt1 = st.slider("Most recent bill (NT dollars)", 0, 200000, 22332)

if st.button("Predict risk"):
    row = defaults.copy()
    row["pay_0"] = pay_0
    row["limit_bal"] = limit_bal
    row["pay_amt1"] = pay_amt1
    row["bill_amt1"] = bill_amt1

    row_df = pd.DataFrame([row], columns=columns)
    row_scaled = scaler.transform(row_df)
    prob = model.predict_proba(row_scaled)[:, 1][0]

    st.metric("Risk score", f"{prob:.1%}")
    st.progress(float(prob))
    st.caption("This is a model risk score, not a true probability of default.")