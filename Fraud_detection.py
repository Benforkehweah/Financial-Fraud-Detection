import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

model = joblib.load(Path(__file__).with_name("fraud_detection_pipeline.pkl"))

st.title("Fraud Detection Prediction App")

st.markdown("Please enter the transaction details and use the prediction button")

st.divider()

transaction_type = st.selectbox("Transaction Types", ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"])
amount = st.number_input("Amount", min_value = 0.0, value = 1000.0)
oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value = 0.0, value = 10000.0)
newbalanceOrig = st.number_input("New Balance (Sender)", min_value = 0.0, value = 9000.0)
oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value = 0.0, value = 0.0)
newbalanceDest = st.number_input("New Balance (Receiver)", min_value = 0.0, value = 0.0)

if st.button("Predict"):
    balance_diff_orig = oldbalanceOrg - newbalanceOrig
    balance_diff_dest = newbalanceDest - oldbalanceDest

    input_data = pd.DataFrame([{
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest,
        "balanceDiffOrig": balance_diff_orig,
        "balanceDiffDest": balance_diff_dest
    }])

    prediction = model.predict(input_data)[0]
    fraud_probability = model.predict_proba(input_data)[0][1]

    st.subheader(f"Prediction : '{int(prediction)}'")
    st.caption(f"Fraud probability: {fraud_probability:.2%}")
    
    if prediction == 1:
        st.error("This transaction can be Fraud")
    else:
        st.success("This transaction looks like it is not a fraud")

