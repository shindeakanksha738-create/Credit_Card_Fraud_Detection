import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.title("Credit Card Fraud Detection")
st.write("Upload a CSV file of transactions to check for fraud.")

model = joblib.load("model/logistic_model.pkl")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    data = df.copy()
    data["Amount_Log"] = np.log1p(data["Amount"])
    data["Is_High_Amount"] = (data["Amount"] > 1000).astype(int)

    features = [f"V{i}" for i in range(1, 29)] + ["Amount_Log", "Is_High_Amount"]
    X = data[features]

    if st.button("Predict"):
        prediction = model.predict(X)
        probability = model.predict_proba(X)[:, 1]

        result = pd.DataFrame({
            "Time": df["Time"],
            "Amount": df["Amount"],
            "Fraud_Probability": probability.round(4),
            "Prediction": np.where(prediction == 1, "Fraud", "Normal")
        })

        fraud_count = (prediction == 1).sum()

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Transactions", len(df))
        col2.metric("Fraud Found", fraud_count)
        col3.metric("Normal", len(df) - fraud_count)

        st.subheader("Fraud Transactions")
        st.dataframe(result[result["Prediction"] == "Fraud"])

        st.subheader("All Results")
        st.dataframe(result)