import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Churn Predictor", page_icon="📊", layout="centered")

MODEL_PATH = "models/churn_model.joblib"
PIPELINE_PATH = "models/preprocessing_pipeline.joblib"


@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(PIPELINE_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    pipeline = joblib.load(PIPELINE_PATH)
    return model, pipeline


model, pipeline = load_artifacts()

st.title("📊 Customer Churn Predictor")
st.markdown("Upload your customer data CSV and get instant predictions")

uploaded = st.file_uploader("Upload CSV file", type="csv")

if uploaded:
    df = pd.read_csv(uploaded)
    st.subheader("Input Data Preview")
    st.dataframe(df.head())

    if st.button("🔮 Predict Churn", type="primary", use_container_width=True):
        if model is None:
            st.error("Model not found! Train the model first.")
            st.stop()

        try:
            with st.spinner("Predicting..."):
                processed = pipeline.transform(df)
                preds = model.predict(processed)
                probs = model.predict_proba(processed)[:, 1]

            result = df.copy()
            result["Churn Prediction"] = ["Churn" if p == 1 else "No Churn" for p in preds]
            result["Churn Probability (%)"] = (probs * 100).round(2)

            st.subheader("📋 Results")
            st.dataframe(result, use_container_width=True)

            col1, col2, col3 = st.columns(3)
            churn_count = int(preds.sum())
            total = len(preds)
            col1.metric("Total Customers", total)
            col2.metric("Predicted Churn", churn_count)
            col3.metric("Churn Rate", f"{churn_count/total*100:.1f}%")

            csv = result.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download Results", csv, "predictions.csv", "text/csv")

        except Exception as e:
            st.error(f"Error: {e}")
            st.info("Make sure your CSV has the same columns as training data")

else:
    st.info("⬆️ Upload a CSV file to get started")

    with st.expander("📌 Sample Data Format"):
        st.code("Gender,SeniorCitizen,Tenure,MonthlyCharges,Contract,PaymentMethod,TotalCharges\nMale,0,12,50.0,Month-to-month,Electronic check,600.0")
