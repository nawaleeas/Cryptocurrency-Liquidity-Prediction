
import streamlit as st
import numpy as np
import joblib

# Load saved model and scaler
model = joblib.load('liquidity_prediction_model.pkl')
scaler = joblib.load('liquidity_scaler.pkl')

st.title("Cryptocurrency Liquidity Prediction")
st.write("Enter cryptocurrency market details to estimate the liquidity ratio.")

# User inputs
price = st.number_input("Price", min_value=0.0, value=100.0)
change_1h = st.number_input("1 Hour Change (%)", value=0.0)
change_24h = st.number_input("24 Hour Change (%)", value=0.0)
change_7d = st.number_input("7 Day Change (%)", value=0.0)
moving_average = st.number_input("Price Moving Average", min_value=0.0, value=100.0)
volatility = st.number_input("Price Volatility (%)", min_value=0.0, value=0.0)

if st.button("Predict Liquidity"):
    input_data = np.array([[
        price,
        change_1h,
        change_24h,
        change_7d,
        moving_average,
        volatility
    ]])

    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)

    st.success(f"Predicted Liquidity Ratio: {prediction[0]:.6f}")
    st.caption("This is an experimental estimate, not a measure of actual order-book liquidity or a market-stability guarantee.")
