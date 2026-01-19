import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model and scaler
model = joblib.load('model/wine_cultivar_model.pkl')
scaler = joblib.load('model/scaler.pkl')

st.title("🍷 Wine Cultivar Prediction System")
st.write("Enter the chemical properties below to predict the wine origin.")

# Input fields for the 6 selected features
col1, col2 = st.columns(2)

with col1:
    alc = st.number_input("Alcohol", value=13.0)
    malic = st.number_input("Malic Acid", value=2.3)
    ash = st.number_input("Ash", value=2.3)

with col2:
    alc_ash = st.number_input("Alcalinity of Ash", value=19.0)
    mag = st.number_input("Magnesium", value=100.0)
    flav = st.number_input("Flavanoids", value=2.0)

if st.button("Predict Cultivar"):
    # Prepare data
    input_data = np.array([[alc, malic, ash, alc_ash, mag, flav]])
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)
    cultivar_name = f"Cultivar {prediction[0] + 1}"

    st.success(f"The predicted wine origin is: **{cultivar_name}**")