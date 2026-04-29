import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
import joblib

# Load model & scaler
model = load_model("Delhi_temperature.h5")
scaler = joblib.load("scaler.h5")

st.title("🌡️ Delhi Temperature Prediction (Tomorrow)")
st.write("Enter last 7 days temperature")

# Take 7 inputs
temps = []
for i in range(7):
    t = st.number_input(f"Day {i+1} Temperature (°C)", value=30.0, key=i)
    temps.append(t)
if st.button("predict tommorrow's temperature"):
    temps_array=np.array(temps).reshape(-1,1)
    temp_scaled=scaler.transform(temps_array)
    input=temp_scaled.reshape(1,1,7)
    pred_scaled=model.predict(input,verbose=0)
    pred_temp=scaler.inverse_transform(pred_scaled)[0][0]
    st.success(f"Tomorrow's Predicted Temperature:{pred_temp:.2f}°C")