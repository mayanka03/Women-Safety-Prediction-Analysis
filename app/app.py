import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

 


import streamlit as st # type: ignore
from src.predict import predict_risk

st.set_page_config(page_title="Women Safety Risk", layout="wide")

st.title("🔐 Women Safety Risk Prediction")

lat = st.number_input("Latitude", value=26.85)
lon = st.number_input("Longitude", value=75.76)
dt = st.text_input("Date & Time (YYYY-MM-DD HH:MM:SS)", "2024-01-01 21:00:00")

# ---------- FIX: USE SESSION STATE ----------
if "risk_score" not in st.session_state:
    st.session_state.risk_score = None
    st.session_state.risk_label = None

if st.button("Predict Risk"):
    prob = predict_risk(lat, lon, dt)
    st.session_state.risk_score = prob

    if prob > 0.6:
        st.session_state.risk_label = "🔴 High Risk"
    elif prob > 0.3:
        st.session_state.risk_label = "🟠 Medium Risk"
    else:
        st.session_state.risk_label = "🟢 Low Risk"

# ---------- ALWAYS DISPLAY STORED RESULT ----------
if st.session_state.risk_score is not None:
    st.success(f"Risk Score: {round(st.session_state.risk_score, 2)}")
    st.write(f"Category: **{st.session_state.risk_label}**")
