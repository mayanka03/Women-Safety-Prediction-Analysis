import os
import joblib # type: ignore
import pandas as pd # type: ignore
from datetime import datetime

BASE_PATH = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_PATH, "risk_model.pkl")

model = joblib.load(MODEL_PATH)

def predict_risk(lat, lon, dt):
    dt = pd.to_datetime(dt)

    hour = dt.hour
    severity = 1     # or use some rule

    X_new = [[lat, lon, hour, severity]]   # 🔥 Only 4 features

    prob = model.predict_proba(X_new)[0][1]
    return float(prob)

