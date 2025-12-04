# Women Safety Prediction Notebook (Python Script Version)
# --------------------------------------------------------
# This file acts like a Jupyter Notebook but can be run directly in VS Code.
# Each section is marked clearly so you can convert it to a .ipynb later easily.

# =====================
# 1. IMPORT LIBRARIES
# =====================
import pandas as pd # pyright: ignore[reportMissingModuleSource]
import numpy as np # pyright: ignore[reportMissingImports]
import matplotlib.pyplot as plt # pyright: ignore[reportMissingModuleSource]
import seaborn as sns # pyright: ignore[reportMissingModuleSource]
from sklearn.model_selection import train_test_split # pyright: ignore[reportMissingModuleSource]
from sklearn.ensemble import RandomForestClassifier # type: ignore
from sklearn.preprocessing import StandardScaler # type: ignore
from sklearn.pipeline import Pipeline # type: ignore
from sklearn.metrics import classification_report # pyright: ignore[reportMissingModuleSource]
from imblearn.over_sampling import SMOTE # type: ignore
import joblib # type: ignore
from datetime import datetime

# =====================
# 2. LOAD DATA
# =====================
# Make sure crimes.csv is inside data/ folder
DATA_PATH = "./data/crimes.csv"

df = pd.read_csv(DATA_PATH, parse_dates=["date_time"], infer_datetime_format=True)
print("Rows Loaded:", len(df))
print(df.head())

# =====================
# 3. PREPROCESSING
# =====================
# Drop missing values for required fields
df = df.dropna(subset=["latitude", "longitude", "date_time"])

# Extract time-based features
df["hour"] = df["date_time"].dt.hour
df["dayofweek"] = df["date_time"].dt.dayofweek
df["is_night"] = df["hour"].apply(lambda x: 1 if (x >= 20 or x <= 5) else 0)

# Convert crime type to lowercase
df["crime_type_lc"] = df["crime_type"].astype(str).str.lower()

# Severity mapping (you can modify)
severity_map = {
    "theft": 2,
    "robbery": 5,
    "assault": 6,
    "sexual assault": 9,
    "molestation": 8,
    "harassment": 6,
    "other": 3
}

df["severity"] = df["crime_type_lc"].map(severity_map).fillna(3)

# Label for model: high risk
# You can improve this logic if dataset supports it
df["high_risk"] = df["severity"].apply(lambda x: 1 if x >= 7 else 0)

print("Preprocessing complete.")

# =====================
# 4. FEATURE SELECTION
# =====================
features = ["hour", "dayofweek", "is_night", "severity"]
X = df[features]
y = df["high_risk"]

# Apply SMOTE for better balance
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)
print("After SMOTE: ", X_res.shape)

# =====================
# 5. TRAIN / TEST SPLIT
# =====================
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
)

# =====================
# 6. MODEL TRAINING
# =====================
model = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(n_estimators=200, random_state=42))
])

model.fit(X_train, y_train)
print("Model training completed.")

# =====================
# 7. MODEL EVALUATION
# =====================
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# =====================
# 8. SAVE MODEL
# =====================
MODEL_PATH = "./models/risk_model.pkl"
joblib.dump(model, MODEL_PATH)
print("Model saved at:", MODEL_PATH)

# =====================
# 9. RISK PREDICTION FUNCTION
# =====================
def predict_risk(lat, lon, dt):
    dt = pd.to_datetime(dt)
    hour = dt.hour
    dayofweek = dt.dayofweek
    is_night = 1 if (hour >= 20 or hour <= 5) else 0
    severity = 5  # default middle value (can be improved)

    X_new = [[hour, dayofweek, is_night, severity]]

    prob = model.predict_proba(X_new)[0][1]
    return float(prob)

# Example test
print("Example prediction:")
print(predict_risk(df.iloc[0].latitude, df.iloc[0].longitude, "2024-01-01 22:00:00"))
