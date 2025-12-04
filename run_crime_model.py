# sourcery skip: do-not-use-bare-except
import pandas as pd # pyright: ignore[reportMissingModuleSource]
import numpy as np # type: ignore
import joblib # pyright: ignore[reportMissingImports]
from sklearn.pipeline import Pipeline # pyright: ignore[reportMissingModuleSource]
from sklearn.preprocessing import StandardScaler # pyright: ignore[reportMissingModuleSource]
from sklearn.ensemble import RandomForestClassifier # type: ignore
from imblearn.over_sampling import SMOTE # pyright: ignore[reportMissingImports]

# ----------------------------
# Use simple folder for files
# ----------------------------
BASE_PATH = "C:/WomenSafety/temp/"



# ----------------------------
# 1️⃣ Generate synthetic data if CSV doesn't exist
# ----------------------------
try:
    df = pd.read_csv(f"{BASE_PATH}crime.csv", parse_dates=["date_time"])
    print("Loaded existing crime.csv")
except:
    print("Creating synthetic crime.csv...")
    np.random.seed(42)
    n_samples = 100
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n_samples)
    latitudes = np.random.uniform(26.85, 26.95, n_samples)
    longitudes = np.random.uniform(75.75, 75.85, n_samples)
    crime_types = np.random.choice(
        ["theft", "robbery", "assault", "sexual assault", "molestation", "harassment", "other"],
        n_samples
    )
    df = pd.DataFrame({
        "date_time": dates,
        "latitude": latitudes,
        "longitude": longitudes,
        "crime_type": crime_types
    })
    df.to_csv(f"{BASE_PATH}crime.csv", index=False)
    print("Synthetic crime.csv created!")

# ----------------------------
# 2️⃣ Prepare data
# ----------------------------
df["hour"] = df["date_time"].dt.hour
df["dayofweek"] = df["date_time"].dt.dayofweek
df["is_night"] = df["hour"].apply(lambda x: 1 if (x>=20 or x<=5) else 0)
df["crime_type_lc"] = df["crime_type"].str.lower()
severity_map = {
    "theft": 2, "robbery": 5, "assault": 6,
    "sexual assault": 9, "molestation": 8,
    "harassment": 6, "other": 3
}
df["severity"] = df["crime_type_lc"].map(severity_map).fillna(3)
df["high_risk"] = df["severity"].apply(lambda x: 1 if x >= 7 else 0)

# ----------------------------
# 3️⃣ Train model
# ----------------------------
features = ["hour","dayofweek","is_night","severity"]
X = df[features]
y = df["high_risk"]

sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(n_estimators=200, random_state=42))
])

pipeline.fit(X_res, y_res)
joblib.dump(pipeline, f"{BASE_PATH}risk_model.pkl")
print("Model trained and saved as risk_model.pkl")

# ----------------------------
# 4️⃣ Predict high-risk crimes
# ----------------------------
df["predicted_high_risk"] = pipeline.predict(df[features])
df.to_csv(f"{BASE_PATH}crime_with_risk.csv", index=False)
print("Predictions saved to crime_with_risk.csv")
