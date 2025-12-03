import pandas as pd # pyright: ignore[reportMissingModuleSource]
import joblib # pyright: ignore[reportMissingImports]
from sklearn.model_selection import train_test_split # pyright: ignore[reportMissingModuleSource]
from sklearn.ensemble import RandomForestClassifier # type: ignore
from sklearn.pipeline import Pipeline # type: ignore
from sklearn.preprocessing import StandardScaler # type: ignore
from sklearn.metrics import classification_report # type: ignore
from imblearn.over_sampling import SMOTE # type: ignore

def train():
    df = pd.read_csv("./data/crime.csv", parse_dates=["date_time"])

    df["hour"] = df["date_time"].dt.hour
    df["dayofweek"] = df["date_time"].dt.dayofweek
    df["is_night"] = df["hour"].apply(lambda x: 1 if (x>=20 or x<=5) else 0)
    df["crime_type"] = df["crime_type"].str.lower()

    severity_map = {
        "theft": 2, "robbery": 5, "assault": 6,
        "sexual assault": 9, "molestation": 8,
        "harassment": 6
    }
    df["severity"] = df["crime_type"].map(severity_map).fillna(3)

    df["label"] = df["severity"].apply(lambda x: 1 if x >= 7 else 0)

    X = df[["hour","dayofweek","is_night","severity"]]
    y = df["label"]

    X, y = SMOTE().fit_resample(X, y)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=200))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    model.fit(X_train, y_train)

    print(classification_report(y_test, model.predict(X_test)))

    joblib.dump(model, "./src/risk_model.pkl")
    print("Model saved to src/risk_model.pkl")

if __name__ == "__main__":
    train()
