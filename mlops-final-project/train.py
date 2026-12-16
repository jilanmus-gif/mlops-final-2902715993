
import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

FEATURES = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min"
]

RENAME_COLUMNS = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min"
}

BEST_CONFIG = {'n_estimators': 50, 'max_depth': 10, 'random_state': 42}


def load_data():
    df = pd.read_csv("data/ai4i2020.csv")

    df = df.rename(columns=RENAME_COLUMNS)

    X = df[FEATURES]
    y = df["Machine failure"]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )


def train_model(X_train, y_train):
    model = RandomForestClassifier(**BEST_CONFIG)
    model.fit(X_train, y_train)

    return model


if __name__ == "__main__":

    X_train, X_test, y_train, y_test = load_data()

    model = train_model(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    joblib.dump(model, "model.joblib")

    metrics = {
        "accuracy": float(accuracy),
        "f1_score": float(f1)
    }

    with open("metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("Model saved successfully")
    print("Accuracy:", accuracy)
    print("F1 Score:", f1)
