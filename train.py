import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

FEATURE_RENAME_MAP = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}
FEATURE_COLS = list(FEATURE_RENAME_MAP.values())
TARGET_COL = "Machine failure"


def load_data(csv_path: str = "data/ai4i2020.csv"):
    df = pd.read_csv(csv_path)
    df = df.rename(columns=FEATURE_RENAME_MAP)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def train_model(
    X_train,
    y_train,
    n_estimators: int = 300,
    max_depth: int | None = None,
    random_state: int = 42,
):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_and_save(
    model,
    X_test,
    y_test,
    model_path: str = "model.joblib",
    metrics_path: str = "metrics.json",
):
    preds = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "f1_score": float(f1_score(y_test, preds)),
    }
    joblib.dump(model, model_path)
    Path(metrics_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    metrics = evaluate_and_save(model, X_test, y_test)
    print(metrics)
