import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import TRAIN_READY_FILE, MODEL_FILE, MODELS_DIR


FEATURES_NUMERIC = [
    "pm25", "pm10", "no2", "o3", "aqi",
    "temperature_c", "humidity", "wind_speed_mps",
    "aqi_lag_1", "pm25_lag_1", "pm10_lag_1", "no2_lag_1", "o3_lag_1",
    "population_density_index", "sensitive_site_index", "income_vulnerability_index",
    "month", "day_of_week", "is_weekend",
]
FEATURES_CATEGORICAL = ["area", "season"]
TARGET = "aqi_category"


def main() -> None:
    df = pd.read_csv(TRAIN_READY_FILE)

    needed = FEATURES_NUMERIC + FEATURES_CATEGORICAL + [TARGET]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"Training data missing columns: {missing}")

    X = df[FEATURES_NUMERIC + FEATURES_CATEGORICAL]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_CATEGORICAL),
            ("num", "passthrough", FEATURES_NUMERIC),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=14,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)

    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print("Classification report:\n", classification_report(y_test, pred))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_FILE)
    print(f"Saved model -> {MODEL_FILE}")


if __name__ == "__main__":
    main()
