import pandas as pd

from config import (
    RAW_AIR_QUALITY_FILE,
    RAW_WEATHER_FILE,
    RAW_AREA_METADATA_FILE,
    MASTER_DATASET_FILE,
    TRAIN_READY_FILE,
    HOTSPOT_SUMMARY_FILE,
    INTERVENTION_FILE,
    DATA_PROCESSED_DIR,
)
from features import add_time_features, add_lag_features, build_target_category
from impact import compute_hotspots, compute_intervention_priorities


REQUIRED_AQ_COLUMNS = {"date", "area", "pm25", "pm10", "no2", "o3", "aqi"}
REQUIRED_WEATHER_COLUMNS = {"date", "temperature_c", "humidity", "wind_speed_mps"}
REQUIRED_META_COLUMNS = {
    "area",
    "population_density_index",
    "sensitive_site_index",
    "income_vulnerability_index",
}


def validate_columns(df: pd.DataFrame, expected: set, name: str) -> None:
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {name}: {sorted(missing)}")


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    aq_df = pd.read_csv(RAW_AIR_QUALITY_FILE)
    weather_df = pd.read_csv(RAW_WEATHER_FILE)
    meta_df = pd.read_csv(RAW_AREA_METADATA_FILE)

    validate_columns(aq_df, REQUIRED_AQ_COLUMNS, "air quality data")
    validate_columns(weather_df, REQUIRED_WEATHER_COLUMNS, "weather data")
    validate_columns(meta_df, REQUIRED_META_COLUMNS, "area metadata")

    return aq_df, weather_df, meta_df


def build_master_dataset() -> pd.DataFrame:
    aq_df, weather_df, meta_df = load_raw_data()

    master = aq_df.merge(weather_df, on="date", how="left")
    master = master.merge(meta_df, on="area", how="left")

    master = add_time_features(master)
    master = add_lag_features(master, lag_days=1)
    master = build_target_category(master)

    numeric_cols = ["pm25", "pm10", "no2", "o3", "aqi", "temperature_c", "humidity", "wind_speed_mps"]
    for col in numeric_cols:
        if col in master.columns:
            master[col] = pd.to_numeric(master[col], errors="coerce")

    master = master.dropna(subset=["aqi", "pm25", "pm10"])
    return master


def build_train_ready(master_df: pd.DataFrame) -> pd.DataFrame:
    train_df = master_df.copy()
    train_df = train_df.dropna(subset=["aqi_lag_1", "pm25_lag_1", "pm10_lag_1", "no2_lag_1", "o3_lag_1"])
    return train_df


def main() -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    master_df = build_master_dataset()
    train_df = build_train_ready(master_df)

    hotspots = compute_hotspots(master_df)
    priorities = compute_intervention_priorities(master_df)

    master_df.to_csv(MASTER_DATASET_FILE, index=False)
    train_df.to_csv(TRAIN_READY_FILE, index=False)
    hotspots.to_csv(HOTSPOT_SUMMARY_FILE, index=False)
    priorities.to_csv(INTERVENTION_FILE, index=False)

    print(f"Saved master dataset -> {MASTER_DATASET_FILE}")
    print(f"Saved train-ready dataset -> {TRAIN_READY_FILE}")
    print(f"Saved hotspot summary -> {HOTSPOT_SUMMARY_FILE}")
    print(f"Saved intervention priorities -> {INTERVENTION_FILE}")


if __name__ == "__main__":
    main()
