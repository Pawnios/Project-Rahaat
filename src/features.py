import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["month"] = out["date"].dt.month
    out["day_of_week"] = out["date"].dt.dayofweek
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)
    out["season"] = out["month"].map(
        {
            12: "winter", 1: "winter", 2: "winter",
            3: "summer", 4: "summer", 5: "summer",
            6: "monsoon", 7: "monsoon", 8: "monsoon",
            9: "post_monsoon", 10: "post_monsoon", 11: "post_monsoon",
        }
    )
    return out


def add_lag_features(df: pd.DataFrame, lag_days: int = 1) -> pd.DataFrame:
    out = df.sort_values(["area", "date"]).copy()
    for col in ["aqi", "pm25", "pm10", "no2", "o3"]:
        out[f"{col}_lag_{lag_days}"] = out.groupby("area")[col].shift(lag_days)
    return out


def build_target_category(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    def bucket(aqi: float) -> str:
        if aqi <= 50:
            return "Good"
        if aqi <= 100:
            return "Satisfactory"
        if aqi <= 200:
            return "Moderate"
        if aqi <= 300:
            return "Poor"
        if aqi <= 400:
            return "Very Poor"
        return "Severe"

    out["aqi_category"] = out["aqi"].apply(bucket)
    return out
