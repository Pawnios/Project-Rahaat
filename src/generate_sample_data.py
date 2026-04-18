import numpy as np
import pandas as pd
from datetime import datetime

from config import DATA_RAW_DIR, RAW_AIR_QUALITY_FILE, RAW_WEATHER_FILE, RAW_AREA_METADATA_FILE


np.random.seed(42)

AREAS = [
    "Anand Vihar", "Rohini", "Punjabi Bagh", "Okhla", "RK Puram",
    "Patparganj", "Narela", "Dwarka", "Mandir Marg", "Jahangirpuri"
]


def _seasonal_factor(month: int) -> float:
    if month in [11, 12, 1]:
        return 1.35
    if month in [10, 2]:
        return 1.15
    if month in [6, 7, 8]:
        return 0.8
    return 1.0


def generate_air_quality(start_date: str = "2023-01-01", end_date: str = "2025-12-31") -> pd.DataFrame:
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    rows = []

    base_by_area = {
        "Anand Vihar": 170, "Rohini": 155, "Punjabi Bagh": 160, "Okhla": 145,
        "RK Puram": 130, "Patparganj": 150, "Narela": 165, "Dwarka": 125,
        "Mandir Marg": 120, "Jahangirpuri": 158,
    }

    for area in AREAS:
        base = base_by_area[area]
        for d in dates:
            sf = _seasonal_factor(d.month)
            pm25 = max(12, np.random.normal(base * sf, 24))
            pm10 = max(20, np.random.normal(pm25 * 1.55, 30))
            no2 = max(10, np.random.normal(40 * sf, 10))
            o3 = max(8, np.random.normal(32 / sf, 8))
            aqi = int(min(500, max(20, 0.5 * pm25 + 0.3 * pm10 + 0.1 * no2 + 0.1 * o3)))
            rows.append({
                "date": d.date().isoformat(),
                "area": area,
                "pm25": round(pm25, 2),
                "pm10": round(pm10, 2),
                "no2": round(no2, 2),
                "o3": round(o3, 2),
                "aqi": aqi,
            })

    return pd.DataFrame(rows)


def generate_weather(start_date: str = "2023-01-01", end_date: str = "2025-12-31") -> pd.DataFrame:
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    rows = []
    for d in dates:
        month = d.month
        temp_base = 12 if month in [12, 1] else 18 if month in [2, 11] else 30 if month in [4, 5, 6] else 27
        humidity_base = 45 if month in [4, 5] else 70 if month in [7, 8] else 55
        wind_base = 4.2 if month in [11, 12, 1] else 6.1

        rows.append({
            "date": d.date().isoformat(),
            "temperature_c": round(np.random.normal(temp_base, 4), 2),
            "humidity": round(np.clip(np.random.normal(humidity_base, 12), 20, 95), 2),
            "wind_speed_mps": round(max(0.2, np.random.normal(wind_base, 1.2)), 2),
        })

    return pd.DataFrame(rows)


def generate_area_metadata() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "area": AREAS,
            "population_density_index": [88, 72, 75, 80, 60, 70, 65, 58, 55, 79],
            "sensitive_site_index": [75, 60, 58, 82, 72, 66, 52, 62, 73, 68],
            "income_vulnerability_index": [62, 58, 55, 64, 45, 57, 60, 40, 42, 66],
        }
    )
    return df


def main() -> None:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    aq_df = generate_air_quality()
    weather_df = generate_weather()
    area_df = generate_area_metadata()

    aq_df.to_csv(RAW_AIR_QUALITY_FILE, index=False)
    weather_df.to_csv(RAW_WEATHER_FILE, index=False)
    area_df.to_csv(RAW_AREA_METADATA_FILE, index=False)

    print(f"Generated sample air quality data -> {RAW_AIR_QUALITY_FILE}")
    print(f"Generated sample weather data -> {RAW_WEATHER_FILE}")
    print(f"Generated area metadata -> {RAW_AREA_METADATA_FILE}")


if __name__ == "__main__":
    main()
