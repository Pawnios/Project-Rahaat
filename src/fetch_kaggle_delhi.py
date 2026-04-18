"""
Download public Kaggle datasets and build `data/raw/*.csv` for the pipeline.

Air quality: rohanrao/air-quality-data-in-india (Delhi CPCB/DPCC/IMD stations, daily).
Weather: mahirkukreja/delhi-weather-data (hourly, aggregated to daily) for 1996–2017,
         then Open-Meteo Archive for remaining dates so rows match the AQ calendar (2015–2020).
"""

from __future__ import annotations

import argparse
import os
import re
from datetime import date

import kagglehub
import pandas as pd
import requests

from config import (
    DATA_RAW_DIR,
    RAW_AIR_QUALITY_FILE,
    RAW_AREA_METADATA_FILE,
    RAW_WEATHER_FILE,
    ROOT_DIR,
)

KAGGLE_AQ_DATASET = "rohanrao/air-quality-data-in-india"
KAGGLE_WEATHER_DATASET = "mahirkukreja/delhi-weather-data"

KAGGLEHUB_CACHE = ROOT_DIR / ".cache" / "kagglehub"
DELHI_LAT = 28.6139
DELHI_LON = 77.2090


def _ensure_kagglehub_cache() -> None:
    KAGGLEHUB_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KAGGLEHUB_CACHE", str(KAGGLEHUB_CACHE))


def _short_area_name(station_name: str, station_id: str) -> str:
    base = station_name.split(",")[0].strip()
    base = re.sub(r"\s+", " ", base)
    return base or station_id


def _dedupe_area_names(pairs: pd.DataFrame) -> pd.DataFrame:
    """Ensure unique `area` labels; append station id if the short name collides."""
    out = pairs.copy()
    dup = out["area_raw"].duplicated(keep=False)
    out["area"] = out["area_raw"]
    out.loc[dup, "area"] = out.loc[dup, "area_raw"] + " (" + out.loc[dup, "StationId"].astype(str) + ")"
    return out


def download_kaggle_sources() -> tuple[str, str]:
    _ensure_kagglehub_cache()
    aq_dir = kagglehub.dataset_download(KAGGLE_AQ_DATASET)
    wx_dir = kagglehub.dataset_download(KAGGLE_WEATHER_DATASET)
    return aq_dir, wx_dir


def _cached_dataset_dir(owner: str, slug: str) -> str:
    base = KAGGLEHUB_CACHE / "datasets" / owner / slug / "versions"
    if not base.is_dir():
        raise FileNotFoundError(f"Missing Kaggle cache directory: {base}")
    versions = sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.name)
    if not versions:
        raise FileNotFoundError(f"No versions under {base}")
    return str(versions[-1])


def build_air_quality(aq_dataset_dir: str) -> pd.DataFrame:
    stations = pd.read_csv(os.path.join(aq_dataset_dir, "stations.csv"))
    delhi = stations[stations["City"].str.lower() == "delhi"].copy()
    delhi_ids = set(delhi["StationId"].astype(str))

    pairs = delhi[["StationId", "StationName"]].drop_duplicates()
    pairs["area_raw"] = [
        _short_area_name(str(n), str(sid)) for sid, n in zip(pairs["StationId"], pairs["StationName"])
    ]
    pairs = _dedupe_area_names(pairs)
    id_to_area = dict(zip(pairs["StationId"].astype(str), pairs["area"]))

    day = pd.read_csv(os.path.join(aq_dataset_dir, "station_day.csv"))
    day = day[day["StationId"].astype(str).isin(delhi_ids)].copy()
    day["area"] = day["StationId"].astype(str).map(id_to_area)

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(day["Date"]).dt.date.astype(str),
            "area": day["area"],
            "pm25": pd.to_numeric(day["PM2.5"], errors="coerce"),
            "pm10": pd.to_numeric(day["PM10"], errors="coerce"),
            "no2": pd.to_numeric(day["NO2"], errors="coerce"),
            "o3": pd.to_numeric(day["O3"], errors="coerce"),
            "aqi": pd.to_numeric(day["AQI"], errors="coerce"),
        }
    )
    out = out.sort_values(["area", "date"])
    return out


def _weather_from_kaggle_hourly(csv_path: str) -> pd.DataFrame:
    wx = pd.read_csv(csv_path)
    wx["dt"] = pd.to_datetime(wx["datetime_utc"], format="%Y%m%d-%H:%M", utc=True)
    wx["date"] = wx["dt"].dt.tz_convert("Asia/Kolkata").dt.date.astype(str)

    temp = pd.to_numeric(wx[" _tempm"], errors="coerce")
    hum = pd.to_numeric(wx[" _hum"], errors="coerce")
    wspd = pd.to_numeric(wx[" _wspdm"], errors="coerce")
    # Wunderground-style export: wind in km/h → m/s
    wspd_ms = wspd / 3.6

    daily = (
        wx.assign(temperature_c=temp, humidity=hum, wind_speed_mps=wspd_ms)
        .groupby("date", as_index=False)
        .agg(
            temperature_c=("temperature_c", "mean"),
            humidity=("humidity", "mean"),
            wind_speed_mps=("wind_speed_mps", "mean"),
        )
    )
    daily["temperature_c"] = daily["temperature_c"].round(2)
    daily["humidity"] = daily["humidity"].round(2)
    daily["wind_speed_mps"] = daily["wind_speed_mps"].round(2)
    return daily


def _weather_open_meteo(start: date, end: date) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": DELHI_LAT,
        "longitude": DELHI_LON,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": "temperature_2m_mean,relative_humidity_2m_mean,wind_speed_10m_mean",
        "timezone": "Asia/Kolkata",
    }
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    j = r.json()["daily"]
    df = pd.DataFrame(
        {
            "date": j["time"],
            "temperature_c": j["temperature_2m_mean"],
            "humidity": j["relative_humidity_2m_mean"],
            "wind_speed_mps": (pd.Series(j["wind_speed_10m_mean"], dtype=float) / 3.6).round(2),
        }
    )
    df["temperature_c"] = df["temperature_c"].round(2)
    df["humidity"] = df["humidity"].round(2)
    return df


def build_weather(aq_df: pd.DataFrame, wx_dataset_dir: str) -> pd.DataFrame:
    wx_csv = os.path.join(wx_dataset_dir, "testset.csv")
    kaggle_daily = _weather_from_kaggle_hourly(wx_csv)

    dates = pd.to_datetime(aq_df["date"])
    dmin, dmax = dates.min().date(), dates.max().date()

    need = pd.date_range(dmin, dmax, freq="D").strftime("%Y-%m-%d")
    have = set(kaggle_daily["date"].astype(str))
    missing = [d for d in need if d not in have]

    frames = [kaggle_daily]
    if missing:
        om = _weather_open_meteo(date.fromisoformat(missing[0]), date.fromisoformat(missing[-1]))
        frames.append(om)

    weather = pd.concat(frames, ignore_index=True)
    weather = weather.drop_duplicates(subset=["date"], keep="first")
    weather = weather[weather["date"].isin(need)]
    weather = weather.sort_values("date").reset_index(drop=True)
    return weather


def _scale_40_100(s: pd.Series) -> pd.Series:
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-9:
        return pd.Series(60, index=s.index, dtype=int)
    v = (s - lo) / (hi - lo) * 60.0 + 40.0
    return v.clip(40, 100).round().astype(int)


def build_area_metadata(aq_df: pd.DataFrame) -> pd.DataFrame:
    """Data-driven 0–100 indices per station (exposure / severity proxies)."""
    g = (
        aq_df.dropna(subset=["aqi", "pm25"])
        .groupby("area", as_index=False)
        .agg(
            mean_aqi=("aqi", "mean"),
            p90_pm25=("pm25", lambda x: float(x.quantile(0.9))),
            bad_frac=("aqi", lambda x: float((x > 200).mean())),
        )
    )
    g["population_density_index"] = _scale_40_100(g["mean_aqi"])
    g["sensitive_site_index"] = _scale_40_100(g["bad_frac"] * 100.0)
    g["income_vulnerability_index"] = _scale_40_100(g["p90_pm25"])
    return g[["area", "population_density_index", "sensitive_site_index", "income_vulnerability_index"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/raw CSVs from Kaggle Delhi sources.")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Reuse datasets already present under .cache/kagglehub (no network).",
    )
    args = parser.parse_args()

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.skip_download:
        _ensure_kagglehub_cache()
        aq_dir = _cached_dataset_dir("rohanrao", "air-quality-data-in-india")
        wx_dir = _cached_dataset_dir("mahirkukreja", "delhi-weather-data")
    else:
        aq_dir, wx_dir = download_kaggle_sources()

    aq_df = build_air_quality(aq_dir)
    meta_df = build_area_metadata(aq_df)
    weather_df = build_weather(aq_df, wx_dir)

    aq_df.to_csv(RAW_AIR_QUALITY_FILE, index=False)
    weather_df.to_csv(RAW_WEATHER_FILE, index=False)
    meta_df.to_csv(RAW_AREA_METADATA_FILE, index=False)

    print(f"Wrote {len(aq_df)} air-quality rows -> {RAW_AIR_QUALITY_FILE}")
    print(f"Wrote {len(weather_df)} weather rows -> {RAW_WEATHER_FILE}")
    print(f"Wrote {len(meta_df)} area metadata rows -> {RAW_AREA_METADATA_FILE}")


if __name__ == "__main__":
    main()
