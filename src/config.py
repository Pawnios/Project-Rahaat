from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

RAW_AIR_QUALITY_FILE = DATA_RAW_DIR / "air_quality_daily.csv"
RAW_WEATHER_FILE = DATA_RAW_DIR / "weather_daily.csv"
RAW_AREA_METADATA_FILE = DATA_RAW_DIR / "area_metadata.csv"

MASTER_DATASET_FILE = DATA_PROCESSED_DIR / "master_dataset.csv"
TRAIN_READY_FILE = DATA_PROCESSED_DIR / "train_ready_dataset.csv"
HOTSPOT_SUMMARY_FILE = DATA_PROCESSED_DIR / "hotspot_summary.csv"
INTERVENTION_FILE = DATA_PROCESSED_DIR / "intervention_priorities.csv"

MODEL_FILE = MODELS_DIR / "aqi_category_model.pkl"
