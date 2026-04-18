# Delhi Air Pollution: Data Science for Good

A complete project to identify Delhi areas most affected by air pollution, predict near-term risk, and present actionable insights for social impact.

## 1) Project Objective

This project answers:
- Which areas in Delhi face the worst air pollution burden?
- How does risk vary by season and weather?
- Can we predict next-day AQI category per area?
- Which localities should be prioritized for interventions?

## 2) Project Structure

- `data/raw/`: raw data files (downloaded/imported)
- `data/processed/`: cleaned + feature-engineered datasets
- `notebooks/`: learning notebooks (EDA/modeling)
- `src/`: reusable Python modules
- `app/`: Streamlit dashboard
- `reports/`: impact writeups and roadmap
- `models/`: saved trained model artifacts

## 3) Quick Start

### A) Create environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### B) Real data (Kaggle + weather blend)

Downloads [Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) (Delhi **station** daily rows → your `area` column) and [Delhi weather](https://www.kaggle.com/datasets/mahirkukreja/delhi-weather-data) (hourly, aggregated to daily). Dates after the weather file ends are filled from [Open-Meteo Archive](https://open-meteo.com/) so air-quality and weather calendars stay aligned (no Kaggle API key needed for public datasets).

```bash
python src/fetch_kaggle_delhi.py
```

Offline after the first download:

```bash
python src/fetch_kaggle_delhi.py --skip-download
```

### B2) Sample dataset (offline-friendly)

```bash
python src/generate_sample_data.py
```

### C) Process data

```bash
python src/data_pipeline.py
```

### D) Train model

```bash
python src/train.py
```

### E) Run dashboard

```bash
streamlit run app/streamlit_app.py
```

## 4) Where Real Data Fits

- **Default path:** run `python src/fetch_kaggle_delhi.py` (see section 3B).
- **Custom sources:** place CSVs in `data/raw/` matching columns expected in `src/data_pipeline.py` (or extend the loaders):
  - CPCB/DPCC or OpenAQ station extracts
  - Weather (temperature, humidity, wind)
  - Optional overlays for socioeconomics / sensitive sites

## 5) Suggested Learning Path (While Building)

1. Run sample pipeline end-to-end.
2. Open `notebooks/01_eda_template.ipynb` and explore trends.
3. Understand feature engineering in `src/features.py`.
4. Compare baseline vs model in `src/train.py`.
5. Add your own intervention logic in `src/impact.py`.
6. Customize `app/streamlit_app.py` for storytelling.

## 6) Enactus Framing

Use this project narrative:
- **Problem:** Unequal exposure to harmful air in Delhi.
- **Insight:** Data identifies consistently high-risk localities and periods.
- **Action:** Prioritize alerts, school outreach, mask drives, and route timing.
- **Impact:** Better targeting of limited community resources.

## 7) Next Improvements

- Add geospatial ward boundaries and choropleth maps.
- Add time-series models for hourly forecasting.
- Deploy dashboard publicly (Streamlit Cloud/Azure).
- Add intervention tracking metrics.
