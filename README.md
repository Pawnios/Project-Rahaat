# Delhi Air Pollution: Data Science for Good

A complete project to identify Delhi areas most affected by air pollution, predict near-term risk, and present actionable insights for social impact.

## 1) Project Objective

This project answers:
- Which areas in Delhi face the worst air pollution burden?
- How does risk vary by season and weather?
- Can we predict next-day AQI category per area?
- Which localities should be prioritized for interventions?

## 2) Project Structure


- `notebooks/`: learning notebooks (EDA/modeling)
- `src/`: reusable Python modules
- `app/`: Streamlit dashboard
- `models/`: saved trained model artifacts

## 3) Quick Start

### A) Create environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### B) data (Kaggle + weather blend)

[Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) 
[Delhi weather](https://www.kaggle.com/datasets/mahirkukreja/delhi-weather-data) 
[Open-Meteo Archive](https://open-meteo.com/) so air-quality and weather calendars stay aligned.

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


## 6) Enactus 

Target places to donate/distribute project rahaat. 
Overview:
- **Problem:** Unequal exposure to harmful air in Delhi.
- **Insight:** Data identifies consistently high-risk localities and periods.
- **Action:** Prioritize alerts, school outreach, mask drives, and route timing.
- **Impact:** Better targeting of limited community resources.

## 7) Next Improvements

- Add geospatial ward boundaries and choropleth maps.
- Add time-series models for hourly forecasting.
- Deploy dashboard publicly (Streamlit Cloud/Azure).
- Add intervention tracking metrics.
