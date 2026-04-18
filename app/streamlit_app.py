import pandas as pd
import plotly.express as px
import streamlit as st

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))

from config import MASTER_DATASET_FILE, HOTSPOT_SUMMARY_FILE, INTERVENTION_FILE  # noqa: E402


st.set_page_config(page_title="Delhi Air Pollution for Good", layout="wide")
st.title("Delhi Air Pollution: Social Impact Dashboard")
st.caption("Identify hotspots, trends, and priority intervention zones.")

if not MASTER_DATASET_FILE.exists():
    st.error(
        "Processed data not found. Run: python src/fetch_kaggle_delhi.py && python src/data_pipeline.py "
        "(or: python src/generate_sample_data.py && python src/data_pipeline.py)"
    )
    st.stop()

master_df = pd.read_csv(MASTER_DATASET_FILE)
hotspots_df = pd.read_csv(HOTSPOT_SUMMARY_FILE) if HOTSPOT_SUMMARY_FILE.exists() else pd.DataFrame()
priority_df = pd.read_csv(INTERVENTION_FILE) if INTERVENTION_FILE.exists() else pd.DataFrame()

master_df["date"] = pd.to_datetime(master_df["date"])

areas = sorted(master_df["area"].unique().tolist())
selected_areas = st.sidebar.multiselect("Select area(s)", options=areas, default=areas[:4])
if selected_areas:
    filtered = master_df[master_df["area"].isin(selected_areas)].copy()
else:
    filtered = master_df.copy()

col1, col2, col3 = st.columns(3)
col1.metric("Areas", filtered["area"].nunique())
col2.metric("Average AQI", round(filtered["aqi"].mean(), 1))
col3.metric("Poor+ Days", int((filtered["aqi"] > 200).sum()))

st.subheader("AQI Trend by Area")
trend = filtered.groupby(["date", "area"], as_index=False)["aqi"].mean()
fig_trend = px.line(trend, x="date", y="aqi", color="area", title="Daily AQI Trend")
st.plotly_chart(fig_trend, use_container_width=True)

st.subheader("Pollutant Distribution")
pollutant = st.selectbox("Pollutant", ["pm25", "pm10", "no2", "o3"], index=0)
fig_box = px.box(filtered, x="area", y=pollutant, color="area", title=f"{pollutant.upper()} by Area")
st.plotly_chart(fig_box, use_container_width=True)

if not hotspots_df.empty:
    st.subheader("Hotspot Ranking")
    st.dataframe(hotspots_df.round(2), use_container_width=True)

if not priority_df.empty:
    st.subheader("Intervention Priorities")
    st.dataframe(
        priority_df[["area", "priority_score", "recommended_action"]].sort_values("priority_score", ascending=False).round(2),
        use_container_width=True,
    )
