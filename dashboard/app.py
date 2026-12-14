from pathlib import Path
import pandas as pd
import streamlit as st

PREDICTIONS = Path(__file__).resolve().parent.parent / "data/processed/test_predictions.csv"
st.set_page_config(page_title="NYC Bus Ridership Forecast", layout="wide")
st.title("NYC Bus Ridership Forecasting")
st.caption("Historical MTA estimated boardings and held-out model predictions")

if not PREDICTIONS.exists():
    st.warning("Run the download and training scripts first.")
    st.stop()

df = pd.read_csv(PREDICTIONS, parse_dates=["transit_timestamp"])
routes = sorted(df["route"].unique())
route = st.selectbox("Bus route", routes)
data = df[df["route"] == route].sort_values("transit_timestamp")
c1, c2 = st.columns(2)
c1.metric("Average actual hourly boardings", f"{data['boardings'].mean():,.1f}")
c2.metric("Peak actual hourly boardings", f"{data['boardings'].max():,.0f}")
st.line_chart(data.set_index("transit_timestamp")[["boardings", "baseline", "prediction"]])
st.subheader("Expected peak hours")
peak = (data.assign(hour=data["transit_timestamp"].dt.hour)
            .groupby("hour")["prediction"].mean()
            .sort_values(ascending=False).head(5))
st.bar_chart(peak)
