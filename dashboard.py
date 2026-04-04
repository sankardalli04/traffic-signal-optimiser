import streamlit as st
import pandas as pd
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="Traffic Dashboard", layout="wide")

st.title("🚦 Traffic Signal Dashboard")

# 🔄 Auto refresh every 2 seconds
st_autorefresh(interval=2000, key="refresh")

# Read CSV safely
data = pd.read_csv(
    "traffic_log.csv",
    names=["Time", "Lane1", "Lane2", "Lane3", "Lane4", "GreenSignal"],
    on_bad_lines='skip'
)

if data.empty:
    st.warning("No data available")
    st.stop()

data = data.tail(50)

# Convert to numeric
for col in ["Lane1","Lane2","Lane3","Lane4","GreenSignal"]:
    data[col] = pd.to_numeric(data[col], errors='coerce')

data = data.dropna()

latest = data.iloc[-1]

# 🚦 Signal
st.success(f"🚦 Green Signal: Lane {int(latest['GreenSignal'])}")

# 📊 Metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Lane1", int(latest["Lane1"]))
col2.metric("Lane2", int(latest["Lane2"]))
col3.metric("Lane3", int(latest["Lane3"]))
col4.metric("Lane4", int(latest["Lane4"]))

# 📈 Graph
st.line_chart(data.set_index("Time")[["Lane1","Lane2","Lane3","Lane4"]])

# 📋 Table
st.dataframe(data)