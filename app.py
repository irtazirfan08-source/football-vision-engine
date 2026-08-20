import os
import json
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Football Vision Engine | Tactical Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("⚽ Football Vision Engine — Match Intelligence Dashboard")
st.markdown("Automated Multi-Object Tracking, Physical Telemetry, and Tactical Space Dominance.")

# Sidebar Information
st.sidebar.header("Match Control Panel")
input_video_path = "data/input/match_sample.mp4"
output_video_path = "data/output/radar_annotated_match.avi"
csv_path = "data/output/match_telemetry.csv"
json_path = "data/output/match_summary.json"
t1_heatmap_path = "data/output/team1_heatmap.png"
t2_heatmap_path = "data/output/team2_heatmap.png"

# Match KPI Cards
if os.path.exists(json_path) and os.path.exists(csv_path):
    with open(json_path, "r", encoding="utf-8") as f:
        summary_data = json.load(f)

    df_telemetry = pd.read_csv(csv_path)

    overview = summary_data.get("match_overview", {})
    t1_dom = overview.get("avg_territory_dominance", {}).get("team_1_blue_pct", 50.0)
    t2_dom = overview.get("avg_territory_dominance", {}).get("team_2_red_pct", 50.0)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tracked Players", len(df_telemetry))
    col2.metric("T1 (Blue) Dominance", f"{t1_dom}%")
    col3.metric("T2 (Red) Dominance", f"{t2_dom}%")
    col4.metric("Top Sprint Recorded", f"{df_telemetry['Top_Speed_kmh'].max()} km/h")

    st.markdown("---")

    # Tabs for Visual Exploration
    tab1, tab2, tab3 = st.tabs(["📊 Physical Telemetry", "🔥 Positional Heatmaps", "🎥 Tactical Video Feed"])

    with tab1:
        st.subheader("Player Performance & Distance Breakdown")
        st.dataframe(
            df_telemetry.sort_values(by="Total_Distance_Meters", ascending=False),
            use_container_width=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.bar_chart(data=df_telemetry, x="Player_ID", y="Top_Speed_kmh", color="Team")
        with col_b:
            st.bar_chart(data=df_telemetry, x="Player_ID", y="Total_Distance_Meters", color="Team")

    with tab2:
        st.subheader("Tactical Heatmaps by Team")
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            if os.path.exists(t1_heatmap_path):
                st.image(Image.open(t1_heatmap_path), caption="Team 1 (Blue) Spatial Distribution", use_container_width=True)
        with col_t2:
            if os.path.exists(t2_heatmap_path):
                st.image(Image.open(t2_heatmap_path), caption="Team 2 (Red) Spatial Distribution", use_container_width=True)

    with tab3:
        st.subheader("Dual-View Tactical Processing")
        st.info("Run `python main.py` to regenerate match telemetry and updated video overlays.")
        if os.path.exists(output_video_path):
            st.success(f"Video ready at `{output_video_path}`. Playable via local player or OpenCV viewer.")
else:
    st.warning("No analytics files found. Please run `python main.py` first to generate match data.")