# Football Vision Engine ⚽📊

A complete end-to-end computer vision and tactical analytics system for football match analysis. The pipeline transforms raw broadcast video into calibrated physical metrics, spatial dominance maps, and tactical telemetry.

## Features
- **Object Detection & Tracking**: Real-time player and ball localization using YOLOv8x and ByteTrack.
- **Team Classification**: Unsupervised K-Means clustering on jersey color distributions.
- **Perspective Homography**: 4-point projective transformation mapping camera view to a 2D top-down pitch canvas ($105\text{m} \times 68\text{m}$).
- **Physical Metrics**: Filtered velocity calculations yielding smoothed running speed ($\text{km/h}$) and cumulative distance covered.
- **Tactical Geometry**: Dynamic Convex Hulls for team compactness and Voronoi spatial dominance partitioning.
- **Analytics Dashboard**: Interactive Streamlit web app displaying telemetry tables, speed distribution charts, and Gaussian positional heatmaps.

## Project Structure
```text
football_vision_engine/
│
├── data/
│   ├── input/               # Input match video footage
│   └── output/              # Annotated videos, CSV logs, JSON summaries, heatmaps
├── src/
│   ├── tracker.py           # YOLOv8x + ByteTrack tracking logic
│   ├── team_assigner.py     # Jersey color K-Means clustering
│   ├── homography.py        # 2D pitch homography transformation
│   ├── metrics_calculator.py# Metric speed (km/h) and distance estimation
│   ├── tactical_analyzer.py # Convex hull compactness & team centroids
│   ├── pitch_control.py     # Voronoi spatial dominance engine
│   ├── analytics_exporter.py# Telemetry exporter (CSV / JSON)
│   └── heatmap_generator.py # 2D Gaussian density spatial heatmaps
├── app.py                   # Streamlit web dashboard
├── main.py                  # Pipeline execution script
├── requirements.txt         # Project dependencies
└── README.md