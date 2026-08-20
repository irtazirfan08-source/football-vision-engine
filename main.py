import os
import cv2
import numpy as np
from src.tracker import SportsTracker
from src.team_assigner import TeamAssigner
from src.homography import PitchHomography
from src.metrics_calculator import MetricsCalculator
from src.tactical_analyzer import TacticalAnalyzer
from src.pitch_control import PitchControl
from src.analytics_exporter import AnalyticsExporter
from src.heatmap_generator import HeatmapGenerator


def process_match_video(input_path: str, output_path: str):
    if not os.path.exists(input_path):
        print(f"Error: Input video '{input_path}' not found!")
        return

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {input_path}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Loaded video: {width}x{height} @ {fps} FPS ({total_frames} total frames)")

    tracker = SportsTracker(model_path="yolov8x.pt")
    team_assigner = TeamAssigner()
    radar_width = 480
    pitch_engine = PitchHomography(pitch_width=radar_width, pitch_height=height)
    metrics = MetricsCalculator(fps=fps, max_realistic_speed_kmh=36.0)
    tactical_engine = TacticalAnalyzer()
    pitch_control_engine = PitchControl(pitch_width=radar_width, pitch_height=height, grid_step=12)
    analytics = AnalyticsExporter(output_dir="data/output")
    heatmap_engine = HeatmapGenerator(pitch_width=radar_width, pitch_height=height, output_dir="data/output")

    camera_src = [
        [int(width * 0.15), int(height * 0.4)],
        [int(width * 0.85), int(height * 0.4)],
        [int(width * 0.95), int(height * 0.9)],
        [int(width * 0.05), int(height * 0.9)],
    ]
    radar_dst = [
        [30, 30],
        [radar_width - 30, 30],
        [radar_width - 30, height - 30],
        [30, height - 30],
    ]
    pitch_engine.set_manual_homography_points(camera_src, radar_dst)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out_width = width + radar_width
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_width, height))

    frame_count = 0
    teams_initialized = False

    print("Running vision engine, telemetry, and spatial logging...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        tracked_players, ball_detections = tracker.detect_and_track(frame)

        if not teams_initialized and len(tracked_players) >= 4:
            team_assigner.fit_teams(frame, tracked_players)
            teams_initialized = True

        annotated_frame = frame.copy()
        all_positions_2d = []
        all_player_teams = []
        team1_positions = []
        team2_positions = []

        if tracked_players.tracker_id is not None:
            for bbox, track_id in zip(tracked_players.xyxy, tracked_players.tracker_id):
                team_id = team_assigner.get_player_team(frame, bbox, track_id)
                ring_color = (255, 80, 80) if team_id == 1 else (80, 80, 255)

                feet_x = int((bbox[0] + bbox[2]) / 2)
                feet_y = int(bbox[3])
                pos_2d = pitch_engine.transform_point((feet_x, feet_y))

                all_positions_2d.append(pos_2d)
                all_player_teams.append(team_id)
                heatmap_engine.log_position(team_id, pos_2d, radar_w=radar_width, radar_h=height)
                if team_id == 1:
                    team1_positions.append(pos_2d)
                else:
                    team2_positions.append(pos_2d)

                speed_kmh, total_dist_m = metrics.update(track_id, pos_2d)
                analytics.log_frame(track_id, team_id, speed_kmh, total_dist_m)

                cv2.ellipse(annotated_frame, (feet_x, feet_y), (16, 7), 0, 0, 360, ring_color, 2)
                tag_x = int(bbox[0])
                tag_y = max(20, int(bbox[1]) - 10)
                cv2.rectangle(annotated_frame, (tag_x, tag_y - 18), (tag_x + 120, tag_y + 4), (20, 20, 20), -1)
                cv2.putText(
                    annotated_frame,
                    f"#{track_id} T{team_id} | {speed_kmh}km/h",
                    (tag_x + 4, tag_y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 255),
                    1,
                )

        radar_canvas = pitch_engine.draw_2d_radar(tracked_players, ball_detections, team_assigner, frame)

        voronoi_overlay, t1_pct, t2_pct = pitch_control_engine.compute_pitch_dominance(
            all_positions_2d, all_player_teams
        )
        if voronoi_overlay is not None:
            radar_canvas = cv2.addWeighted(voronoi_overlay, 0.25, radar_canvas, 0.75, 0)
        analytics.log_territory(t1_pct, t2_pct)

        radar_canvas = tactical_engine.draw_tactical_overlays(radar_canvas, team1_positions, team2_positions)
        radar_canvas = pitch_control_engine.draw_dominance_hud(radar_canvas, t1_pct, t2_pct)

        combined_view = np.hstack((annotated_frame, radar_canvas))
        out.write(combined_view)

        frame_count += 1
        if frame_count % 30 == 0 or frame_count == total_frames:
            print(f"Processed: {frame_count}/{total_frames} frames ({(frame_count / total_frames) * 100:.1f}%)")

    cap.release()
    out.release()

    analytics.export_reports(fps=fps)
    heatmap_engine.export_all_heatmaps()
    print(f"Video saved to: {output_path}")


if __name__ == "__main__":
    process_match_video(
        input_path="data/input/match_sample.mp4",
        output_path="data/output/radar_annotated_match.avi",
    )