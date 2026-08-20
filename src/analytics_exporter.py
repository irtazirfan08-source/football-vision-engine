import csv
import json
import os
from collections import defaultdict
import numpy as np


class AnalyticsExporter:
    def __init__(self, output_dir: str = "data/output"):
        """
        Collects frame-by-frame player telemetry and exports summary reports in CSV and JSON formats.
        """
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        # Telemetry logs: track_id -> dict of accumulated metrics
        self.player_logs = defaultdict(
            lambda: {
                "team_id": None,
                "speeds": [],
                "total_distance_meters": 0.0,
                "frames_active": 0,
            }
        )

        # Match-wide territory dominance history
        self.t1_dominance_history = []
        self.t2_dominance_history = []

    def log_frame(self, track_id: int, team_id: int, speed_kmh: float, total_dist_m: float):
        """
        Records single-frame player metric states.
        """
        self.player_logs[track_id]["team_id"] = team_id
        self.player_logs[track_id]["speeds"].append(speed_kmh)
        self.player_logs[track_id]["total_distance_meters"] = total_dist_m
        self.player_logs[track_id]["frames_active"] += 1

    def log_territory(self, t1_pct: float, t2_pct: float):
        """
        Records territory dominance for the frame.
        """
        self.t1_dominance_history.append(t1_pct)
        self.t2_dominance_history.append(t2_pct)

    def export_reports(self, fps: int = 30):
        """
        Generates match_telemetry.csv and match_summary.json.
        """
        csv_path = os.path.join(self.output_dir, "match_telemetry.csv")
        json_path = os.path.join(self.output_dir, "match_summary.json")

        # 1. Export CSV Telemetry Table
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Player_ID",
                "Team",
                "Top_Speed_kmh",
                "Avg_Speed_kmh",
                "Total_Distance_Meters",
                "Time_Active_Seconds",
            ])

            for track_id, data in sorted(self.player_logs.items()):
                speeds = data["speeds"]
                top_speed = max(speeds) if len(speeds) > 0 else 0.0
                avg_speed = np.mean(speeds) if len(speeds) > 0 else 0.0
                time_active = round(data["frames_active"] / fps, 1)

                writer.writerow([
                    track_id,
                    f"Team {data['team_id']}",
                    round(top_speed, 2),
                    round(float(avg_speed), 2),
                    data["total_distance_meters"],
                    time_active,
                ])

        # 2. Export JSON Summary Report
        avg_t1_dom = (
            float(np.mean(self.t1_dominance_history))
            if len(self.t1_dominance_history) > 0
            else 50.0
        )
        avg_t2_dom = (
            float(np.mean(self.t2_dominance_history))
            if len(self.t2_dominance_history) > 0
            else 50.0
        )

        summary_data = {
            "match_overview": {
                "total_tracked_players": len(self.player_logs),
                "avg_territory_dominance": {
                    "team_1_blue_pct": round(avg_t1_dom, 1),
                    "team_2_red_pct": round(avg_t2_dom, 1),
                },
            },
            "players": {},
        }

        for track_id, data in self.player_logs.items():
            speeds = data["speeds"]
            top_speed = max(speeds) if len(speeds) > 0 else 0.0
            avg_speed = np.mean(speeds) if len(speeds) > 0 else 0.0

            summary_data["players"][f"player_{track_id}"] = {
                "team": data["team_id"],
                "top_speed_kmh": round(top_speed, 2),
                "avg_speed_kmh": round(float(avg_speed), 2),
                "distance_covered_meters": data["total_distance_meters"],
                "active_duration_seconds": round(data["frames_active"] / fps, 1),
            }

        with open(json_path, mode="w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=4)

        print(f"\n[Analytics Exported]")
        print(f" -> CSV Telemetry: {csv_path}")
        print(f" -> JSON Summary:  {json_path}")