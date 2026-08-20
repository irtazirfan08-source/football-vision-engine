import cv2
import numpy as np


class TacticalAnalyzer:
    def __init__(self):
        pass

    def compute_team_hull_and_centroid(self, positions_2d: list):
        """
        Computes convex hull boundaries and geometric centroid for a team's 2D positions.
        """
        if len(positions_2d) < 3:
            return None, None

        pts = np.array(positions_2d, dtype=np.int32)
        hull = cv2.convexHull(pts)
        centroid = np.mean(pts, axis=0).astype(int)
        return hull, tuple(centroid)

    def draw_tactical_overlays(self, radar_canvas: np.ndarray, team1_pts: list, team2_pts: list) -> np.ndarray:
        """
        Renders semi-transparent team territory hulls and centroid markers on the radar.
        """
        overlay = radar_canvas.copy()

        # Team 1 Shape (Blue Hull)
        if len(team1_pts) >= 3:
            hull1, c1 = self.compute_team_hull_and_centroid(team1_pts)
            if hull1 is not None:
                cv2.fillPoly(overlay, [hull1], (255, 120, 50))
                cv2.drawMarker(radar_canvas, c1, (255, 255, 255), cv2.MARKER_CROSS, 14, 2)

        # Team 2 Shape (Red Hull)
        if len(team2_pts) >= 3:
            hull2, c2 = self.compute_team_hull_and_centroid(team2_pts)
            if hull2 is not None:
                cv2.fillPoly(overlay, [hull2], (50, 50, 255))
                cv2.drawMarker(radar_canvas, c2, (255, 255, 255), cv2.MARKER_CROSS, 14, 2)

        # Alpha blend hull polygons onto radar canvas with 35% opacity
        return cv2.addWeighted(overlay, 0.35, radar_canvas, 0.65, 0)