import cv2
import numpy as np


class PitchHomography:
    def __init__(self, pitch_width: int = 500, pitch_height: int = 700):
        """
        Standard 2D top-down tactical pitch canvas dimensions.
        """
        self.pitch_width = pitch_width
        self.pitch_height = pitch_height
        self.H = None

    def set_manual_homography_points(self, src_points: list, dst_points: list):
        """
        Calculates the 3x3 homography transformation matrix from 4 camera keypoints
        to 4 corresponding 2D pitch coordinates.
        """
        src = np.array(src_points, dtype=np.float32)
        dst = np.array(dst_points, dtype=np.float32)
        self.H, _ = cv2.findHomography(src, dst, cv2.RANSAC)

    def transform_point(self, point: tuple) -> tuple:
        """
        Projects a camera pixel coordinate (player feet) onto the 2D top-down pitch.
        """
        if self.H is None:
            return (0, 0)

        pt = np.array([[[point[0], point[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.H)
        x_proj = int(transformed[0][0][0])
        y_proj = int(transformed[0][0][1])

        # Clamp points strictly inside canvas dimensions
        x_proj = max(10, min(self.pitch_width - 10, x_proj))
        y_proj = max(10, min(self.pitch_height - 10, y_proj))
        return (x_proj, y_proj)

    def draw_2d_radar(self, tracked_players, ball_detections, team_assigner, frame_bgr) -> np.ndarray:
        """
        Draws the pitch markings and places color-coded player and ball dots.
        """
        # Create tactical green pitch canvas
        radar = np.zeros((self.pitch_height, self.pitch_width, 3), dtype=np.uint8)
        radar[:] = (34, 139, 34)  # Pitch Green

        # Draw pitch boundaries & midfield
        cv2.rectangle(radar, (20, 20), (self.pitch_width - 20, self.pitch_height - 20), (255, 255, 255), 2)
        cv2.line(radar, (20, self.pitch_height // 2), (self.pitch_width - 20, self.pitch_height // 2), (255, 255, 255), 2)
        cv2.circle(radar, (self.pitch_width // 2, self.pitch_height // 2), 50, (255, 255, 255), 2)

        # Plot tracked players on 2D radar
        if tracked_players.tracker_id is not None:
            for bbox, track_id in zip(tracked_players.xyxy, tracked_players.tracker_id):
                # Contact point: bottom-center of bounding box
                feet_x = (bbox[0] + bbox[2]) / 2
                feet_y = bbox[3]

                pos_2d = self.transform_point((feet_x, feet_y))
                team_id = team_assigner.get_player_team(frame_bgr, bbox, track_id)

                # Team 1: Blue, Team 2: Red
                color = (255, 50, 50) if team_id == 1 else (50, 50, 255)
                cv2.circle(radar, pos_2d, 7, color, -1)
                cv2.putText(
                    radar,
                    str(track_id),
                    (pos_2d[0] - 4, pos_2d[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 255),
                    1,
                )

        # Plot ball on 2D radar (Yellow dot)
        if len(ball_detections) > 0:
            ball_bbox = ball_detections.xyxy[0]
            ball_x = (ball_bbox[0] + ball_bbox[2]) / 2
            ball_y = ball_bbox[3]
            ball_2d = self.transform_point((ball_x, ball_y))
            cv2.circle(radar, ball_2d, 5, (0, 255, 255), -1)

        return radar