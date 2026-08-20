import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv


class SportsTracker:
    def __init__(self, model_path: str = "yolov8x.pt"):
        """
        Initializes the YOLO object detector and ByteTrack persistent tracker.
        """
        # Load object detection model (downloads weights automatically on first run)
        self.model = YOLO(model_path)

        # Initialize ByteTrack for persistent ID tracking across frames
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=30,
            minimum_matching_threshold=0.8,
            frame_rate=30
        )

    def detect_and_track(self, frame: np.ndarray):
        """
        Runs object detection on a single frame, filters players and the ball,
        and assigns persistent tracking IDs to players.
        """
        # Run YOLO inference (0: person, 32: sports ball in standard COCO dataset)
        results = self.model(frame, conf=0.20, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)

        # Filter out everything except persons (players/referees) and balls
        detections = detections[(detections.class_id == 0) | (detections.class_id == 32)]

        # Separate ball from players
        ball_detections = detections[detections.class_id == 32]
        player_detections = detections[detections.class_id == 0]

        # Update ByteTrack tracker to assign persistent IDs to players
        tracked_players = self.tracker.update_with_detections(player_detections)

        return tracked_players, ball_detections