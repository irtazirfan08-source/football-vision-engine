import cv2
import numpy as np
from sklearn.cluster import KMeans


class TeamAssigner:
    def __init__(self):
        self.team_colors = {}
        self.kmeans = None
        self.player_team_dict = {}

    def get_player_jersey_color(self, frame: np.ndarray, bbox: list) -> np.ndarray:
        """
        Extracts the dominant RGB color from the upper half of the player's bounding box.
        """
        x1, y1, x2, y2 = map(int, bbox)

        # Crop the upper half of the detected bounding box (jersey torso area)
        height = y2 - y1
        jersey_crop = frame[y1 : y1 + int(height * 0.5), x1 : x2]

        if jersey_crop.size == 0:
            return np.array([0, 0, 0])

        # Convert crop from BGR to RGB and reshape pixels for clustering
        jersey_rgb = cv2.cvtColor(jersey_crop, cv2.COLOR_BGR2RGB)
        reshaped_pixels = jersey_rgb.reshape(-1, 3)

        # 2-cluster KMeans to isolate jersey color from background/grass bleed
        kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42)
        kmeans.fit(reshaped_pixels)

        # Select the dominant non-background cluster
        labels = kmeans.labels_
        counts = np.bincount(labels)
        dominant_idx = np.argmax(counts)
        return kmeans.cluster_centers_[dominant_idx]

    def fit_teams(self, frame: np.ndarray, detections) -> None:
        """
        Fits 2 team clusters on the collected jersey colors from an initial frame.
        """
        player_colors = []
        for bbox in detections.xyxy:
            color = self.get_player_jersey_color(frame, bbox)
            player_colors.append(color)

        if len(player_colors) < 2:
            return

        # Fit 2 clusters for the two competing teams
        self.kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42)
        self.kmeans.fit(player_colors)

        self.team_colors[1] = self.kmeans.cluster_centers_[0].astype(int)
        self.team_colors[2] = self.kmeans.cluster_centers_[1].astype(int)

    def get_player_team(self, frame: np.ndarray, bbox: list, track_id: int) -> int:
        """
        Returns Team ID (1 or 2) for a given player based on their jersey color.
        """
        if track_id in self.player_team_dict:
            return self.player_team_dict[track_id]

        if self.kmeans is None:
            return 1

        player_color = self.get_player_jersey_color(frame, bbox)
        team_id = int(self.kmeans.predict([player_color])[0]) + 1
        self.player_team_dict[track_id] = team_id
        return team_id