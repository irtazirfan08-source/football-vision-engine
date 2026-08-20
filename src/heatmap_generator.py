import os
import cv2
import numpy as np


class HeatmapGenerator:
    def __init__(self, pitch_width: int = 900, pitch_height: int = 600, output_dir: str = "data/output"):
        """
        Generates horizontal high-contrast 2D Gaussian density heatmaps.
        """
        self.width = pitch_width
        self.height = pitch_height
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.team1_coords = []
        self.team2_coords = []

    def log_position(self, team_id: int, pos_2d: tuple, radar_w: int = 480, radar_h: int = 720):
        """
        Maps 2D radar positions into standardized horizontal pitch coordinates.
        """
        rx, ry = pos_2d
        # Normalize and rotate to horizontal pitch dimensions (width=900, height=600)
        norm_x = rx / radar_w
        norm_y = ry / radar_h

        hx = int(norm_y * (self.width - 80) + 40)
        hy = int((1.0 - norm_x) * (self.height - 80) + 40)

        if 0 <= hx < self.width and 0 <= hy < self.height:
            if team_id == 1:
                self.team1_coords.append((hx, hy))
            elif team_id == 2:
                self.team2_coords.append((hx, hy))

    def _draw_horizontal_pitch(self) -> np.ndarray:
        pitch = np.full((self.height, self.width, 3), (30, 110, 30), dtype=np.uint8)

        # Boundary lines
        cv2.rectangle(pitch, (40, 40), (self.width - 40, self.height - 40), (255, 255, 255), 2)
        # Halfway line & Center Circle
        cv2.line(pitch, (self.width // 2, 40), (self.width // 2, self.height - 40), (255, 255, 255), 2)
        cv2.circle(pitch, (self.width // 2, self.height // 2), 65, (255, 255, 255), 2)
        cv2.circle(pitch, (self.width // 2, self.height // 2), 4, (255, 255, 255), -1)

        # Left Penalty Box & Goal
        cv2.rectangle(pitch, (40, self.height // 2 - 130), (180, self.height // 2 + 130), (255, 255, 255), 2)
        cv2.rectangle(pitch, (40, self.height // 2 - 60), (90, self.height // 2 + 60), (255, 255, 255), 2)

        # Right Penalty Box & Goal
        cv2.rectangle(pitch, (self.width - 180, self.height // 2 - 130), (self.width - 40, self.height // 2 + 130), (255, 255, 255), 2)
        cv2.rectangle(pitch, (self.width - 90, self.height // 2 - 60), (self.width - 40, self.height // 2 + 60), (255, 255, 255), 2)

        return pitch

    def _generate_density_map(self, coords: list, title: str, filename: str):
        pitch = self._draw_horizontal_pitch()
        if not coords:
            cv2.imwrite(os.path.join(self.output_dir, filename), pitch)
            return

        # Density accumulation
        density = np.zeros((self.height, self.width), dtype=np.float32)
        for x, y in coords:
            cv2.circle(density, (x, y), 22, 1.0, -1)

        # Multi-scale Gaussian dispersion for radiant heat contours
        density = cv2.GaussianBlur(density, (75, 75), 0)
        max_val = np.max(density)
        if max_val > 0:
            density = density / max_val

        # Boost mid-range intensities to show visible yellow/red thermal peaks
        density = np.power(density, 0.6)

        heatmap_8u = (density * 255).astype(np.uint8)
        color_heatmap = cv2.applyColorMap(heatmap_8u, cv2.COLORMAP_JET)

        # Blend over pitch
        mask = density > 0.08
        output = pitch.copy()
        output[mask] = cv2.addWeighted(pitch[mask], 0.30, color_heatmap[mask], 0.70, 0)

        # Header banner
        cv2.rectangle(output, (0, 0), (self.width, 45), (20, 20, 20), -1)
        cv2.putText(output, title, (25, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        file_path = os.path.join(self.output_dir, filename)
        cv2.imwrite(file_path, output)

    def export_all_heatmaps(self):
        self._generate_density_map(self.team1_coords, "Team 1 (Blue) - Positional Density Heatmap", "team1_heatmap.png")
        self._generate_density_map(self.team2_coords, "Team 2 (Red) - Positional Density Heatmap", "team2_heatmap.png")
        print(f" -> Heatmap Team 1: {os.path.join(self.output_dir, 'team1_heatmap.png')}")
        print(f" -> Heatmap Team 2: {os.path.join(self.output_dir, 'team2_heatmap.png')}")