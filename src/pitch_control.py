import cv2
import numpy as np


class PitchControl:
    def __init__(self, pitch_width: int = 480, pitch_height: int = 720, grid_step: int = 12):
        """
        Computes 2D Voronoi pitch dominance and team territory percentages.
        """
        self.width = pitch_width
        self.height = pitch_height
        self.grid_step = grid_step

        # Generate low-resolution evaluation grid coordinates for real-time performance
        x_coords = np.arange(0, self.width, self.grid_step)
        y_coords = np.arange(0, self.height, self.grid_step)
        self.grid_x, self.grid_y = np.meshgrid(x_coords, y_coords)
        self.grid_points = np.column_stack((self.grid_x.ravel(), self.grid_y.ravel()))

    def compute_pitch_dominance(self, player_positions: list, player_teams: list):
        """
        Assigns each grid cell to the nearest player's team and calculates territory share.
        """
        if len(player_positions) < 2:
            return None, 50.0, 50.0

        players_arr = np.array(player_positions, dtype=np.float32)
        teams_arr = np.array(player_teams)

        # Vectorized Euclidean distance from every grid point to every player
        # Shape: (num_grid_points, num_players)
        diff = self.grid_points[:, np.newaxis, :] - players_arr[np.newaxis, :, :]
        distances = np.linalg.norm(diff, axis=2)

        # Index of closest player for each grid cell
        closest_player_indices = np.argmin(distances, axis=1)
        grid_teams = teams_arr[closest_player_indices]

        # Calculate territory percentage share
        t1_cells = np.count_nonzero(grid_teams == 1)
        t2_cells = np.count_nonzero(grid_teams == 2)
        total = t1_cells + t2_cells

        t1_pct = (t1_cells / total * 100.0) if total > 0 else 50.0
        t2_pct = (t2_cells / total * 100.0) if total > 0 else 50.0

        # Reshape to 2D grid image and upscale to full radar dimensions
        grid_shape = self.grid_x.shape
        t1_mask_grid = (grid_teams == 1).reshape(grid_shape).astype(np.uint8) * 255
        t2_mask_grid = (grid_teams == 2).reshape(grid_shape).astype(np.uint8) * 255

        t1_full = cv2.resize(t1_mask_grid, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        t2_full = cv2.resize(t2_mask_grid, (self.width, self.height), interpolation=cv2.INTER_NEAREST)

        # Build colored territory overlay
        control_overlay = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        control_overlay[t1_full > 0] = (255, 120, 50)  # Blue territory
        control_overlay[t2_full > 0] = (50, 50, 255)   # Red territory

        return control_overlay, round(t1_pct, 1), round(t2_pct, 1)

    def draw_dominance_hud(self, canvas: np.ndarray, t1_pct: float, t2_pct: float) -> np.ndarray:
        """
        Renders a live territory dominance percentage bar at the top of the tactical radar.
        """
        hud_h = 40
        cv2.rectangle(canvas, (10, 10), (self.width - 10, 10 + hud_h), (25, 25, 25), -1)

        # Dominance text
        label_t1 = f"T1 (Blue): {t1_pct}%"
        label_t2 = f"T2 (Red): {t2_pct}%"
        cv2.putText(canvas, label_t1, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 80), 1)
        cv2.putText(canvas, label_t2, (self.width - 165, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 255), 1)

        return canvas