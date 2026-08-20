from collections import defaultdict, deque
import numpy as np


class MetricsCalculator:
    def __init__(self, fps: int = 30, max_realistic_speed_kmh: float = 36.0):
        """
        Calibrated metrics engine using standard pitch dimensions (105m x 68m)
        and outlier filtering for realistic physical speeds.
        """
        self.fps = fps
        self.max_speed = max_realistic_speed_kmh
        
        # Scale: Radar pitch is 420x660 px active area for a 68m x 105m pitch (~6.25 px/meter)
        self.px_to_meter_x = 68.0 / 420.0
        self.px_to_meter_y = 105.0 / 660.0

        self.position_history = defaultdict(lambda: deque(maxlen=7))
        self.speed_history = defaultdict(lambda: deque(maxlen=5))
        self.total_distance = defaultdict(float)

    def update(self, track_id: int, position_2d: tuple) -> tuple:
        history = self.position_history[track_id]
        history.append(position_2d)

        if len(history) < 2:
            return 0.0, round(self.total_distance[track_id], 1)

        # Compute metric displacement between consecutive frames
        dx = (history[-1][0] - history[-2][0]) * self.px_to_meter_x
        dy = (history[-1][1] - history[-2][1]) * self.px_to_meter_y
        dist_m = np.sqrt(dx**2 + dy**2)

        # Raw velocity
        speed_mps = dist_m * self.fps
        raw_speed_kmh = speed_mps * 3.6

        # Filter noise and clamp to human athletic maximum (36 km/h)
        if 0.08 < dist_m < 2.5:
            self.total_distance[track_id] += dist_m

        if raw_speed_kmh <= self.max_speed:
            self.speed_history[track_id].append(raw_speed_kmh)
        else:
            self.speed_history[track_id].append(self.max_speed if len(self.speed_history[track_id]) == 0 else self.speed_history[track_id][-1])

        smoothed_speed = float(np.mean(self.speed_history[track_id])) if self.speed_history[track_id] else 0.0
        return round(smoothed_speed, 1), round(self.total_distance[track_id], 1)