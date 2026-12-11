"""Blue-marker tracking and explicit multi-stroke recording.

Coordinates stay in the camera's coordinate system. Flip a camera frame before
passing it to ``track`` when a mirrored, writing-friendly view is required.
"""

import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

Point = Tuple[int, int]
Line = Tuple[Point, Point]


class MarkerTracker:
    """Track the largest blue contour within the permitted marker area.

    ``last_mask`` is available for a calibration preview. EMA smoothing resets
    whenever detection is lost, so a returning marker cannot pull the next
    stroke toward its previous location.
    """

    def __init__(
        self,
        lower: Sequence[int] = (95, 120, 70),
        upper: Sequence[int] = (130, 255, 255),
        min_area: float = 150,
        max_area: float = 3000,
        alpha: float = 0.65,
    ) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("EMA alpha must be in (0, 1].")
        if not 0 <= min_area < max_area:
            raise ValueError("Marker area bounds must be ordered and nonnegative.")
        self.min_area = float(min_area)
        self.max_area = float(max_area)
        self.alpha = float(alpha)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.last_mask: Optional[np.ndarray] = None
        self.raw_point: Optional[Point] = None
        self.area = 0.0
        self._smooth: Optional[Tuple[float, float]] = None
        self.set_hsv(lower, upper)

    def set_hsv(self, lower: Sequence[int], upper: Sequence[int]) -> None:
        """Set inclusive OpenCV HSV bounds (H: 0..179; S/V: 0..255)."""
        lo, hi = tuple(lower), tuple(upper)
        if len(lo) != 3 or len(hi) != 3:
            raise ValueError("HSV bounds must each contain H, S and V.")
        for index, limit in enumerate((179, 255, 255)):
            if not 0 <= lo[index] <= hi[index] <= limit:
                raise ValueError("HSV lower bounds must not exceed upper bounds.")
        self.lower = np.array(lo, dtype=np.uint8)
        self.upper = np.array(hi, dtype=np.uint8)
        self.reset()

    def reset(self) -> None:
        self._smooth = None
        self.raw_point = None
        self.area = 0.0

    def track(self, frame_bgr: np.ndarray) -> Optional[Point]:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Expected a BGR camera frame with three channels.")
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        self.last_mask = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [
            contour for contour in contours
            if self.min_area < cv2.contourArea(contour) < self.max_area
        ]
        if not valid:
            self.reset()
            return None
        contour = max(valid, key=cv2.contourArea)
        moments = cv2.moments(contour)
        if not moments["m00"]:
            self.reset()
            return None
        self.area = float(cv2.contourArea(contour))
        x, y = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        self.raw_point = (round(x), round(y))
        if self._smooth is None:
            self._smooth = (x, y)
        else:
            a = self.alpha
            self._smooth = (
                a * x + (1 - a) * self._smooth[0],
                a * y + (1 - a) * self._smooth[1],
            )
        return (round(self._smooth[0]), round(self._smooth[1]))


class StrokeRecorder:
    """Keep separate strokes and emit only the new segment for fast rendering.

    Call ``set_paused(True)`` while Space/P is held. On marker loss, call
    ``update(None)`` for every frame. Loss longer than ``lost_timeout`` ends the
    stroke; shorter interruptions tolerate a single missed camera detection.
    A first point emits ``(point, point)`` so single-point division dots render.
    ``full`` stops accumulation at a bounded number of points until Clear.
    """

    def __init__(self, lost_timeout: float = 0.35, max_points: int = 30000) -> None:
        if lost_timeout <= 0 or max_points < 1:
            raise ValueError("Stroke timeout and capacity must be positive.")
        self.lost_timeout = float(lost_timeout)
        self.max_points = int(max_points)
        self.paused = False
        self.strokes: List[List[Point]] = []
        self._current: Optional[List[Point]] = None
        self._last_seen: Optional[float] = None
        self.point_count = 0

    @property
    def full(self) -> bool:
        return self.point_count >= self.max_points

    def end_stroke(self) -> None:
        self._current = None
        self._last_seen = None

    def set_paused(self, paused: bool) -> None:
        paused = bool(paused)
        if paused != self.paused:
            self.end_stroke()
        self.paused = paused

    def clear(self) -> None:
        self.strokes.clear()
        self._current = None
        self._last_seen = None
        self.point_count = 0

    def update(self, point: Optional[Point], now: Optional[float] = None) -> Optional[Line]:
        timestamp = time.monotonic() if now is None else float(now)
        if self.paused or self.full:
            self.end_stroke()
            return None
        if self._last_seen is not None and timestamp - self._last_seen > self.lost_timeout:
            self.end_stroke()
        if point is None:
            return None
        current_point = (int(point[0]), int(point[1]))
        self._last_seen = timestamp
        if self._current is None:
            self._current = []
            self.strokes.append(self._current)
        previous = self._current[-1] if self._current else current_point
        if self._current and current_point == previous:
            return None
        self._current.append(current_point)
        self.point_count += 1
        return previous, current_point
