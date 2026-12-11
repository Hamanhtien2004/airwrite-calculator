"""Segment a single line of handwriting without losing detached operator dots."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]


@dataclass
class Segment:
    """A canvas bounding box (x, y, width, height) and normalized CNN image."""

    box: Box
    image: np.ndarray


def normalize_character(crop_foreground: np.ndarray, dilate: bool = True) -> np.ndarray:
    """Preserve aspect ratio, fit to 20px, pad to 28px, center ink mass.

    Input and output use white ink on black. Dilation happens after scaling,
    making its effect consistent for both large and small writing. A horizontal
    minus remains a thin horizontal line instead of stretching to a square.
    """
    crop = np.asarray(crop_foreground, dtype=np.uint8)
    if crop.ndim != 2:
        raise ValueError("A grayscale foreground crop is required.")
    result = np.zeros((28, 28), dtype=np.uint8)
    ys, xs = np.nonzero(crop)
    if not len(xs):
        return result
    crop = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = crop.shape
    scale = 20.0 / max(height, width)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(crop, (new_width, new_height), interpolation=cv2.INTER_AREA)
    left, top = (28 - new_width) // 2, (28 - new_height) // 2
    result[top:top + new_height, left:left + new_width] = resized
    if dilate:
        result = cv2.dilate(result, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    moments = cv2.moments(result)
    if moments["m00"]:
        # Pixel centers range 0..27; align their center of mass with 13.5.
        shift_x = 13.5 - moments["m10"] / moments["m00"]
        shift_y = 13.5 - moments["m01"] / moments["m00"]
        # A highly asymmetric glyph must keep all its strokes inside the image.
        ink_y, ink_x = np.nonzero(result)
        shift_x = max(-float(ink_x.min()), min(shift_x, float(27 - ink_x.max())))
        shift_y = max(-float(ink_y.min()), min(shift_y, float(27 - ink_y.max())))
        transform = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        result = cv2.warpAffine(result, transform, (28, 28), flags=cv2.INTER_LINEAR)
    return result


def _overlap_fraction(a: Box, b: Box) -> float:
    overlap = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    return max(0, overlap) / float(min(a[2], b[2]))


def _union(a: Box, b: Box) -> Box:
    x, y = min(a[0], b[0]), min(a[1], b[1])
    return x, y, max(a[0] + a[2], b[0] + b[2]) - x, max(a[1] + a[3], b[1] + b[3]) - y


def merge_overlapping_components(boxes: List[Box], overlap_threshold: float = 0.5) -> List[Box]:
    """Merge all components overlapping horizontally by more than 50%.

    Iterate to a fixed point, including non-adjacent boxes. Merely comparing
    neighbors misses a division dot when another component sorts between it and
    its horizontal stroke. Use the smaller component's width as denominator.
    """
    if not 0 <= overlap_threshold <= 1:
        raise ValueError("Overlap threshold must be in [0, 1].")
    merged = sorted(boxes, key=lambda box: box[0])
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                if _overlap_fraction(merged[i], merged[j]) > overlap_threshold:
                    merged[i] = _union(merged[i], merged[j])
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break
    return sorted(merged, key=lambda box: box[0])


def segment_characters(
    canvas_gray: np.ndarray,
    min_area: int = 8,
    overlap_threshold: float = 0.5,
) -> List[Segment]:
    """Read white canvas/black ink into left-to-right 28x28 character images.

    Segmentation precedes dilation to avoid joining neighboring characters.
    Small meaningful dots survive the area filter. One expression must occupy
    a single row with horizontal spacing between neighboring characters.
    """
    canvas = np.asarray(canvas_gray)
    if canvas.ndim == 3:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    if canvas.ndim != 2 or not canvas.size:
        raise ValueError("Expected a nonempty grayscale or BGR canvas.")
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    _, foreground = cv2.threshold(canvas, 200, 255, cv2.THRESH_BINARY_INV)
    count, _, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    boxes: List[Box] = []
    for index in range(1, count):
        x, y, width, height, area = map(int, stats[index])
        if area >= min_area:
            boxes.append((x, y, width, height))
    merged = merge_overlapping_components(boxes, overlap_threshold)
    segments = []
    for x, y, width, height in merged:
        crop = foreground[y:y + height, x:x + width]
        segments.append(Segment((x, y, width, height), normalize_character(crop)))
    return segments
