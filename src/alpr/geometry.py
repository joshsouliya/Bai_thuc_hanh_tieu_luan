import cv2
import numpy as np

from .types import Box


def crop_with_margin(frame: np.ndarray, box: Box) -> tuple[np.ndarray, Box]:
    height, width = frame.shape[:2]
    margin_x = max(2, round(box.width * 0.12))
    margin_y = max(2, round(box.height * 0.18))
    x1, y1 = max(0, box.x1 - margin_x), max(0, box.y1 - margin_y)
    x2, y2 = min(width, box.x2 + margin_x), min(height, box.y2 + margin_y)
    return (
        frame[y1:y2, x1:x2],
        Box(box.x1 - x1, box.y1 - y1, box.x2 - x1, box.y2 - y1),
    )


def order_corners(quad: np.ndarray) -> np.ndarray:
    center = quad.mean(axis=0)
    offsets = quad - center
    order = np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))
    cycle = quad[order]
    return np.roll(cycle, -int(cycle.sum(axis=1).argmin()), axis=0).astype(np.float32)


def locate_quadrilateral(gray: np.ndarray, expected: Box) -> np.ndarray | None:
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(smooth, 35, 110)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    _, brightness = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    bright_solid = cv2.morphologyEx(brightness, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    local = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -6)
    local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    reference_area = expected.width * expected.height
    best, best_score = None, 0.0
    for mask in (edges, brightness, bright_solid, cv2.bitwise_not(brightness), local):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
            if not 0.41 * reference_area <= cv2.contourArea(contour) <= 1.38 * reference_area:
                continue
            hull = cv2.convexHull(contour)
            perimeter = cv2.arcLength(hull, True)
            for epsilon in (0.014, 0.025, 0.04):
                polygon = cv2.approxPolyDP(hull, epsilon * perimeter, True)
                if len(polygon) != 4:
                    continue
                corners = order_corners(polygon.reshape(4, 2))
                x, y, width, height = cv2.boundingRect(corners)
                overlap = expected.iou(Box(x, y, x + width, y + height))
                sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
                if overlap < 0.62 or sides.min() < 9:
                    continue
                if min(sides[0], sides[2]) < 0.53 * max(sides[0], sides[2]):
                    continue
                if min(sides[1], sides[3]) < 0.48 * max(sides[1], sides[3]):
                    continue
                fill = cv2.contourArea(corners) / (width * height)
                score = overlap + 0.12 * fill - epsilon
                if score > best_score:
                    best, best_score = corners, score
    return best


def straighten(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    height, width = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 125)
    segments = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        max(12, width // 5),
        minLineLength=max(12, width // 3),
        maxLineGap=max(3, width // 12),
    )
    if segments is None:
        return gray, False
    dx = segments[:, 0, 2] - segments[:, 0, 0]
    dy = segments[:, 0, 3] - segments[:, 0, 1]
    angles = np.rad2deg(np.arctan2(dy * np.sign(dx), abs(dx)))
    plausible = angles[abs(angles) <= 28]
    if not len(plausible):
        return gray, False
    roll = float(np.median(plausible))
    if abs(roll) < 3 or np.median(abs(plausible - roll)) > 6:
        return gray, False
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), roll, 1)
    extra_y = round(width * abs(np.sin(np.deg2rad(roll))) / 2)
    transform[1, 2] += extra_y
    corrected = cv2.warpAffine(
        gray, transform, (width, height + 2 * extra_y), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return corrected, True


def rectify_plate(frame: np.ndarray, box: Box, clahe: cv2.CLAHE) -> tuple[np.ndarray, np.ndarray, bool]:
    crop, expected = crop_with_margin(frame, box)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # A little context around the detected box preserves glyphs near noisy box edges.
    dx, dy = round(expected.width * 0.025), round(expected.height * 0.035)
    fallback = gray[
        max(0, expected.y1 - dy) : expected.y2 + dy,
        max(0, expected.x1 - dx) : expected.x2 + dx,
    ]
    height, width = gray.shape
    if min(height, width) < 14:
        return fallback, fallback, False
    scale = min(2.0, 320 / max(width, height))
    work = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    scaled_box = Box(*(round(value * scale) for value in expected.as_list()))
    corners = locate_quadrilateral(clahe.apply(work), scaled_box)
    if corners is None:
        rotated, success = straighten(fallback)
        return rotated, fallback, success
    corners /= scale
    center = corners.mean(axis=0)
    corners = center + 1.035 * (corners - center)
    edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    warp_w, warp_h = max(edges[0], edges[2]), max(edges[1], edges[3])
    # Enlarge small plates during the warp and cap the working resolution.
    factor = min(2.0, 480 / max(warp_w, warp_h))
    out_w, out_h = max(4, round(warp_w * factor)), max(4, round(warp_h * factor))
    target = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    homography = cv2.getPerspectiveTransform(corners, target)
    flat = cv2.warpPerspective(
        gray, homography, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return flat, fallback, True


def row_evidence(gray: np.ndarray) -> tuple[int, float]:
    """Return the estimated gap and strength of a pair of horizontal glyph bands."""
    height, width = gray.shape
    size = max(11, min(41, (height // 3) | 1))
    mode = cv2.THRESH_BINARY_INV if np.median(gray) >= 100 else cv2.THRESH_BINARY
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, size, 9 if mode else -9)
    ink[:, : max(1, width // 16)] = 0
    ink[:, -max(1, width // 16) :] = 0
    ink[: max(1, height // 9)] = 0
    ink[-max(1, height // 11) :] = 0
    projection = (ink > 0).mean(axis=1).astype(np.float32)
    projection = cv2.blur(projection[:, None], (1, max(3, (height // 20) | 1))).ravel()
    start, end = round(0.37 * height), max(round(0.63 * height), 1)
    if start >= end:
        return height // 2, 0.0
    indices = np.arange(start, end)
    split = int(indices[(projection[start:end] + 0.22 * abs(indices / height - 0.50)).argmin()])
    peak = min(float(projection[:split].max(initial=0)), float(projection[split:].max(initial=0)))
    strength = max(0.0, 1 - float(projection[split]) / peak) if peak >= 0.09 else 0.0
    return split, strength


def split_rows(gray: np.ndarray, count: int, split: int) -> list[np.ndarray]:
    height, width = gray.shape
    side = round(width * 0.025)
    top, bottom = round(height * 0.035), height - round(height * 0.045)
    trimmed = gray[top:bottom, side : width - side]
    if count == 1:
        return [trimmed]
    cut = min(len(trimmed) - 1, max(1, split - top))
    return [trimmed[:cut], trimmed[cut:]]
