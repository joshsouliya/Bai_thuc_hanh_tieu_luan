import re
from pathlib import Path

import cv2
import numpy as np

from .geometry import rectify_plate, row_evidence, split_rows
from .models import MODELS, PlateDetector, PlateOCR
from .types import Detection, Observation, PlateRead

CIVIL_PLATE = re.compile(r"\d{2}[A-Z]{1,2}\d{4,6}")
TOP_ROW = re.compile(r"\d{2}[A-Z]{1,2}\d?")
BOTTOM_ROW = re.compile(r"\d{4,5}")
TOP_SHAPES = ("DDL", "DDLL", "DDLD", "DDLLD")
BOTTOM_SHAPES = ("DDDD", "DDDDD")
SINGLE_SHAPES = tuple("DD" + "L" * letters + "D" * digits for letters in (1, 2) for digits in (4, 5, 6))


def format_valid(lines: tuple[str, ...]) -> bool:
    if len(lines) == 1:
        return CIVIL_PLATE.fullmatch(lines[0]) is not None
    return bool(TOP_ROW.fullmatch(lines[0]) and BOTTOM_ROW.fullmatch(lines[1]))


def read_score(reading: PlateRead, preferred_layout: int) -> float:
    return (
        reading.confidence
        + 0.30 * reading.format_valid
        + 0.09 * (reading.layout == preferred_layout)
        - 0.12 * (not 6 <= len(reading.text) <= 10)
    )


class ALPR:
    def __init__(
        self,
        detector: Path = MODELS / "plate_detector.onnx",
        ocr: Path = MODELS / "plate_ocr.onnx",
        *,
        threshold: float = 0.32,
        threads: int = 3,
        detector_size: int | None = None,
    ):
        cv2.setNumThreads(1)
        self.detector = PlateDetector(detector, threshold, threads, detector_size)
        self.ocr = PlateOCR(ocr, threads)
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return self.detector.detect(frame)

    def recognize(self, frame: np.ndarray, detection: Detection) -> PlateRead:
        flat, raw, rectified = rectify_plate(frame, detection.box, self.clahe)
        ratio = max(flat.shape[1] / flat.shape[0], 0.83 * detection.box.width / detection.box.height)
        split, strength = row_evidence(flat) if ratio < 3.0 else (flat.shape[0] // 2, 0)
        preferred = 2 if ratio <= 2.18 or (ratio < 2.75 and strength > 0.48) else 1

        low, high = np.percentile(flat, (10, 90))
        enhanced = self.clahe.apply(flat)
        adjusted_first = high - low < 90 or high < 145
        primary = enhanced if adjusted_first else flat
        best = self.read_plate(primary, preferred, split, rectified)
        if best.format_valid and best.confidence >= 0.91:
            return best

        alternatives = [(flat if adjusted_first else enhanced, preferred, split, rectified)]
        if rectified:
            raw_split, _ = row_evidence(raw) if preferred == 2 else (raw.shape[0] // 2, 0)
            alternatives.append((raw, preferred, raw_split, False))
        if 1.15 < ratio < 3.05:
            alternatives.append((primary, 3 - preferred, split, rectified))
        for image, layout, cut, deskewed in alternatives:
            candidate = self.read_plate(image, layout, cut, deskewed)
            if read_score(candidate, preferred) > read_score(best, preferred):
                best = candidate
            if best.format_valid and best.confidence >= 0.96 and best.layout == preferred:
                break
        return best

    def read_plate(self, gray: np.ndarray, layout: int, split: int, rectified: bool) -> PlateRead:
        patterns = [SINGLE_SHAPES] if layout == 1 else [TOP_SHAPES, BOTTOM_SHAPES]
        rows = self.ocr.read(split_rows(gray, layout, split), patterns)
        lines = tuple(text for text, _ in rows)
        characters = sum(len(text) for text in lines)
        confidence = sum(len(text) * score for text, score in rows) / max(1, characters)
        if any(not text for text in lines):
            confidence *= 0.5
        return PlateRead(lines, confidence, format_valid(lines), rectified)

    def process(self, frame: np.ndarray) -> list[Observation]:
        return [Observation(detection, self.recognize(frame, detection)) for detection in self.detect(frame)]
