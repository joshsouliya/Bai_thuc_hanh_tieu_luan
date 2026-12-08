from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def iou(self, other: "Box") -> float:
        width = max(0, min(self.x2, other.x2) - max(self.x1, other.x1))
        height = max(0, min(self.y2, other.y2) - max(self.y1, other.y1))
        intersection = width * height
        union = self.width * self.height + other.width * other.height - intersection
        return intersection / union if union > 0 else 0.0

    def as_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass(frozen=True)
class Detection:
    box: Box
    confidence: float


@dataclass(frozen=True)
class PlateRead:
    lines: tuple[str, ...]
    confidence: float
    format_valid: bool
    rectified: bool

    @property
    def text(self) -> str:
        return "".join(self.lines)

    @property
    def layout(self) -> int:
        return len(self.lines)


@dataclass(frozen=True)
class Observation:
    detection: Detection
    reading: PlateRead
    track_id: int | None = None

    def as_dict(self) -> dict:
        return {
            "bbox": self.detection.box.as_list(),
            "det_confidence": round(self.detection.confidence, 4),
            "text": self.reading.text,
            "lines": list(self.reading.lines),
            "layout": self.reading.layout,
            "ocr_confidence": round(self.reading.confidence, 4),
            "format_valid": self.reading.format_valid,
            "rectified": self.reading.rectified,
            "track_id": self.track_id,
        }
