import csv
import platform
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import onnxruntime

from .media import Latency, read_image
from .models import normalize
from .pipeline import ALPR
from .types import Box, Observation


@dataclass(frozen=True)
class Label:
    box: Box
    text: str
    layout: int
    subset: str


@dataclass
class Scores:
    plates: int = 0
    detected: int = 0
    exact: int = 0
    layout_correct: int = 0
    joint_correct: int = 0
    edit_distance: int = 0
    characters: int = 0

    def count(self, label: Label, observation: Observation | None) -> None:
        text = observation.reading.text if observation else ""
        exact = text == label.text
        layout = observation is not None and observation.reading.layout == label.layout
        self.plates += 1
        self.detected += observation is not None
        self.exact += exact
        self.layout_correct += layout
        self.joint_correct += exact and layout
        self.edit_distance += edit_distance(text, label.text)
        self.characters += len(label.text)

    def report(self) -> dict:
        return {
            "plates": self.plates,
            "detected": self.detected,
            "exact": self.exact,
            "layout_correct": self.layout_correct,
            "joint_correct": self.joint_correct,
            "detection_recall": proportion(self.detected, self.plates),
            "exact_match": proportion(self.exact, self.plates),
            "layout_accuracy": proportion(self.layout_correct, self.plates),
            "joint_accuracy": proportion(self.joint_correct, self.plates),
            "ocr_exact_on_detected": proportion(self.exact, self.detected),
            "cer": proportion(self.edit_distance, self.characters),
        }


def proportion(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def edit_distance(left: str, right: str) -> int:
    prior = list(range(len(right) + 1))
    for index, a in enumerate(left, 1):
        current = [index]
        for j, b in enumerate(right, 1):
            current.append(min(prior[j] + 1, current[-1] + 1, prior[j - 1] + (a != b)))
        prior = current
    return prior[-1]


def load_annotations(path: Path) -> dict[Path, list[Label]]:
    images: dict[Path, list[Label]] = defaultdict(list)
    fields = {"image", "x1", "y1", "x2", "y2", "text", "layout"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError(f"Required annotation columns: {', '.join(sorted(fields))}")
        for index, row in enumerate(reader, 2):
            try:
                if not row["image"]:
                    raise ValueError("Missing image path")
                image_path = (path.parent / row["image"]).resolve()
                labels = images[image_path]
                if all(row[key] == "" for key in fields - {"image"}):
                    continue
                box = Box(*(int(row[key]) for key in ("x1", "y1", "x2", "y2")))
                layout = int(row["layout"])
                text = normalize(row["text"])
                if min(box.x1, box.y1) < 0 or min(box.width, box.height) <= 0 or not text or layout not in (1, 2):
                    raise ValueError("Invalid box, layout, or plate text")
                labels.append(Label(box, text, layout, row.get("subset") or "unspecified"))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}, row {index}: {exc}") from exc
    if not any(images.values()):
        raise ValueError("Annotations must contain at least one labeled plate.")
    return images


def match_boxes(labels: list[Label], predictions: list[Observation], threshold: float) -> dict[int, int]:
    pairs = [
        (label.box.iou(prediction.detection.box), target, candidate)
        for target, label in enumerate(labels)
        for candidate, prediction in enumerate(predictions)
    ]
    matched, used = {}, set()
    for overlap, target, candidate in sorted(pairs, reverse=True):
        if overlap < threshold:
            break
        if target not in matched and candidate not in used:
            matched[target] = candidate
            used.add(candidate)
    return matched


def evaluate(pipeline: ALPR, annotations: Path, iou: float, warmup: int) -> tuple[dict, list[dict]]:
    images = load_annotations(annotations)
    first = read_image(next(iter(images)))
    for _ in range(warmup):
        pipeline.process(first)
    total = Scores()
    layouts: dict[int, Scores] = defaultdict(Scores)
    subsets: dict[str, Scores] = defaultdict(Scores)
    latency = Latency()
    details = []
    predicted = false_positives = rectified = 0
    for path, labels in images.items():
        frame = read_image(path)
        height, width = frame.shape[:2]
        if any(label.box.x2 > width or label.box.y2 > height for label in labels):
            raise ValueError(f"Annotation extends outside image: {path}")
        start = time.perf_counter()
        predictions = pipeline.process(frame)
        latency.add((time.perf_counter() - start) * 1000)
        matches = match_boxes(labels, predictions, iou)
        predicted += len(predictions)
        false_positives += len(predictions) - len(matches)
        rectified += sum(item.reading.rectified for item in predictions)
        for index, label in enumerate(labels):
            observation = predictions[matches[index]] if index in matches else None
            for group in (total, layouts[label.layout], subsets[label.subset]):
                group.count(label, observation)
            details.append(
                {
                    "image": str(path),
                    "ground_truth": label.text,
                    "ground_truth_bbox": label.box.as_list(),
                    "ground_truth_layout": label.layout,
                    "subset": label.subset,
                    "prediction": observation.as_dict() if observation else None,
                }
            )

    report = {
        "images": len(images),
        "iou_threshold": iou,
        "warmup_frames": warmup,
        "predicted_boxes": predicted,
        "unmatched_predictions": false_positives,
        "detection_precision": proportion(total.detected, predicted),
        "rectified_predictions": rectified,
        "overall": total.report(),
        "by_layout": {str(key): group.report() for key, group in sorted(layouts.items())},
        "by_subset": {key: group.report() for key, group in sorted(subsets.items())},
        "performance": latency.report(),
        "runtime": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "onnxruntime": onnxruntime.__version__,
            "provider": "CPUExecutionProvider",
        },
    }
    return report, details
