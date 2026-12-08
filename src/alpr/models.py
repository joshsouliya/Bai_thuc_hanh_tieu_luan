import math
import re
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .types import Box, Detection

MODELS = Path(__file__).resolve().parents[2] / "models"


def open_model(path: Path, threads: int) -> ort.InferenceSession:
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}. See the weights section in README.md.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    try:
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError(f"Cannot load ONNX model {path}: {exc}") from exc


class PlateDetector:
    """One-class Ultralytics YOLO detection head, exported without NMS."""

    def __init__(self, path: Path, threshold: float, threads: int, size: int | None = None):
        self.session = open_model(path, threads)
        model_input = self.session.get_inputs()[0]
        output = self.session.get_outputs()[0]
        if len(model_input.shape) != 4 or model_input.shape[1] != 3 or len(output.shape) != 3:
            raise ValueError("Expected YOLO NCHW input and raw [1, 5, N] output.")
        if isinstance(output.shape[1], int) and output.shape[1] != 5:
            raise ValueError("Export a one-class YOLOv8/YOLO11 detector with nms=False.")
        self.input_name = model_input.name
        height, width = model_input.shape[2:]
        if isinstance(height, int) and isinstance(width, int):
            if size is not None and (height, width) != (size, size):
                raise ValueError(f"The detector has fixed input size {width}x{height}.")
            self.height, self.width = height, width
        else:
            self.height = self.width = size or 416
        self.threshold = threshold

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        ratio = min(self.width / width, self.height / height)
        resized_w = max(1, round(width * ratio))
        resized_h = max(1, round(height * ratio))
        pad_x, pad_y = (self.width - resized_w) // 2, (self.height - resized_h) // 2
        tensor = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.height, self.width, 3), 114, np.uint8)
        canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = tensor
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)
        raw = self.session.run(None, {self.input_name: blob})[0]
        if raw.ndim != 3 or raw.shape[1] != 5:
            raise ValueError(f"Expected raw YOLO output [1, 5, N], got {raw.shape}.")
        candidates = raw[0, :, raw[0, 4] >= self.threshold]
        if not len(candidates):
            return []
        center_x, center_y, box_w, box_h, scores = candidates.T
        scale_x, scale_y = resized_w / width, resized_h / height
        left = np.clip((center_x - box_w / 2 - pad_x) / scale_x, 0, width)
        top = np.clip((center_y - box_h / 2 - pad_y) / scale_y, 0, height)
        right = np.clip((center_x + box_w / 2 - pad_x) / scale_x, 0, width)
        bottom = np.clip((center_y + box_h / 2 - pad_y) / scale_y, 0, height)
        boxes = [
            Box(math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))
            for x1, y1, x2, y2 in zip(left, top, right, bottom)
        ]
        valid = [(box, float(score)) for box, score in zip(boxes, scores) if min(box.width, box.height) >= 4]
        if not valid:
            return []
        xywh = [(box.x1, box.y1, box.width, box.height) for box, _ in valid]
        kept = cv2.dnn.NMSBoxes(xywh, [score for _, score in valid], self.threshold, 0.45)
        return [Detection(*valid[index]) for index in np.asarray(kept).ravel()[:25]]


def normalize(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


class PlateOCR:
    """Batched PP-OCRv4 English recognition with CTC greedy decoding."""

    def __init__(self, path: Path, threads: int):
        self.session = open_model(path, threads)
        model_input = self.session.get_inputs()[0]
        if len(model_input.shape) != 4 or model_input.shape[1:3] != [3, 48]:
            raise ValueError("Expected an English PP-OCRv4 export with NCHW [N, 3, 48, W] input.")
        self.input_name = model_input.name
        characters = self.session.get_modelmeta().custom_metadata_map.get("character")
        if not characters:
            raise ValueError("The OCR model must contain the character dictionary in ONNX metadata.")
        # PaddleOCR's use_space_char adds one class after the export's dictionary.
        self.characters = ["", *characters.splitlines(), " "]
        self.ascii = [normalize(char) for char in self.characters]
        self.digits = np.asarray([index for index, char in enumerate(self.ascii) if char.isdigit()])
        self.letters = np.asarray([index for index, char in enumerate(self.ascii) if char.isalpha()])

    def read(self, rows: list[np.ndarray], patterns: list[tuple[str, ...]]) -> list[tuple[str, float]]:
        widths = [min(480, max(8, math.ceil(48 * row.shape[1] / row.shape[0]))) for row in rows]
        batch_width = max(64, math.ceil(max(widths) / 32) * 32)
        batch = np.zeros((len(rows), 3, 48, batch_width), np.float32)
        for index, (row, width) in enumerate(zip(rows, widths)):
            resized = cv2.resize(row, (width, 48), interpolation=cv2.INTER_LINEAR)
            batch[index, :, :, :width] = resized.astype(np.float32) / 127.5 - 1
        scores = self.session.run(None, {self.input_name: batch})[0]
        if scores.ndim != 3 or scores.shape[-1] not in (len(self.characters), len(self.characters) - 1):
            raise ValueError(f"Unexpected OCR output shape: {scores.shape}.")
        return [self.decode(sample, shapes) for sample, shapes in zip(scores, patterns)]

    def decode(self, sample: np.ndarray, patterns: tuple[str, ...]) -> tuple[str, float]:
        ids = sample.argmax(axis=1)
        boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
        glyphs, likelihoods = [], []
        for start, end in pairwise(boundaries):
            char = self.ascii[ids[start]]
            if char:
                glyphs.append(char)
                likelihoods.append(sample[start:end].max(axis=0))
        raw = "".join(glyphs)
        if not raw:
            return "", 0.0
        best_scores = np.asarray([row.max() for row in likelihoods])
        best = (raw, float(best_scores.mean()))
        raw_shape = "".join("D" if glyph.isdigit() else "L" for glyph in glyphs)
        if raw_shape in patterns:
            return best
        # Correct a single digit/letter confusion only when the model also
        # predicts the alternative at that position with reasonable probability.
        corrected = []
        for pattern in patterns:
            if len(pattern) != len(raw_shape):
                continue
            changes = [index for index, pair in enumerate(zip(pattern, raw_shape)) if pair[0] != pair[1]]
            if len(changes) != 1:
                continue
            index = changes[0]
            allowed = self.digits if pattern[index] == "D" else self.letters
            scores = likelihoods[index]
            alternative = allowed[scores[allowed].argmax()]
            alternative_score = float(scores[alternative])
            if alternative_score >= max(0.035, 0.08 * best_scores[index]):
                text = raw[:index] + self.ascii[alternative] + raw[index + 1 :]
                confidence = float((best_scores.sum() - best_scores[index] + alternative_score) / len(raw))
                corrected.append((text, confidence))
        return max(corrected, key=lambda value: value[1], default=best)
