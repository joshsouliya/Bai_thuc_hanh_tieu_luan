from collections import defaultdict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .pipeline import ALPR
from .types import Box, Observation, PlateRead


@dataclass
class Track:
    box: Box
    last_frame: int
    last_ocr: int = -1
    readings: deque[PlateRead] = field(default_factory=lambda: deque(maxlen=7))

    def consensus(self) -> PlateRead:
        votes: dict[tuple[str, ...], float] = defaultdict(float)
        best: dict[tuple[str, ...], PlateRead] = {}
        for age, reading in enumerate(reversed(self.readings)):
            weight = max(0.05, reading.confidence) * (1.0 if reading.format_valid else 0.5)
            votes[reading.lines] += weight * 0.88**age
            if reading.lines not in best or reading.confidence > best[reading.lines].confidence:
                best[reading.lines] = reading
        return best[max(votes, key=votes.__getitem__)]


class StreamALPR:
    """Match boxes by IoU and reuse stable OCR readings between refreshes."""

    def __init__(self, pipeline: ALPR, ocr_every: int):
        self.pipeline = pipeline
        self.ocr_every = ocr_every
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.previous_scene: np.ndarray | None = None
        self.scene_resets = 0

    def process(self, frame: np.ndarray, index: int) -> list[Observation]:
        thumbnail = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)
        scene = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY)
        if self.previous_scene is not None and cv2.absdiff(scene, self.previous_scene).mean() > 26:
            self.tracks.clear()
            self.scene_resets += 1
        self.previous_scene = scene
        detections = self.pipeline.detect(frame)
        self.tracks = {
            track_id: track for track_id, track in self.tracks.items() if index - track.last_frame <= 8
        }
        pairs = [
            (detection.box.iou(track.box), position, track_id)
            for position, detection in enumerate(detections)
            for track_id, track in self.tracks.items()
        ]
        matches, used_tracks = {}, set()
        for overlap, position, track_id in sorted(pairs, reverse=True):
            if overlap < 0.32:
                break
            if position not in matches and track_id not in used_tracks:
                matches[position] = track_id
                used_tracks.add(track_id)

        observations = []
        for position, detection in enumerate(detections):
            track_id = matches.get(position)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = Track(detection.box, index)
            track = self.tracks[track_id]
            # Refresh immediately after a gap or when recent evidence is weak.
            if (
                not track.readings
                or index - track.last_ocr >= self.ocr_every
                or index - track.last_frame > 1
                or not track.readings[-1].format_valid
                or track.readings[-1].confidence < 0.88
            ):
                track.readings.append(self.pipeline.recognize(frame, detection))
                track.last_ocr = index
            track.box, track.last_frame = detection.box, index
            observations.append(Observation(detection, track.consensus(), track_id))
        return observations
