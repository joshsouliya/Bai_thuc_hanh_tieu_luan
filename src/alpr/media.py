import json
import math
import sys
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from threading import Condition, Thread
from urllib.parse import urlsplit

import cv2
import numpy as np

from .pipeline import ALPR
from .tracking import StreamALPR
from .types import Observation

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
STREAM_SCHEMES = {"http", "https", "rtsp", "rtsps", "rtmp", "udp", "tcp"}


def read_image(path: Path) -> np.ndarray:
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Cannot decode image: {path}")
    return frame


def write_image(path: Path, frame: np.ndarray) -> None:
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError("The output image must have an image extension such as .jpg or .png.")
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix.lower(), frame)
    if not ok:
        raise OSError(f"Cannot encode output image: {path}")
    encoded.tofile(path)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class Latency:
    def __init__(self):
        self.count = 0
        self.mean = self.variance_sum = 0.0
        self.recent = deque(maxlen=4096)

    def add(self, milliseconds: float) -> None:
        self.recent.append(milliseconds)
        self.count += 1
        delta = milliseconds - self.mean
        self.mean += delta / self.count
        self.variance_sum += delta * (milliseconds - self.mean)

    def report(self) -> dict:
        if not self.count:
            return {"timed_frames": 0}
        p50, p95 = np.percentile(self.recent, (50, 95))
        return {
            "timed_frames": self.count,
            "pipeline_fps": round(1000 / self.mean, 2),
            "mean_ms": round(self.mean, 2),
            "p50_ms": round(float(p50), 2),
            "p95_ms": round(float(p95), 2),
            "stddev_ms": round(math.sqrt(self.variance_sum / self.count), 2),
            "percentile_window": len(self.recent),
        }


class LatestFrame:
    """Keep one decoded frame in memory, replacing it when live capture is faster."""

    def __init__(self, capture: cv2.VideoCapture):
        self.capture = capture
        self.condition = Condition()
        self.latest = None
        self.count = 0
        self.stopping = self.finished = False
        self.error = None
        self.thread = Thread(target=self._capture, daemon=True)
        self.thread.start()

    def _capture(self) -> None:
        start = time.perf_counter()
        try:
            while not self.stopping:
                ok, frame = self.capture.read()
                if not ok:
                    break
                with self.condition:
                    self.count += 1
                    self.latest = (self.count, frame, time.perf_counter() - start)
                    self.condition.notify()
        except cv2.error as exc:
            self.error = exc
        finally:
            self.capture.release()
            with self.condition:
                self.finished = True
                self.condition.notify_all()

    def read(self, previous: int) -> tuple[int, np.ndarray, float] | None:
        with self.condition:
            ready = self.condition.wait_for(lambda: self.count > previous or self.finished, timeout=8)
            if not ready:
                raise TimeoutError("No live frame received for 8 seconds.")
            if self.count > previous:
                return self.latest
            if self.error is not None:
                raise OSError("Live frame capture failed.") from self.error
            return None

    def close(self) -> None:
        self.stopping = True
        self.thread.join(timeout=6)


def annotate(frame: np.ndarray, observations: list[Observation]) -> np.ndarray:
    output = frame.copy()
    for observation in observations:
        box = observation.detection.box
        reading = observation.reading
        color = (88, 210, 103) if reading.format_valid else (45, 185, 250)
        cv2.rectangle(output, (box.x1, box.y1), (box.x2 - 1, box.y2 - 1), color, 2)
        text = " / ".join(line or "?" for line in reading.lines)
        plate_label = f"{text}  [{reading.layout}L]"
        if observation.track_id is not None:
            plate_label = f"#{observation.track_id} {plate_label}"
        origin = (box.x1, max(19, box.y1 - 5))
        cv2.putText(output, plate_label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(output, plate_label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return output


def preview(frame: np.ndarray, delay: int = 1) -> bool:
    cv2.imshow("Vietnam ALPR", frame)
    key = cv2.waitKey(delay) & 0xFF
    if key in (27, ord("q")):
        return False
    try:
        return cv2.getWindowProperty("Vietnam ALPR", cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def capture_source(source: str, as_camera: bool) -> tuple[cv2.VideoCapture, bool, str]:
    if as_camera:
        capture = cv2.VideoCapture(int(source))
        kind = "camera"
    elif urlsplit(source).scheme.lower() in STREAM_SCHEMES:
        capture = cv2.VideoCapture(
            source,
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
        )
        kind = "network"
    else:
        if not Path(source).is_file():
            raise FileNotFoundError(f"Source does not exist: {source}")
        capture = cv2.VideoCapture(source)
        kind = "video"
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Cannot open {kind} input.")
    return capture, kind != "video", kind


def run_image(pipeline: ALPR, source: Path, output: Path | None, json_path: Path | None, show: bool) -> None:
    frame = read_image(source)
    start = time.perf_counter()
    results = pipeline.process(frame)
    payload = {
        "pipeline_ms": round((time.perf_counter() - start) * 1000, 2),
        "plates": [item.as_dict() for item in results],
    }
    if json_path:
        write_json(json_path, payload)
    print(json.dumps(payload, ensure_ascii=False))
    if output or show:
        annotated = annotate(frame, results)
        if output:
            write_image(output, annotated)
        if show:
            try:
                while preview(annotated, delay=30):
                    pass
            finally:
                cv2.destroyAllWindows()


def run_video(
    pipeline: ALPR,
    source: str,
    *,
    as_camera: bool,
    output: Path | None,
    json_path: Path | None,
    show: bool,
    ocr_every: int,
    max_frames: int,
    warmup: int,
) -> dict:
    capture, live, kind = capture_source(source, as_camera)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    stream = StreamALPR(pipeline, ocr_every)
    latency = Latency()
    processed = source_index = skipped = recognized = detections_count = 0
    writer = None
    reason = "end_of_file"
    start = time.perf_counter()
    with ExitStack() as stack:
        camera = LatestFrame(capture) if live else None
        stack.callback(camera.close if camera else capture.release)
        if show:
            stack.callback(cv2.destroyAllWindows)
        log = None
        if json_path:
            json_path.parent.mkdir(parents=True, exist_ok=True)
            log = stack.enter_context(json_path.open("w", encoding="utf-8"))
        try:
            while not max_frames or processed < max_frames:
                if camera:
                    item = camera.read(source_index)
                    if item is None:
                        reason = "live_source_ended"
                        break
                    index, frame, timestamp = item
                else:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    index = source_index + 1
                    timestamp = source_index / fps
                skipped += index - source_index - 1
                source_index = index
                clock = time.perf_counter()
                results = stream.process(frame, index)
                if processed >= warmup:
                    latency.add((time.perf_counter() - clock) * 1000)
                processed += 1
                detections_count += len(results)
                recognized += sum(bool(item.reading.text) for item in results)
                if log:
                    log.write(
                        json.dumps(
                            {
                                "frame": index,
                                "time_s": round(timestamp, 4),
                                "plates": [item.as_dict() for item in results],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                if output or show:
                    annotated = annotate(frame, results)
                    if output and writer is None:
                        output.parent.mkdir(parents=True, exist_ok=True)
                        codec = "mp4v" if output.suffix.lower() == ".mp4" else "MJPG"
                        height, width = annotated.shape[:2]
                        writer = cv2.VideoWriter(
                            str(output), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
                        )
                        stack.callback(writer.release)
                        if not writer.isOpened():
                            raise OSError(f"Cannot open output video: {output}")
                    if writer is not None:
                        writer.write(annotated)
                    if show and not preview(annotated):
                        reason = "preview_closed"
                        break
            else:
                reason = "frame_limit"
        except KeyboardInterrupt:
            reason = "interrupted"

    if processed == 0 and reason != "interrupted":
        raise OSError(f"No decodable frames from {kind} input.")
    if reason == "live_source_ended":
        print("Live capture ended. Frame records and statistics were saved when requested.", file=sys.stderr)
    elapsed = time.perf_counter() - start
    return {
        "source_kind": kind,
        "stop_reason": reason,
        "processed_frames": processed,
        "skipped_live_frames": skipped,
        "nominal_source_fps": round(fps, 2),
        "wall_fps": round(processed / max(elapsed, 1e-9), 2),
        "detections": detections_count,
        "nonempty_reads": recognized,
        "scene_resets": stream.scene_resets,
        **latency.report(),
    }
