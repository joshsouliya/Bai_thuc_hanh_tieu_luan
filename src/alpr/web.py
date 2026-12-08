"""Local browser interface for the ALPR image pipeline."""

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import cv2
import numpy as np

from .media import annotate
from .pipeline import ALPR

MAX_UPLOAD = 10 * 1024 * 1024
MAX_VIDEO = 250 * 1024 * 1024
PAGE = Path(__file__).with_name("web.html")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    pipeline = ALPR()
    inference_lock = Lock()

    def recognize(frame) -> dict:
        with inference_lock:
            plates = pipeline.process(frame)
        ok, image = cv2.imencode(".jpg", annotate(frame, plates))
        if not ok:
            raise ValueError("Cannot encode annotated image")
        return {
            "plates": [plate.as_dict() for plate in plates],
            "image": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii"),
        }

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            try:
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionError, TimeoutError):
                self.close_connection = True

        def json_response(self, status: int, payload: dict) -> None:
            self.respond(status, "application/json; charset=utf-8", json.dumps(payload).encode())

        def do_GET(self) -> None:
            if self.path == "/":
                self.respond(200, "text/html; charset=utf-8", PAGE.read_bytes())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path == "/video":
                self.run_video()
                return
            if self.path != "/recognize":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= MAX_UPLOAD:
                self.json_response(413 if size > MAX_UPLOAD else 400, {"error": "Hãy chọn ảnh có dung lượng từ 1 byte đến 10 MB."})
                return
            try:
                self.connection.settimeout(15)
                body = self.rfile.read(size)
                frame = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
            except ConnectionError:
                return
            except (TimeoutError, cv2.error):
                frame = None
            if frame is None:
                self.json_response(400, {"error": "Không đọc được ảnh. Hãy thử tệp JPG, PNG hoặc WebP khác."})
                return
            try:
                result = recognize(frame)
            except (ValueError, RuntimeError, cv2.error) as error:
                self.log_error("Recognition failed: %s", error)
                self.json_response(500, {"error": "Xử lý ảnh thất bại. Hãy thử lại với ảnh khác."})
                return
            self.json_response(200, result)

        def run_video(self) -> None:
            try:
                remaining = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                remaining = 0
            if not 0 < remaining <= MAX_VIDEO:
                self.json_response(400, {"error": "Hãy chọn video tối đa 250 MB."})
                return
            with TemporaryDirectory(prefix="alpr-video-") as directory:
                path = Path(directory) / "upload"
                self.connection.settimeout(30)
                try:
                    with path.open("wb") as target:
                        while remaining:
                            chunk = self.rfile.read(min(remaining, 1024 * 1024))
                            if not chunk:
                                return
                            target.write(chunk)
                            remaining -= len(chunk)
                except ConnectionError:
                    return
                except TimeoutError:
                    self.json_response(408, {"error": "Tải video quá thời gian chờ."})
                    return
                capture = cv2.VideoCapture(str(path))
                try:
                    ok, frame = capture.read()
                    if not ok:
                        self.json_response(400, {"error": "Không đọc được video. Hãy thử tệp MP4 khác."})
                        return
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    stride = max(1, round(fps / 3)) if np.isfinite(fps) else 1
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    while ok:
                        payload = recognize(frame)
                        self.wfile.write(json.dumps(payload).encode() + b"\n")
                        for _ in range(stride - 1):
                            if not capture.grab():
                                break
                        ok, frame = capture.read()
                    self.wfile.write(b'{"done":true}\n')
                except (ConnectionError, TimeoutError):
                    pass
                finally:
                    capture.release()

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"ALPR: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
