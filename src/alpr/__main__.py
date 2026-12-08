import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

import cv2

from .evaluate import evaluate
from .media import IMAGE_SUFFIXES, STREAM_SCHEMES, run_image, run_video, write_json
from .models import MODELS
from .pipeline import ALPR


def model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--detector", type=Path, default=MODELS / "plate_detector.onnx")
    parser.add_argument("--ocr", type=Path, default=MODELS / "plate_ocr.onnx")
    parser.add_argument("--threshold", type=float, default=0.32, help="Minimum detection confidence")
    parser.add_argument("--threads", type=int, default=3, help="ONNX Runtime CPU threads")
    parser.add_argument("--detector-size", type=int, help="Square image size for a dynamic detector export")


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m alpr", description="Vietnamese license plate recognition")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Read an image, video, webcam, or network camera")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", help="Path to an image or video, or a stream URL")
    source.add_argument("--camera", type=int, help="Local camera index, usually 0")
    run.add_argument("--out", type=Path, help="Annotated image or MP4/AVI video")
    run.add_argument("--json", type=Path, help="JSON for images, frame-by-frame JSONL for video")
    run.add_argument("--stats", type=Path, help="Write aggregate video performance as JSON")
    run.add_argument("--show", action="store_true", help="Show an OpenCV preview. Press Q or Esc to quit.")
    run.add_argument("--ocr-every", type=int, default=3, help="Refresh stable tracks after this many frames")
    run.add_argument("--max-frames", type=int, default=0, help="Stop video processing after this many frames")
    run.add_argument("--warmup", type=int, default=5, help="Exclude these startup frames from video latency")
    model_options(run)

    test = commands.add_parser("evaluate", help="Measure full-plate accuracy and pipeline latency")
    test.add_argument("--annotations", type=Path, required=True)
    test.add_argument("--out", type=Path, help="Write aggregate metrics as JSON")
    test.add_argument("--details", type=Path, help="Write per-plate results as JSON")
    test.add_argument("--iou", type=float, default=0.5)
    test.add_argument("--warmup", type=int, default=10)
    model_options(test)
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or args.threads < 1 or args.warmup < 0:
        parser.error("Use 0 < --threshold < 1, --threads >= 1 and --warmup >= 0.")
    if args.detector_size is not None and (args.detector_size < 32 or args.detector_size % 32):
        parser.error("--detector-size must be a positive multiple of 32.")

    is_image = False
    if args.command == "run":
        local_source = args.source and urlsplit(args.source).scheme.lower() not in STREAM_SCHEMES
        is_image = local_source and Path(args.source).suffix.lower() in IMAGE_SUFFIXES
        if args.ocr_every < 1 or args.max_frames < 0 or (args.camera is not None and args.camera < 0):
            parser.error("Use --ocr-every >= 1, --max-frames >= 0 and a nonnegative camera index.")
        if is_image and args.stats:
            parser.error("--stats is available for video, webcam, and network streams.")
        if args.out and not is_image and args.out.suffix.lower() not in {".avi", ".mp4"}:
            parser.error("Video output must use .mp4 or .avi.")
        outputs = [args.out, args.json, args.stats]
        protected = [args.detector, args.ocr, Path(args.source) if local_source else None]
    else:
        if not 0 < args.iou <= 1:
            parser.error("Use 0 < --iou <= 1.")
        outputs = [args.out, args.details]
        protected = [args.detector, args.ocr, args.annotations]
    targets = [path.resolve() for path in outputs if path is not None]
    if len(targets) != len(set(targets)) or any(path.resolve() in targets for path in protected if path):
        parser.error("Inputs and output paths must be distinct.")

    try:
        pipeline = ALPR(
            args.detector,
            args.ocr,
            threshold=args.threshold,
            threads=args.threads,
            detector_size=args.detector_size,
        )
        if args.command == "evaluate":
            report, details = evaluate(pipeline, args.annotations, args.iou, args.warmup)
            report.update(
                {
                    "detector_sha256": hashlib.sha256(args.detector.read_bytes()).hexdigest(),
                    "ocr_sha256": hashlib.sha256(args.ocr.read_bytes()).hexdigest(),
                    "annotation_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
                    "threshold": args.threshold,
                    "threads": args.threads,
                    "detector_input": [pipeline.detector.width, pipeline.detector.height],
                }
            )
            if args.out:
                write_json(args.out, report)
            if args.details:
                write_json(args.details, {"plates": details})
            print(json.dumps(report, indent=2))
        elif is_image:
            run_image(pipeline, Path(args.source), args.out, args.json, args.show)
        else:
            report = run_video(
                pipeline,
                args.source if args.source else str(args.camera),
                as_camera=args.camera is not None,
                output=args.out,
                json_path=args.json,
                show=args.show,
                ocr_every=args.ocr_every,
                max_frames=args.max_frames,
                warmup=args.warmup,
            )
            if args.stats:
                write_json(args.stats, report)
            print(json.dumps(report, indent=2))
    except (OSError, ValueError, cv2.error) as exc:
        print(f"ALPR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
