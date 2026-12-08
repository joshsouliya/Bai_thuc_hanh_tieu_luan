"""Assemble a deterministic silent video from labeled examples for throughput tests."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from alpr.evaluate import load_annotations
from alpr.media import read_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--images", type=int, default=4, help="Images per subset")
    parser.add_argument("--hold", type=int, default=40, help="Consecutive frames per image")
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()
    if min(args.images, args.hold, args.fps) < 1 or args.out.suffix.lower() != ".mp4":
        parser.error("Use positive counts, positive fps and an .mp4 output.")
    annotations = load_annotations(args.annotations)
    scenes: dict[str, list[np.ndarray]] = {}
    for image, labels in annotations.items():
        if not labels:
            continue
        group = scenes.setdefault(labels[0].subset, [])
        if len(group) < args.images:
            group.append(read_image(image))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_w, out_h = 1280, 720
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (out_w, out_h))
    if not writer.isOpened():
        raise OSError(f"Cannot open {args.out} for writing")
    count = 0
    try:
        for frames in scenes.values():
            for frame in frames:
                height, width = frame.shape[:2]
                size = min(out_w / width, out_h / height)
                scaled = cv2.resize(frame, (round(width * size), round(height * size)))
                h, w = scaled.shape[:2]
                dx, dy = (out_w - w) // 2, (out_h - h) // 2
                canvas = np.full((out_h, out_w, 3), 114, np.uint8)
                canvas[dy : dy + h, dx : dx + w] = scaled
                for _ in range(args.hold):
                    writer.write(canvas)
                    count += 1
    finally:
        writer.release()
    print(f"{args.out}: {count} frames at {args.fps} FPS")


if __name__ == "__main__":
    main()
