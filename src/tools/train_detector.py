"""Fine-tune a one-class YOLO plate detector and export a static ONNX model."""

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np


def prepare_yolo(manifests: dict[str, Path], target: Path) -> Path:
    identities: dict[str, set[str]] = {}
    for split, manifest in manifests.items():
        labels: dict[Path, list[tuple[float, ...]]] = {}
        identities[split] = set()
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                source = (manifest.parent / row["image"]).resolve()
                labels.setdefault(source, []).append(tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2")))
                identities[split].add(row["text"].strip().upper())
        if not labels:
            raise ValueError(f"Empty split: {manifest}")
        images_dir, labels_dir = target / "images" / split, target / "labels" / split
        images_dir.mkdir(parents=True)
        labels_dir.mkdir(parents=True)
        for index, (source, boxes) in enumerate(labels.items()):
            frame = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Unreadable image: {source}")
            height, width = frame.shape[:2]
            annotations = []
            for x1, y1, x2, y2 in boxes:
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError(f"Invalid bounding box in {source}")
                values = (
                    (x1 + x2) / (2 * width),
                    (y1 + y2) / (2 * height),
                    (x2 - x1) / width,
                    (y2 - y1) / height,
                )
                annotations.append("0 " + " ".join(f"{value:.8f}" for value in values))
            name = f"{index:06d}"
            shutil.copyfile(source, images_dir / f"{name}{source.suffix.lower()}")
            (labels_dir / f"{name}.txt").write_text("\n".join(annotations) + "\n", encoding="utf-8")
    if identities["train"] & identities["val"]:
        raise ValueError("Train and validation must use disjoint plate identities.")
    data = target / "data.yaml"
    data.write_text(
        f'path: "{target.resolve().as_posix()}"\ntrain: images/train\nval: images/val\nnames: [plate]\n',
        encoding="utf-8",
    )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--val", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path, help="Trusted Ultralytics .pt checkpoint")
    parser.add_argument("--run-dir", required=True, type=Path, help="A new directory for this training run")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--freeze", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not args.weights.is_file() or args.weights.suffix.lower() != ".pt":
        parser.error("--weights must point to an existing trusted .pt checkpoint.")
    if min(args.epochs, args.batch, args.threads, args.size) < 1 or args.size % 32 or args.freeze < 0:
        parser.error("Use positive epochs, batch, threads and size (multiple of 32), and a nonnegative freeze.")

    import torch
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    args.run_dir.mkdir(parents=True)
    data = prepare_yolo({"train": args.train, "val": args.val}, args.run_dir / "dataset")
    model = YOLO(str(args.weights.resolve()))
    model.train(
        data=str(data.resolve()),
        imgsz=args.size,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=0,
        freeze=args.freeze,
        seed=42,
        plots=False,
        project=str(args.run_dir.resolve()),
        name="fit",
        exist_ok=True,
        optimizer="AdamW",
        lr0=0.001,
        warmup_epochs=0,
        mosaic=0.15,
        fliplr=0.0,
        amp=False,
    )
    selected = YOLO(str(args.run_dir / "fit" / "weights" / "best.pt"))
    exported = selected.export(
        format="onnx",
        imgsz=args.size,
        dynamic=False,
        simplify=False,
        nms=False,
        opset=17,
        device="cpu",
    )
    print(f"Use --detector {exported}")


if __name__ == "__main__":
    main()
