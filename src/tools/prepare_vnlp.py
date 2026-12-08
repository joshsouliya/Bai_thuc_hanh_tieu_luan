"""Build reproducible, layout-balanced samples from the published VNLP archive."""

import argparse
import csv
import hashlib
import io
import re
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

ARCHIVE_SIZE = 3_702_468_346
ARCHIVE_URL = (
    "https://drive.usercontent.google.com/download?id=1sNmk3U15qkw2xIJ58BmvDrbqLohBmZZY&export=download&confirm=t"
)
MANIFEST_URL = (
    "https://raw.githubusercontent.com/suzynotsusie/vietnamese-license-plate-recognition/"
    "65db2102e36e758fafb620d652351a96ab0c3c45/alpr-project/data/labels/vnlp_manifest.csv"
)
MANIFEST_SHA256 = "b11a1cf4a2b2b8850e821988281f9528c44ff3c3c2ecb80977fca319f542400f"
SUBSETS = {"one_row": 1, "two_rows": 2, "two_rows_label_xe_may": 2}


def read_range(start: int, end: int) -> bytes:
    request = Request(ARCHIVE_URL, headers={"Range": f"bytes={start}-{end - 1}"})
    expected_range = f"bytes {start}-{end - 1}/{ARCHIVE_SIZE}"
    for attempt in range(3):
        try:
            with urlopen(request, timeout=35) as response:
                if response.status != 206 or response.headers["Content-Range"] != expected_range:
                    raise OSError("VNLP server did not honor the requested byte range. Use --archive.")
                data = response.read()
            if len(data) != end - start:
                raise OSError("Incomplete VNLP byte range.")
            return data
        except (URLError, TimeoutError, OSError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    raise AssertionError("Unreachable")


class RemoteZip(io.RawIOBase):
    """Seekable view used by zipfile to read the archive's central directory."""

    def __init__(self):
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, ARCHIVE_SIZE)[whence] + offset
        return self.position

    def read(self, size=-1):
        end = min(self.position + size, ARCHIVE_SIZE) if size >= 0 else ARCHIVE_SIZE
        if end <= self.position:
            return b""
        data = read_range(self.position, end)
        self.position = end
        return data


def remote_member(info: zipfile.ZipInfo) -> bytes:
    start = info.header_offset
    # Read the local header, filename and compressed payload in one request.
    data = read_range(start, min(ARCHIVE_SIZE, start + 1024 + info.compress_size))
    signature, name_size, extra_size = struct.unpack_from("<4s22xHH", data)
    if signature != b"PK\x03\x04":
        raise ValueError(f"Invalid ZIP member: {info.filename}")
    offset = 30 + name_size + extra_size
    if offset + info.compress_size > len(data):
        data = read_range(start, start + offset + info.compress_size)
    payload = data[offset : offset + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(payload, -zlib.MAX_WBITS)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"Unsupported compression: {info.compress_type}")
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError(f"Corrupt ZIP member: {info.filename}")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Original VNLP_detection.zip. Default: HTTP ranges.")
    parser.add_argument("--manifest", type=Path, help="Local copy of the pinned VNLP annotation manifest.")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "vnlp_test")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--per-subset", type=int, default=100)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="Exclude plate identities from this annotation CSV. Repeat for each held-out split.",
    )
    args = parser.parse_args()
    if args.per_subset < 1 or args.workers < 1:
        parser.error("--per-subset and --workers must be positive.")

    if args.manifest:
        manifest = args.manifest.read_bytes()
    else:
        with urlopen(MANIFEST_URL, timeout=30) as response:
            manifest = response.read()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected VNLP annotation manifest hash.")
    reference = list(csv.DictReader(io.StringIO(manifest.decode("utf-8-sig"))))
    seen = set()
    for excluded in args.exclude:
        with excluded.open(encoding="utf-8-sig", newline="") as stream:
            seen.update(row["text"].strip().upper() for row in csv.DictReader(stream))

    with zipfile.ZipFile(args.archive or RemoteZip()) as archive, ThreadPoolExecutor(args.workers) as workers:
        items = {info.filename: info for info in archive.infolist()}
        images = args.out / "images"
        images.mkdir(parents=True, exist_ok=True)
        rows = []
        for subset, layout in SUBSETS.items():
            candidates = [
                row
                for row in reference
                if row["subset"] == subset
                and row["split"] == args.split
                and row["use_for_ocr"] == "1"
                and re.fullmatch(r"[A-Z0-9]{6,10}", row["label"])
                and row["label"] not in seen
            ]
            # Fixed ordering independent of the archive order and reproducible across Python versions.
            candidates.sort(key=lambda row: hashlib.sha256(row["rel_path"].encode()).digest())
            count = 0
            while count < args.per_subset and candidates:
                remaining = args.per_subset - count
                batch, candidates = candidates[:remaining], candidates[remaining:]
                jobs = [
                    (row, items[row["rel_path"].lstrip("/")])
                    for row in batch
                    if row["rel_path"].lstrip("/") in items
                ]
                read_member = archive.read if args.archive else remote_member
                payloads = workers.map(read_member, (info for _, info in jobs))
                for (row, info), data in zip(jobs, payloads):
                    identity = row["label"]
                    if identity in seen:
                        continue
                    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        continue
                    height, width = image.shape[:2]
                    x1, y1, x2, y2 = (int(row[key]) for key in ("x1", "y1", "x2", "y2"))
                    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                        continue
                    name = f"{subset}-{count + 1:04d}.jpg"
                    (images / name).write_bytes(data)
                    rows.append((f"images/{name}", x1, y1, x2, y2, identity, layout, subset, info.filename))
                    seen.add(identity)
                    count += 1
            if count != args.per_subset:
                raise ValueError(f"{subset}: only {count} usable samples.")
            print(f"{subset}: {count} images", flush=True)

    target = args.out / "annotations.csv"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image", "x1", "y1", "x2", "y2", "text", "layout", "subset", "source_member"))
        writer.writerows(rows)
    temporary.replace(target)
    print(target)


if __name__ == "__main__":
    main()
